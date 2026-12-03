"""问诊接口（对应完善程序文档第 46、47、48 节）。

    POST /api/chat          一轮问诊，等结果
    POST /api/chat/stream   一轮问诊，SSE 推阶段状态

第 47 节要求前端能看到「正在分析图片 / 正在进行眼科分析 / 正在整理结果」。
一次完整问诊要十几秒，没有状态展示的等待会让大部分用户以为页面卡死了。

⚠ 推的是**阶段状态**，不是模型输出流
------------------------------------
第 46 节明确要求不向用户暴露 Chain of Thought。本接口推的每条事件都是
`StageEvent(stage, label, status, detail)`——阶段名加一句固定文案，
没有任何模型生成的文字。模型的开场白在这里不是「更友好」，
而是把推理过程直接展示给了用户。

⚠ 用 POST 而不是 `EventSource`
------------------------------
浏览器原生的 `EventSource` 只能发 GET、不能带请求头，而这里既要发用户
输入的正文（可能很长），又要带 `Authorization`。所以前端用
`fetch()` + 读取响应体流。这带来一个后果：**出错时不能再改状态码**——
响应头早就发出去了。因此错误以 `event: error` 的形式推过去，
详见 `ConversationService.stream()`。

⚠ 禁用缓冲
----------
中间的代理（nginx、公司网关）默认会把 `text/event-stream` 缓冲起来，
直到响应结束才一次性吐给浏览器——那等于完全没有流式效果，
而且很难排查（后端日志显示推送正常）。`X-Accel-Buffering: no`
是给 nginx 的，`Cache-Control: no-cache` 给其它中间层。
"""

from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.api.deps import CurrentUserDep
from app.logging_config import get_logger
from app.schemas.result import ChatRequest, ChatResponse
from app.services.agent_service import AgentRunError
from app.services.conversation_service import conversation_service

logger = get_logger(__name__)

router = APIRouter(tags=["chat"])


#: SSE 响应头（见模块文档「禁用缓冲」）。
_SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@router.post("/api/chat", response_model=ChatResponse, summary="发送一轮消息")
async def chat(payload: ChatRequest, user: CurrentUserDep) -> ChatResponse:
    """跑一轮问诊并等完整结果。

    前端默认走流式接口；这个接口给脚本、冒烟测试和不支持流式的客户端用，
    两条路径共用同一套编排与落库（`ConversationService`）。

    Raises:
        AgentRunError: 图跑不完，映射为 503（用户消息此时已落库）。
    """
    return await conversation_service.send(
        session_id=payload.session_id,
        user_id=user.id,
        content=payload.content,
        attachment_ids=payload.attachment_ids,
    )


@router.post("/api/chat/stream", summary="发送一轮消息（SSE 阶段状态）")
async def chat_stream(payload: ChatRequest, user: CurrentUserDep) -> StreamingResponse:
    """跑一轮问诊，边跑边推阶段状态。

    事件序列：

        event: stage    data: {"stage": "...", "label": "...", "status": "running"}
        event: stage    data: {"stage": "...", "label": "...", "status": "done"}
        ...
        event: result   data: <完整 ChatResponse>

    失败时最后一个事件是 `event: error`。**HTTP 状态码始终是 200**：
    响应头在第一个事件推送时就已经发出去了，之后再改状态码不会被浏览器看到。

    ⚠ 长空档靠心跳撑住
    ------------------
    实测（2026-10-21）：电脑端 38.3 秒、手机端 64.1 秒的完整会诊，服务端
    都正常跑完；差异出在长空档——`fusion` 单步 17.4 秒、`final_answer`
    单步 12.4 秒，这段时间一个字节都不往客户端推，手机侧的连接就在这些
    窗口里被掐断。心跳帧由 `_sse` 负责，每 5 秒一次，前端忽略。
    """
    logger.info(
        "开始流式问诊 | 用户=%s | 会话=%s | 附件=%d",
        user.id,
        payload.session_id,
        len(payload.attachment_ids),
    )

    stream = conversation_service.stream(
        session_id=payload.session_id,
        user_id=user.id,
        content=payload.content,
        attachment_ids=payload.attachment_ids,
    )
    return StreamingResponse(
        _sse(stream), media_type="text/event-stream", headers=_SSE_HEADERS
    )


#: 心跳间隔（秒）。实测最长空档是 `fusion` 单步 17.4 秒；取 5 秒意味着
#: 任何 5 秒窗口内一定有字节流动，覆盖移动网络常见的 10~30 秒空闲回收
#: 阈值。每个心跳帧 8 字节，一轮 64 秒的会诊最多多出十几个，可忽略。
_HEARTBEAT_SECONDS = 5.0

#: 队列结束哨兵。不能用 `None`：业务事件本身也可能是空值。
_END = object()


async def _sse(source: AsyncIterator[dict]) -> AsyncIterator[bytes]:
    """把 Service 层的事件字典编码成 SSE 帧。

    编码放在这里而不是 Service 层：`event:` / `data:` 是 SSE 协议的语法，
    属于「怎么表达」而不是「表达了什么」。将来换成 WebSocket 推送时，
    要改的是这一个函数，Service 层不用动。

    ⚠ 为什么必须有心跳
    ------------------
    实测（2026-10-21，手机端一轮 64.1 秒的完整会诊）：电脑端能收全，手机端
    在 `fusion`（17.4 秒无事件）、`final_answer`（12.4 秒无事件）这类空档里
    连接被中断。移动网络与中间代理最先清理的是「长时间没有字节流动」的
    连接，而不是「传输量大」的连接。

    因此每隔 `_HEARTBEAT_SECONDS` 秒推一个注释帧 `: ping`。前端
    `handleFrame` 明确忽略以 `:` 开头的行（`api.js:313`），对解析零影响；
    它唯一的作用是让链路上的每一跳都看到「这条连接还活着」。
    """
    #: 用队列把「生产事件」与「按心跳节拍消费」解耦：业务侧在等模型时是
    #: 阻塞的，只有这一层知道「已经安静了多久」。
    queue: asyncio.Queue = asyncio.Queue()

    async def pump() -> None:
        try:
            async for item in source:
                queue.put_nowait(item)
        except AgentRunError as exc:
            # Service 层在 `send()` 路径上抛出的领域异常。流式路径自己会把
            # 错误变成 error 事件，走不到这里；留这一层是因为生成器里的异常
            # 如果就这样冒出去，浏览器只会看到连接被重置，没有任何提示。
            logger.warning("流式问诊中断 | %s", exc)
            queue.put_nowait({"event": "error", "data": {"message": str(exc)}})
        except Exception as exc:  # noqa: BLE001 - 生成器内异常必须转成事件
            logger.exception("流式问诊未捕获异常")
            queue.put_nowait(
                {
                    "event": "error",
                    "data": {"message": f"服务内部错误：{type(exc).__name__}"},
                }
            )
        finally:
            queue.put_nowait(_END)

    task = asyncio.create_task(pump())
    try:
        while True:
            getter = asyncio.ensure_future(queue.get())
            waiter = asyncio.ensure_future(asyncio.sleep(_HEARTBEAT_SECONDS))
            done, _pending = await asyncio.wait(
                {getter, waiter}, return_when=asyncio.FIRST_COMPLETED
            )

            waiter.cancel()
            try:
                await waiter
            except asyncio.CancelledError:
                pass

            if getter in done:
                item = getter.result()
            else:
                # 「取消」与「事件刚好到货」可能落在同一毫秒。取消之后再补
                # 一次非阻塞取，避免把一个已经出队的事件丢掉——丢了就是
                # 整整一个阶段状态从页面上消失。
                getter.cancel()
                try:
                    await getter
                except asyncio.CancelledError:
                    pass
                try:
                    item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    item = None

            if item is None:
                yield b": ping\n\n"
                continue
            if item is _END:
                break
            yield _render(item)
    finally:
        #: 客户端断连时生成器会被 `aclose()`，必须把生产任务一起收掉，
        #: 否则每断一次就漏一个还在跑的图。
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


def _render(item: dict) -> bytes:
    """把一个 Service 事件编码成 SSE 帧。"""
    return _frame(str(item.get("event") or "message"), item.get("data"))


def _frame(event: str, data: object) -> bytes:
    """构造一个 SSE 帧。

    `ensure_ascii=False` 保留中文原文——转义成 `\\uXXXX` 虽然协议上也合法，
    但会让人在浏览器网络面板里完全看不懂推送了什么，排查阶段状态的
    时候这一点很要命。
    """
    if not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False, default=str)
    # data 里可能含换行（模型正文是多行的），SSE 要求每行都加 data: 前缀
    body = "".join(f"data: {line}\n" for line in data.splitlines() or [""])
    return f"event: {event}\n{body}\n".encode("utf-8")


__all__ = ["router"]
