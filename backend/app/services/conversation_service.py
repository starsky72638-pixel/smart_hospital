"""一轮问诊的编排（对应完善程序文档第 12、39、42、45、46、47、48 节）。

职责边界：**一次问诊从入口到落库的完整过程**。这是全项目最长的一个函数，
但它做的事本质上是一份清单，不是一堆逻辑：

    1. 校验会话归属
    2. 读记忆（医疗上下文 + 上一轮摘要）
    3. 写用户消息        ← 必须在调模型之前
    4. 跑图
    5. 落库（症状 / 专科 / 结果 / Trace / 上下文）
    6. 组装响应

为什么第 3 步必须在第 4 步之前
------------------------------
模型调用要十几秒，中间还可能失败。用户的原话先落库，失败重试或翻历史时
才不会看到一段空白对话。反过来（跑完再一起写）在成功路径上完全一样，
只在失败路径上体现出差别——而失败路径正是用户最需要看到记录的那次。

为什么第 5 步一次性在一个事务里
------------------------------
症状、专科记录、最终结果、Trace、上下文是同一次问诊的五个侧面。
分开提交的话，任何一步失败都会留下一份自相矛盾的记录
（比如有结果但没有 Trace，或者上下文说做过了皮肤科但专科表里没有），
而这类矛盾在排查时最难定位——所有数据看起来都是合法的，
只是它们不属于同一次问诊。

流式与非流式共用同一套落库
--------------------------
`send()` 与 `stream()` 都在拿到 `TurnOutcome` 之后调用 `_persist()`。
SSE 的差别只在「什么时候把阶段状态推给前端」，不在「存什么」——
两处各写一遍落库逻辑的话，两条路径迟早会存出不同的东西。
"""

from __future__ import annotations

import uuid
from typing import Any, AsyncIterator

from app.db import repository as repo
from app.db.engine import session_scope
from app.graph.answer import risk_advice, risk_badge
from app.logging_config import get_logger
from app.memory import conversation_memory, medical_context_memory
from app.safety import DISCLAIMER_TEXT
from app.schemas.common import RiskLevel, stage_label
from app.schemas.result import ChatResponse, RiskInfo
from app.services.agent_service import AgentRunError, TurnOutcome, agent_service
from app.services.errors import ValidationError
from app.services.file_service import file_service
from app.services.session_service import session_service

logger = get_logger(__name__)


class ConversationService:
    """一轮问诊的完整用例。"""

    # ------------------------------------------------------------------
    # 非流式：POST /api/chat
    # ------------------------------------------------------------------

    async def send(
        self,
        *,
        session_id: str,
        user_id: str,
        content: str,
        attachment_ids: list[str] | None = None,
    ) -> ChatResponse:
        """跑一轮问诊并返回完整响应。

        Raises:
            NotFoundError: 会话不存在或不属于该用户。
            AgentRunError: 图跑不完（此时用户消息已经落库）。
        """
        prepared = await self._prepare(
            session_id=session_id,
            user_id=user_id,
            content=content,
            attachment_ids=attachment_ids,
        )

        try:
            outcome = await agent_service.run(**prepared)
        except AgentRunError:
            # 用户消息在 `_prepare` 里已经落库，这里只补记录，不掩盖异常：
            # API 层要把它变成 503，让前端显示「请重试」而不是空白。
            logger.exception("本轮问诊失败 | 会话=%s", session_id)
            raise

        await self._persist(outcome, user_id=user_id)
        return self._to_response(outcome)

    # ------------------------------------------------------------------
    # 流式：POST /api/chat/stream
    # ------------------------------------------------------------------

    async def stream(
        self,
        *,
        session_id: str,
        user_id: str,
        content: str,
        attachment_ids: list[str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """跑一轮问诊，边跑边产出 SSE 事件（第 46/47 节）。

        产出的事件字典：

            {"event": "stage", "data": <StageEvent>}   阶段状态
            {"event": "result", "data": <ChatResponse>} 最终结果
            {"event": "error", "data": {"message": ...}} 失败

        ⚠ 只推**阶段状态**，不推模型的任何推理内容。第 46 节明确要求
        不要把 Chain of Thought 暴露给用户；`_emit()` 推的 `StageEvent`
        只有阶段名与固定文案，这里原样转发即可。
        """
        prepared = await self._prepare(
            session_id=session_id,
            user_id=user_id,
            content=content,
            attachment_ids=attachment_ids,
        )
        trace_id = str(prepared["trace_id"])

        async for chunk in agent_service.stream(**prepared):
            if chunk.kind == "stage":
                yield {"event": "stage", "data": chunk.payload}
                continue

            outcome = chunk.outcome
            if outcome is None:  # pragma: no cover - AgentService 保证不为 None
                yield {"event": "error", "data": {"message": "分析未产出结果。"}}
                return

            if chunk.kind == "error":
                # 错误也要落库：图可能已经跑了一半，那些 Trace 与症状
                # 对排查「为什么这次没出结果」是唯一线索。
                await self._persist(outcome, user_id=user_id, partial=True)
                yield {"event": "error", "data": {"message": chunk.message}}
                return

            await self._persist(outcome, user_id=user_id)
            yield {"event": "result", "data": self._to_response(outcome).model_dump(mode="json")}

    # ------------------------------------------------------------------
    # 准备阶段
    # ------------------------------------------------------------------

    async def _prepare(
        self,
        *,
        session_id: str,
        user_id: str,
        content: str,
        attachment_ids: list[str] | None,
    ) -> dict[str, Any]:
        """校验、读记忆、写用户消息，产出 `agent_service` 需要的全部参数。"""
        text = (content or "").strip()
        ids = list(dict.fromkeys(attachment_ids or []))

        if not text and not ids:
            # 允许「只传图片不说话」——用户拍了张患处照片直接上传是很自然的用法。
            # 两者都空才是真的没内容。
            raise ValidationError("请描述您的症状，或上传一张图片 / 检查报告。")

        # 会话归属先校验：越权请求不该在数据库里留下任何痕迹
        await session_service.require_owned(session_id, user_id=user_id)

        media_files = await file_service.describe_for_graph(ids, user_id=user_id)

        async with session_scope() as session:
            context = await medical_context_memory.load(session, session_id)
            prior_summary = await conversation_memory.summary(session, session_id)
            history = await conversation_memory.history(session, session_id)
            round_index = sum(1 for msg in history if msg.role == "user") + 1

            # 用户消息先落库（见模块文档）。附件 id 一并记下，
            # 历史上传的文件不会因为本轮失败而丢失引用。
            await conversation_memory.append_user(
                session,
                session_id=session_id,
                content=text,
                attachment_ids=ids,
                meta={"round": round_index, "media_files": len(media_files)},
            )

        return {
            "session_id": session_id,
            "user_id": user_id,
            "user_nickname": context.user_nickname,
            "trace_id": uuid.uuid4().hex,
            "user_text": text,
            "attachment_ids": ids,
            "media_files": media_files,
            "medical_context": context,
            "round_index": round_index,
            "prior_summary": prior_summary,
        }

    # ------------------------------------------------------------------
    # 落库
    # ------------------------------------------------------------------

    async def _persist(
        self, outcome: TurnOutcome, *, user_id: str, partial: bool = False
    ) -> None:
        """把一轮问诊的全部产物写进数据库（第 45 节）。

        Args:
            partial: 图**没跑完**时为 True。此时只写「已经确实发生过」的东西
                （症状、专科记录、Trace、上下文），**不写最终结果**——
                半截状态里可能连 `final_answer` 都没有，存进去等于给这个
                会话伪造了一份空结果，历史页会显示一条什么都没说的记录。
        """
        state = outcome.state
        session_id = outcome.session_id
        trace_id = outcome.trace_id
        risk_level = outcome.risk_level

        async with session_scope() as session:
            # ---- 症状（第 9.2 节）----
            symptom = state.get("symptom") or {}
            if _has_symptom(symptom):
                await repo.add_symptom_record(
                    session, session_id=session_id, data=dict(symptom)
                )

            # ---- 每个专科一条记录，含失败的那些（第 20、64 节）----
            for result in outcome.specialist_results.values():
                await repo.add_specialty_analysis(
                    session,
                    session_id=session_id,
                    trace_id=trace_id,
                    data={
                        "specialty": result.get("specialty", ""),
                        "payload": result,
                        "risk_level": int(result.get("urgency", 0) or 0),
                        "model": result.get("model", ""),
                        "prompt_id": result.get("prompt_id", ""),
                        "prompt_version": result.get("prompt_version", ""),
                        "latency_ms": int(result.get("latency_ms", 0) or 0),
                        "status": result.get("status", "ok"),
                        "error": result.get("error") or None,
                    },
                )

            # ---- 最终结果（第 39 节）----
            if outcome.finished and not partial:
                await repo.add_analysis_result(
                    session,
                    session_id=session_id,
                    trace_id=trace_id,
                    data={
                        "risk_level": risk_level,
                        "answer": outcome.final_answer,
                        "sections": state.get("result_sections") or {},
                        "fused": state.get("fused") or {},
                        "safety_flags": outcome.safety_flags,
                    },
                )

            # ---- Trace（第 55/56 节）----
            await repo.add_traces(session, outcome.trace.to_records())

            # ---- 医疗上下文（第 42 节）----
            context = await medical_context_memory.load(session, session_id)
            context = medical_context_memory.absorb(context, state)
            await medical_context_memory.save(
                session,
                session_id,
                context,
                risk_level=context.risk_level,
                specialty_keys=outcome.completed_specialties,
            )

            # ---- 会话状态 + 助手回复 ----
            # 传累积风险（`context.risk_level`）而不是本轮风险：一次急症之后
            # 会话应当一直是 `emergency`，不因为下一轮风平浪静就掉回去。
            await repo.update_session_context(
                session,
                session_id,
                current_stage=str(state.get("current_stage") or ""),
                status=_session_status(context.risk_level, partial=partial),
            )

            reply = outcome.final_answer
            if reply:
                await conversation_memory.append_assistant(
                    session,
                    session_id=session_id,
                    content=reply,
                    meta={
                        "round": state.get("round_index"),
                        "finished": outcome.finished,
                        "risk_level": risk_level,
                        "specialties": outcome.completed_specialties,
                        "safety_flags": outcome.safety_flags,
                        "partial": partial,
                    },
                )

        # 自动命名放在事务外：它是一次独立的读改写，失败也不该拖垮本轮
        try:
            await session_service.rename_if_default(session_id)
        except Exception as exc:  # noqa: BLE001 - 标题只是展示用
            logger.debug("自动命名失败 | 会话=%s | %s", session_id, exc)

        logger.info(
            "本轮已落库 | 会话=%s | trace=%s | 专科=%d | 结果=%s",
            session_id,
            trace_id,
            len(outcome.specialist_results),
            "有" if (outcome.finished and not partial) else "无",
        )

    # ------------------------------------------------------------------
    # 响应组装
    # ------------------------------------------------------------------

    def _to_response(self, outcome: TurnOutcome) -> ChatResponse:
        """把图输出转成 API 契约对象（第 48 节）。"""
        level = outcome.risk_level
        results = outcome.specialist_results

        # 本轮哪些环节走了确定性兜底。
        #
        # 降级点一直都在用 `span.set_output({"degraded": True, ...})` 记录
        # （`graph/nodes.py` 共 8 处），但那只进 trace 落库 —— **响应里没有任何
        # 标记**，于是「系统正常工作」和「系统降级」在界面上长得一模一样。
        # 2026-10-03 复核演示截图时踩到的就是这个：正文其实是兜底拼接，看图的人
        # 却以为那是模型水平，据此得出「系统不行」的结论。
        #
        # 这里只做**搬运**：把 trace 上已有的 degraded 标记列出来，
        # 不在此新增任何降级判断 —— 判断只发生在各节点内部，保持单一口径。
        degraded_stages = [
            event.stage
            for event in outcome.trace.events
            if event.payload_out.get("degraded")
        ]

        return ChatResponse(
            session_id=outcome.session_id,
            trace_id=outcome.trace_id,
            reply=outcome.final_answer,
            needs_followup=outcome.needs_followup,
            followup_questions=list(outcome.state.get("followup_questions") or []),
            specialties=list(results),
            specialty_names=[
                str(item.get("specialty_name") or item.get("specialty") or key)
                for key, item in results.items()
            ],
            risk=RiskInfo(
                level=level,
                label=risk_badge(level),
                advice=risk_advice(level),
                is_emergency=level >= int(RiskLevel.EMERGENCY),
                signals=list(
                    (outcome.state.get("rule_signals") or [])
                    or ((outcome.state.get("risk") or {}).get("signals") or [])
                ),
                # 契约层一致性标记（2026-10-01 P0-B2）：只透出，不改判级。
                # 从 state 里读，而不是重新判断——判断只有一处（risk_screening），
                # 在这里再算一遍就会出现第二个判级口径。
                needs_review=bool((outcome.state.get("risk") or {}).get("needs_review") or False),
            ),
            # 免责声明由安全层给出，不由模型决定要不要写（第 41 节）。
            # 即使模型这轮没写，前端展示的也一定是这一份（输出安检已确保
            # 正文里也补上了）。
            disclaimer=DISCLAIMER_TEXT,
            finished=outcome.finished,
            elapsed_ms=outcome.elapsed_ms,
            degraded=bool(degraded_stages),
            degraded_stages=degraded_stages,
            degraded_stage_labels=[stage_label(key) for key in degraded_stages],
        )


def _has_symptom(symptom: dict[str, Any]) -> bool:
    """症状要不要落库。

    空症状记录（每一轮都写一条、绝大多数是空的）会让 `symptom_records`
    变成一张全是 NULL 的表，真正有内容的那些反而淹没在里面。
    `raw_text` 也算一条内容：模型没抽出结构化字段时，原始描述仍值得留下。
    """
    if not symptom:
        return False
    return any(
        symptom.get(field)
        for field in ("body_part", "symptoms", "duration", "raw_text")
    )


def _session_status(risk_level: int, *, partial: bool) -> str:
    """会话状态（第 45 节 `sessions.status`）。

    取值与 `db/models.py` 里 `Session.status` 的列注释一致：

        active     进行中，用户还可以继续问
        emergency  曾触发急症短路的会话，历史列表里能一眼看出来
        closed     用户已结束（本函数不写，见下）

    高风险会话标成 `emergency`，因为这类记录是用户最可能需要回头找的。

    ⚠ 这里曾经有两处错误，根子是同一个：**把一轮的结果当成整场会话的结论**。

    1. `outcome.finished` 曾被映射成 `closed`。但 `finished` 的含义是
       「**本轮**的图跑到了终点」——第一轮跑完它就是 True，而用户显然
       还可以接着说「大概三四天了」。于是每轮回复都把会话标成已结束，
       还顺手写了 `ended_at`（见 `db/repository.py::update_session_context`），
       结果是历史列表里**所有**会话都显示已结束，这个状态从此没有信息量。
       现在 `closed` 不再由本函数写入，只留给将来「主动结束问诊」那个动作。

    2. 风险等级曾取**本轮**的 `outcome.risk_level`。一轮急症之后用户接着问
       「那我该挂哪个科」，本轮风险是 0，会话就会从 `emergency` 掉回 `active`
       ——而 `medical_context.risk_level` 是**只升不降**的（第 41 节）。
       两者不一致时以医疗上下文为准，所以调用方传进来的是累积等级。
    """
    if partial:
        return "active"
    if risk_level >= int(RiskLevel.EMERGENCY):
        return "emergency"
    return "active"


#: 无状态，共用一个实例即可。
conversation_service = ConversationService()

__all__ = ["ConversationService", "conversation_service"]
