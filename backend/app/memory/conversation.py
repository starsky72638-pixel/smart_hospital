"""对话记忆（对应完善程序文档第 42、43 节）。

职责边界：**读写一个会话的消息流水**，以及从流水里提炼出「上一轮结论摘要」。

第 43 节的硬要求：不把原始聊天记录塞进模型上下文
------------------------------------------------
原文列了三条理由——Token 增长、信息混乱、旧症状影响当前判断。
所以本模块提供两种读取方式，调用方必须分清楚：

    history()  给**人**看的（历史页原样展示全部消息）
    summary()  给**模型**看的（上一轮的结论摘要，几十字）

`graph/state.py` 的 `initial_state(prior_summary=...)` 接的是后者。
把 `history()` 的结果拼进 Prompt 是本项目里最容易犯又最难发现的一类错误：
它不会报错，只会让模型越聊越糊涂，而且 Token 账单会替你先发现。

只增不改
--------
消息流水不做更新与删除（`delete_session_data()` 是整会话级联删除，属于
用户主动清空记录）。「用户补充了症状」这件事**不修改旧消息**，
而是新增一条消息、并更新医疗上下文——旧消息记录的是「他当时说了什么」，
改了它，历史页就不再是聊天记录了。
"""

from __future__ import annotations

from typing import Any, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.db import repository as repo
from app.logging_config import get_logger
from app.schemas.user import SessionMessage

logger = get_logger(__name__)

#: 摘要最多取上一轮结论的前多少字。
#: 摘要是给模型当背景用的，不是给人读的——几百字已经足够说明「上一轮
#: 判断了什么方向」，再多就变成把完整回答重新灌回上下文。
_SUMMARY_LIMIT = 400


def _to_message(row: Any) -> SessionMessage:
    """把消息表行转成 API 契约对象。"""
    return SessionMessage(
        id=row.id,
        role=row.role,
        content=row.content,
        attachment_ids=list(row.attachment_ids or []),
        meta=dict(row.meta or {}),
        created_at=row.created_at,
    )


class ConversationMemory:
    """一个会话的消息流水。

    无状态：不缓存消息、不持有连接，每次调用都由调用方传入 `AsyncSession`。
    这样它天然参与调用方的事务——Service 层把「写消息 + 写结果」放进同一个
    `session_scope()` 时，本类不会从中途提交一半。
    """

    async def history(
        self, session: AsyncSession, session_id: str, *, limit: int = 200
    ) -> list[SessionMessage]:
        """按时间正序取出会话消息（给历史页展示用）。"""
        rows = await repo.list_messages(session, session_id=session_id, limit=limit)
        return [_to_message(row) for row in rows]

    async def append_user(
        self,
        session: AsyncSession,
        *,
        session_id: str,
        content: str,
        attachment_ids: Sequence[str] = (),
        meta: dict[str, Any] | None = None,
    ) -> SessionMessage:
        """追加一条用户消息。

        ⚠ 应当在**调用模型之前**写。模型调用可能耗时十几秒并失败，
        把用户的原话先落库，失败后重试或翻历史时才不会看到一段空白对话。
        """
        row = await repo.add_message(
            session,
            session_id=session_id,
            role="user",
            content=content,
            attachment_ids=list(attachment_ids),
            meta=meta,
        )
        return _to_message(row)

    async def append_assistant(
        self,
        session: AsyncSession,
        *,
        session_id: str,
        content: str,
        meta: dict[str, Any] | None = None,
    ) -> SessionMessage:
        """追加一条助手回复。"""
        row = await repo.add_message(
            session,
            session_id=session_id,
            role="assistant",
            content=content,
            meta=meta,
        )
        return _to_message(row)

    async def message_count(self, session: AsyncSession, session_id: str) -> int:
        """会话消息数，用于自动生成标题。"""
        return await repo.count_messages(session, session_id=session_id)

    async def summary(self, session: AsyncSession, session_id: str) -> str:
        """上一轮留下的信息，喂给本轮当背景（第 43 节）。

        取上一轮**最终结果**的开头，而不是最后一条助手消息：
        追问那一轮的助手消息只是一句「请问持续多久了」，
        对模型理解病情没有任何贡献，反而会占掉 Prompt 里的位置。
        只有真的产出了九段式结果的那一轮，才有值得带走的信息。

        还没有任何一轮产出过结果时（典型：上一轮只是追问），
        **退回用户的首条消息**，而不是返回空串。

        为什么不能返回空串（2026-10-01 实测）
        --------------------------------------
        `prior_summary` 是目前唯一把「用户最初问的是什么」带进后续轮次的通道，
        而 `user_text` 只装**本轮**输入。用户很常见的用法是：第一轮把症状和诉求
        （「你建议我吃什么药」）一起说清楚，第二轮只回答系统追问的部位与时长。
        此时若摘要为空，最终回答那一轮就再也看不到最初那句诉求——
        实测该轮 finalize 的提示词里，「吃什么药」零命中，正文也一个字没提用药。

        返回的是**用户自己的原话**，因此仍然满足第 43 节「不把原始聊天记录
        塞进模型上下文」的要求：只有一句、且被截断到 `_SUMMARY_LIMIT`。
        """
        result = await repo.get_latest_result(session, session_id=session_id)
        answer = (result.answer or "").strip() if result is not None else ""

        if not answer:
            first = await self._first_user_text(session, session_id)
            if not first:
                return ""
            if len(first) <= _SUMMARY_LIMIT:
                return first
            return f"{first[:_SUMMARY_LIMIT]}…（以上为用户最初描述，已截断）"

        if len(answer) <= _SUMMARY_LIMIT:
            return answer
        return f"{answer[:_SUMMARY_LIMIT]}…（以上为上一轮结论摘要，已截断）"

    async def _first_user_text(self, session: AsyncSession, session_id: str) -> str:
        """会话里用户说的第一句有效内容（最早的一条用户消息）。"""
        rows = await repo.list_messages(session, session_id=session_id, limit=200)
        for row in rows:
            if row.role == "user":
                text = (row.content or "").strip()
                if text:
                    return text
        return ""

    async def auto_title(self, session: AsyncSession, session_id: str) -> str:
        """没有标题时，用首条用户消息生成一个。

        会话列表里全叫「新的问诊」等于没有列表，用户找不到任何一次咨询。
        """
        rows = await repo.list_messages(session, session_id=session_id, limit=1)
        if not rows:
            return ""
        first = (rows[0].content or "").strip().replace("\n", " ")
        if not first:
            return ""
        return first[:20] + ("…" if len(first) > 20 else "")


#: 无状态，共用一个实例即可。
conversation_memory = ConversationMemory()

__all__ = ["ConversationMemory", "conversation_memory"]
