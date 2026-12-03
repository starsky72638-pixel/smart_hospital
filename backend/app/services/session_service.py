"""用户与会话（对应完善程序文档第 45、48、66 节）。

职责边界：**轻量会话用户的登录，以及问诊会话的增删查。**

第 66 节要求权限系统，第 70 节的 MVP 范围只取「用户登录」这一小步。
本阶段的实现是一句话：**昵称只用于标识，token 才是凭证。**

为什么每次登录都新建一个用户
---------------------------
不在登录时「按昵称找回已有用户」，是因为**昵称不是秘密**：

- 找回的话，任何人在登录框里输入「张三」就拿到了张三的全部咨询记录。
  这不是一个「MVP 先这样」的问题——它是一条真实的越权路径，
  而代价是零：新建用户的实现反而更简单。
- 不找回的代价只是「清空浏览器缓存后历史不见了」。
  用户真正的凭证（localStorage 里的 token）只要没丢，历史就一直在。

`role` 字段按第 66 节保留，本阶段恒为 `user`，留给将来接真实认证。
"""

from __future__ import annotations

import secrets
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.db import repository as repo
from app.db.engine import session_scope
from app.logging_config import get_logger
from app.memory import conversation_memory
from app.schemas.user import (
    NICKNAME_MAX,
    NICKNAME_MIN,
    SessionDetail,
    SessionListOut,
    SessionMessage,
    SessionSummary,
    UserOut,
)
from app.services.errors import ForbiddenError, NotFoundError, ValidationError

logger = get_logger(__name__)

#: token 长度（字节）。32 字节 = 256 位，URL 安全编码后 43 个字符。
#: 这是**唯一的凭证**，不能像早期草案那样用 `user_id` 或时间戳凑一个。
_TOKEN_BYTES = 32


def issue_token() -> str:
    """签发一个会话 token。"""
    return secrets.token_urlsafe(_TOKEN_BYTES)


class SessionService:
    """用户登录与问诊会话的生命周期。"""

    async def login(self, nickname: str) -> UserOut:
        """轻量登录：给昵称，换一个 token（第 48 节 `POST /api/users`）。"""
        cleaned = (nickname or "").strip()
        if not (NICKNAME_MIN <= len(cleaned) <= NICKNAME_MAX):
            raise ValidationError(
                f"昵称长度需在 {NICKNAME_MIN}-{NICKNAME_MAX} 个字符之间。"
            )

        async with session_scope() as session:
            user = await repo.create_user(
                session, nickname=cleaned, token=issue_token()
            )
            logger.info("用户登录 | 昵称=%s | id=%s", cleaned, user.id)
            return UserOut(
                id=user.id,
                nickname=user.nickname,
                role=user.role,
                token=user.token,
                created_at=user.created_at,
            )

    async def resolve_token(self, token: str) -> Any | None:
        """按 token 取用户，供 API 层的鉴权依赖使用。

        返回 ORM 行而不是 Pydantic 对象：调用方需要的是 `id`，
        而每次请求都构造一遍 `UserOut`（含 `created_at` 序列化）是白费。
        """
        if not token:
            return None
        async with session_scope() as session:
            return await repo.get_user_by_token(session, token)

    async def create_session(self, user_id: str, title: str = "") -> SessionDetail:
        """新建一个问诊会话（第 48 节 `POST /api/sessions`）。"""
        async with session_scope() as session:
            row = await repo.create_session(
                session, user_id=user_id, title=(title or "").strip() or "新的问诊"
            )
            logger.info("新建会话 | id=%s | 用户=%s", row.id, user_id)
            return self._to_detail(row, messages=[])

    async def list_sessions(
        self, user_id: str, *, limit: int = 50, offset: int = 0
    ) -> SessionListOut:
        """列出用户的会话（第 5.1 节「历史咨询」）。"""
        limit = max(1, min(int(limit), 100))
        async with session_scope() as session:
            rows = await repo.list_sessions(
                session, user_id=user_id, limit=limit, offset=max(0, offset)
            )
            total = await repo.count_sessions(session, user_id=user_id)

            items = []
            for row in rows:
                items.append(
                    SessionSummary(
                        id=row.id,
                        title=row.title,
                        status=row.status,
                        risk_level=row.risk_level,
                        specialty_keys=list(row.specialty_keys or []),
                        message_count=await repo.count_messages(
                            session, session_id=row.id
                        ),
                        created_at=row.created_at,
                        updated_at=row.updated_at,
                    )
                )
            return SessionListOut(total=total, items=items)

    async def get_detail(
        self, session_id: str, *, user_id: str, with_messages: bool = True
    ) -> SessionDetail:
        """取会话详情，用于恢复一次问诊（第 48 节）。

        恢复需要三部分：消息记录（对话记忆）、医疗上下文（第 42 节）、
        当前阶段（前端还原状态展示）。
        """
        async with session_scope() as session:
            row = await self._owned(session, session_id, user_id)
            messages: list[SessionMessage] = []
            if with_messages:
                messages = await conversation_memory.history(session, session_id)
            return self._to_detail(row, messages=messages)

    async def require_owned(
        self, session_id: str, *, user_id: str
    ) -> dict[str, Any]:
        """校验会话存在且属于该用户，返回它的几个关键字段。

        Service 层内部用（`conversation_service` 在写消息前要确认一遍），
        返回 dict 而不是 ORM 行：跨出 `session_scope()` 之后 ORM 对象就
        脱离了会话，属性访问会在异步下抛 `MissingGreenlet`。
        """
        async with session_scope() as session:
            row = await self._owned(session, session_id, user_id)
            return {
                "id": row.id,
                "user_id": row.user_id,
                "title": row.title,
                "status": row.status,
            }

    async def delete_session(self, session_id: str, *, user_id: str) -> None:
        """删除会话及其派生数据（用户主动清空咨询记录）。"""
        async with session_scope() as session:
            await self._owned(session, session_id, user_id)
            await repo.delete_session_data(session, session_id=session_id)
            logger.info("会话已删除 | id=%s | 用户=%s", session_id, user_id)

    async def rename_if_default(self, session_id: str) -> None:
        """会话还是默认标题时，用首条用户消息自动命名。

        历史列表里全是「新的问诊」等于没有列表。只在标题仍是默认值时改，
        用户手改过的标题不会被覆盖。
        """
        async with session_scope() as session:
            row = await repo.get_session(session, session_id)
            if row is None or row.title not in ("", "新的问诊"):
                return
            title = await conversation_memory.auto_title(session, session_id)
            if not title:
                return
            await repo.update_session_context(session, session_id, title=title)

    # ------------------------------------------------------------------

    async def _owned(self, session: AsyncSession, session_id: str, user_id: str) -> Any:
        """取会话并校验归属。

        两种情况对外都抛 404、但日志分开记：告诉调用方「id 存在但不是你的」
        本身就是一次信息泄露（可以用来枚举别人的会话 id）。
        """
        row = await repo.get_session(session, session_id)
        if row is None:
            raise NotFoundError(f"会话不存在：{session_id}")
        if row.user_id != user_id:
            logger.warning(
                "越权访问会话 | 会话=%s | 归属=%s | 请求者=%s",
                session_id,
                row.user_id,
                user_id,
            )
            raise ForbiddenError(f"会话不存在：{session_id}")
        return row

    @staticmethod
    def _to_detail(row: Any, *, messages: list[SessionMessage]) -> SessionDetail:
        """把会话表行转成 API 契约对象。"""
        return SessionDetail(
            id=row.id,
            title=row.title,
            status=row.status,
            current_stage=row.current_stage,
            risk_level=row.risk_level,
            specialty_keys=list(row.specialty_keys or []),
            medical_context=dict(row.medical_context or {}),
            created_at=row.created_at,
            updated_at=row.updated_at,
            messages=messages,
        )


#: 无状态，共用一个实例即可。
session_service = SessionService()

__all__ = ["SessionService", "issue_token", "session_service"]
