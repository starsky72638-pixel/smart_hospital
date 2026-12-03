"""用户与会话契约（对应完善程序文档第 45、48、66 节）。

职责边界：定义 Session API 的请求/响应形状。不含鉴权逻辑
（在 `app/api/deps.py`）与持久化逻辑（在 `app/services/session_service.py`）。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

#: 轻量登录允许的昵称长度。文档第 70 节 MVP 要求「用户登录」，
#: 但不做密码——昵称只用于在界面上区分是谁的咨询记录。
NICKNAME_MIN = 1
NICKNAME_MAX = 24


class UserLoginRequest(BaseModel):
    """轻量登录请求。"""

    nickname: str = Field(
        min_length=NICKNAME_MIN,
        max_length=NICKNAME_MAX,
        description="用户昵称，用于标识本人咨询记录",
    )


class UserOut(BaseModel):
    """用户信息响应。`token` 由前端存 localStorage，后续请求放在 Header。"""

    id: str
    nickname: str
    role: str = "user"
    token: str
    created_at: datetime


class SessionCreateRequest(BaseModel):
    """创建问诊会话请求。标题可省略，后端会用首条症状自动生成。"""

    title: str = Field(default="", max_length=200)


class SessionSummary(BaseModel):
    """会话列表项（第 5.1 节「历史咨询」）。"""

    id: str
    title: str
    status: str
    risk_level: int | None = None
    specialty_keys: list[str] = Field(default_factory=list)
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class SessionDetail(BaseModel):
    """会话详情（第 48 节 Session API 的「恢复会话」）。

    恢复一个会话需要三部分：消息记录（对话记忆）、结构化医疗上下文
    （第 42 节 Medical Context Memory）、当前阶段（前端还原状态展示）。
    """

    id: str
    title: str
    status: str
    current_stage: str | None = None
    risk_level: int | None = None
    specialty_keys: list[str] = Field(default_factory=list)
    medical_context: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    messages: list["SessionMessage"] = Field(default_factory=list)


class SessionMessage(BaseModel):
    """会话中的一条消息。"""

    id: str
    role: str
    content: str
    attachment_ids: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class SessionListOut(BaseModel):
    """会话列表响应（含分页信息）。"""

    total: int
    items: list[SessionSummary] = Field(default_factory=list)


SessionDetail.model_rebuild()

__all__ = [
    "NICKNAME_MAX",
    "NICKNAME_MIN",
    "SessionCreateRequest",
    "SessionDetail",
    "SessionListOut",
    "SessionMessage",
    "SessionSummary",
    "UserLoginRequest",
    "UserOut",
]
