"""API 层的依赖注入（对应完善程序文档第 48、66 节）。

职责边界：**把 HTTP 请求里的凭证变成当前用户**。鉴权只有这一处实现。

认证方式：`Authorization: Bearer <token>`
--------------------------------------
token 由 `POST /api/users` 签发，前端存 localStorage，每个请求带上。

⚠ 为什么不支持 `?token=xxx` 查询参数
------------------------------------
查询参数会进服务器访问日志、进浏览器历史、进 `Referer` 头。
一个能读全部咨询记录的凭证出现在日志里，等于把病史写进了日志文件。
「EventSource 不能带 Header」这个理由看起来像在逼人用查询参数，
但本项目的流式接口是 **POST**（要发用户输入），`EventSource` 本来就
不支持 POST——前端用的是 `fetch()` + 流式读取，带 Header 没有任何障碍。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header

from app.logging_config import get_logger
from app.services.errors import NotFoundError
from app.services.session_service import session_service

logger = get_logger(__name__)


class CurrentUser:
    """当前登录用户（第 66 节）。

    刻意带 `role`：本阶段恒为 `user`，但鉴权依赖已经认识这个概念，
    将来加管理接口时只需改一处判断，不用把 `user_id` 换成别的东西。
    """

    __slots__ = ("id", "nickname", "role", "token")

    def __init__(self, *, id: str, nickname: str, role: str, token: str) -> None:
        self.id = id
        self.nickname = nickname
        self.role = role
        self.token = token

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return f"<CurrentUser {self.nickname!r} role={self.role}>"


async def current_user(
    authorization: str = Header(default="", description="Bearer <token>"),
) -> CurrentUser:
    """从请求头解析当前用户。

    Raises:
        NotFoundError: 未携带 token，或 token 无效。

    ⚠ 「未登录」与「token 失效」返回**同一个** 404：前端只需要一种处理方式
    （清掉本地 token，回到登录页）。区分开来只会让前端多一个分支，
    而用户看不懂「凭证过期」和「未登录」的区别。
    """
    token = _parse_bearer(authorization)
    if not token:
        raise NotFoundError("未登录，请先输入昵称进入。")

    user = await session_service.resolve_token(token)
    if user is None:
        logger.info("token 无效或已失效，要求重新登录")
        raise NotFoundError("登录状态已失效，请重新输入昵称进入。")

    return CurrentUser(
        id=user.id, nickname=user.nickname, role=user.role, token=user.token
    )


def _parse_bearer(value: str) -> str:
    """从 `Authorization` 头里取出 token。

    容错地接受裸 token（不带 `Bearer ` 前缀）：第三方工具与
    `scripts/smoke_test.py` 手工拼请求时很容易漏掉前缀，
    为此返回 401 只会让人以为服务坏了。
    """
    text = (value or "").strip()
    if not text:
        return ""
    if text.lower().startswith("bearer "):
        return text[7:].strip()
    return text


#: 路由上常用的依赖简写：`async def f(user: CurrentUserDep)`。
#:
#: ⚠ 必须是 `Annotated[...]` 而不是 `CurrentUserDep = Depends(current_user)`。
#: 后者会让 FastAPI 把一个 `Depends` **实例**当成类型注解去解析参数，
#: 报 `AttributeError: 'Depends' object has no attribute '__mro__'`——
#: 而且是在应用启动时装配路由那一刻才炸，堆栈一路指到 pydantic 内部。
CurrentUserDep = Annotated[CurrentUser, Depends(current_user)]

__all__ = ["CurrentUser", "CurrentUserDep", "current_user"]
