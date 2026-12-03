"""用户与会话接口（对应完善程序文档第 48 节）。

    POST   /api/users              轻量登录，签发 token
    POST   /api/sessions           新建问诊会话
    GET    /api/sessions           列出历史会话
    GET    /api/sessions/{id}      恢复会话（消息 + 医疗上下文 + 当前阶段）
    DELETE /api/sessions/{id}      删除会话及其派生数据

职责边界：只做**参数校验 → 调 Service → 组装响应**。
本模块不 import 任何数据库或模型相关的东西。
"""

from __future__ import annotations

from fastapi import APIRouter, Query, status

from app.api.deps import CurrentUserDep
from app.logging_config import get_logger
from app.schemas.user import (
    SessionCreateRequest,
    SessionDetail,
    SessionListOut,
    UserLoginRequest,
    UserOut,
)
from app.services.session_service import session_service

logger = get_logger(__name__)

router = APIRouter(tags=["session"])


@router.post(
    "/api/users",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
    summary="轻量登录（输入昵称，换取 token）",
)
async def login(payload: UserLoginRequest) -> UserOut:
    """输入昵称进入系统（第 66 节的 MVP 形态）。

    没有密码。`token` 是唯一的凭证，前端存 localStorage，
    后续请求放 `Authorization: Bearer <token>`。

    ⚠ 每次调用都会**新建**一个用户，不按昵称找回历史——
    昵称不是秘密，按昵称找回等于「输入张三就能看到张三的全部咨询记录」。
    详见 `services/session_service.py` 的模块文档。
    """
    return await session_service.login(payload.nickname)


@router.post(
    "/api/sessions",
    response_model=SessionDetail,
    status_code=status.HTTP_201_CREATED,
    summary="新建问诊会话",
)
async def create_session(
    payload: SessionCreateRequest, user: CurrentUserDep
) -> SessionDetail:
    """新建一个会话。标题可以留空，后端会用首条症状自动命名。"""
    return await session_service.create_session(user.id, payload.title)


@router.get(
    "/api/sessions", response_model=SessionListOut, summary="列出历史会话"
)
async def list_sessions(
    user: CurrentUserDep,
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> SessionListOut:
    """按最近更新倒序列出本人的会话（第 5.1 节「历史咨询」）。"""
    return await session_service.list_sessions(user.id, limit=limit, offset=offset)


@router.get(
    "/api/sessions/{session_id}",
    response_model=SessionDetail,
    summary="恢复会话",
)
async def get_session(session_id: str, user: CurrentUserDep) -> SessionDetail:
    """取出会话的消息、医疗上下文与当前阶段，供前端还原一次问诊。

    这个接口是「历史咨询 → 继续问」的关键：只给消息列表是不够的，
    第 42 节的医疗上下文（已确认的症状、做过的专科分析）必须一起回来，
    否则用户点进旧会话再问一句，系统会忘记之前聊过什么。
    """
    return await session_service.get_detail(session_id, user_id=user.id)


@router.delete(
    "/api/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="删除会话",
)
async def delete_session(session_id: str, user: CurrentUserDep) -> None:
    """删除会话及其全部派生数据（消息、症状、结果、Trace）。"""
    await session_service.delete_session(session_id, user_id=user.id)


__all__ = ["router"]
