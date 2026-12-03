"""数据仓储（对应完善程序文档第 45 节）。

职责边界：只做「对象 ↔ 表」的转换与查询，**不管事务**。
事务边界由调用方用 `app.db.session_scope()` 控制。这样同一轮的
「写消息 + 写症状 + 写分析 + 写 Trace」可以放在一个事务里，避免半截数据。

为什么不用 SQLAlchemy `relationship()`
------------------------------------
异步下懒加载会抛 `MissingGreenlet`，必须处处 `selectinload`，容易踩坑。
这里保持显式查询：需要关联数据时由 Service 层按 id 显式取。
代价是查询多几行，收益是执行时机完全可预测。
"""

from __future__ import annotations

import uuid
from typing import Any, Sequence

from sqlalchemy import delete, desc, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AnalysisResult,
    FileRecord,
    Message,
    Session,
    SpecialtyAnalysis,
    SymptomRecord,
    TraceRecord,
    User,
    utcnow,
)


def new_id() -> str:
    """生成 32 位主键。"""
    return uuid.uuid4().hex


# ---------------------------------------------------------------------------
# 用户
# ---------------------------------------------------------------------------


async def create_user(
    session: AsyncSession, *, nickname: str, token: str, role: str = "user"
) -> User:
    """新建用户并签发 token（第 66 节权限系统的普通用户）。"""
    user = User(id=new_id(), token=token, nickname=nickname, role=role)
    session.add(user)
    await session.flush()
    return user


async def get_user_by_token(session: AsyncSession, token: str) -> User | None:
    """按 token 取用户。API 层用它做鉴权。"""
    result = await session.execute(select(User).where(User.token == token))
    return result.scalar_one_or_none()


async def touch_user(session: AsyncSession, user_id: str) -> None:
    """更新用户最近活跃时间。"""
    await session.execute(
        update(User).where(User.id == user_id).values(last_seen_at=utcnow())
    )


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------


async def create_session(
    session: AsyncSession, *, user_id: str, title: str = "新的问诊"
) -> Session:
    """新建问诊会话。"""
    row = Session(id=new_id(), user_id=user_id, title=title, medical_context={})
    session.add(row)
    await session.flush()
    return row


async def get_session(session: AsyncSession, session_id: str) -> Session | None:
    """按 id 取会话。"""
    result = await session.execute(select(Session).where(Session.id == session_id))
    return result.scalar_one_or_none()


async def list_sessions(
    session: AsyncSession, *, user_id: str, limit: int = 50, offset: int = 0
) -> Sequence[Session]:
    """列出用户的会话，按最近更新倒序（第 5.1 节「历史咨询」）。"""
    result = await session.execute(
        select(Session)
        .where(Session.user_id == user_id)
        .order_by(desc(Session.updated_at))
        .limit(limit)
        .offset(offset)
    )
    return result.scalars().all()


async def count_sessions(session: AsyncSession, *, user_id: str) -> int:
    """统计用户会话总数，供分页使用。"""
    from sqlalchemy import func

    result = await session.execute(
        select(func.count()).select_from(Session).where(Session.user_id == user_id)
    )
    return int(result.scalar() or 0)


async def update_session_context(
    session: AsyncSession,
    session_id: str,
    *,
    medical_context: dict[str, Any] | None = None,
    title: str | None = None,
    status: str | None = None,
    current_stage: str | None = None,
    risk_level: int | None = None,
    specialty_keys: list[str] | None = None,
) -> None:
    """局部更新会话。只写入传入的字段，None 表示不改。"""
    values: dict[str, Any] = {"updated_at": utcnow()}
    if medical_context is not None:
        values["medical_context"] = medical_context
    if title is not None:
        values["title"] = title
    if status is not None:
        values["status"] = status
        # 只有真正结束才盖结束时间。`emergency` 曾经也走这一支，但急症标记
        # 是**粘性**的（见 `db/models.py` 的列注释）：用户完全可以在
        # 「胸痛」之后接着问「那我现在该挂哪个科」，那个会话还没结束，
        # 把 `ended_at` 钉在第一次急症的时刻，会话时长从此就是错的。
        if status == "closed":
            values["ended_at"] = utcnow()
    if current_stage is not None:
        values["current_stage"] = current_stage
    if risk_level is not None:
        values["risk_level"] = risk_level
    if specialty_keys is not None:
        values["specialty_keys"] = specialty_keys

    await session.execute(update(Session).where(Session.id == session_id).values(**values))


# ---------------------------------------------------------------------------
# 消息（第 42 节 Conversation Memory）
# ---------------------------------------------------------------------------


async def add_message(
    session: AsyncSession,
    *,
    session_id: str,
    role: str,
    content: str,
    attachment_ids: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> Message:
    """追加一条消息。"""
    row = Message(
        id=new_id(),
        session_id=session_id,
        role=role,
        content=content,
        attachment_ids=attachment_ids or [],
        meta=meta or {},
    )
    session.add(row)
    await session.flush()
    return row


async def list_messages(
    session: AsyncSession, *, session_id: str, limit: int = 200
) -> Sequence[Message]:
    """按时间正序列出会话消息。"""
    result = await session.execute(
        select(Message)
        .where(Message.session_id == session_id)
        .order_by(Message.created_at, Message.id)
        .limit(limit)
    )
    return result.scalars().all()


async def count_messages(session: AsyncSession, *, session_id: str) -> int:
    """统计会话消息数，用于自动生成会话标题。"""
    from sqlalchemy import func

    result = await session.execute(
        select(func.count()).select_from(Message).where(Message.session_id == session_id)
    )
    return int(result.scalar() or 0)


# ---------------------------------------------------------------------------
# 文件（第 44 节）
# ---------------------------------------------------------------------------


async def create_file(
    session: AsyncSession,
    *,
    user_id: str,
    session_id: str | None,
    kind: str,
    original_name: str,
    stored_path: str,
    mime: str,
    size_bytes: int,
    sha256: str,
    width: int | None = None,
    height: int | None = None,
    parsed_text: str | None = None,
) -> FileRecord:
    """登记一个上传文件。"""
    row = FileRecord(
        id=new_id(),
        user_id=user_id,
        session_id=session_id,
        kind=kind,
        original_name=original_name,
        stored_path=stored_path,
        mime=mime,
        size_bytes=size_bytes,
        sha256=sha256,
        width=width,
        height=height,
        parsed_text=parsed_text,
    )
    session.add(row)
    await session.flush()
    return row


async def get_file(session: AsyncSession, file_id: str) -> FileRecord | None:
    """按 id 取文件元信息。"""
    result = await session.execute(select(FileRecord).where(FileRecord.id == file_id))
    return result.scalar_one_or_none()


async def list_files(session: AsyncSession, file_ids: Sequence[str]) -> list[FileRecord]:
    """按 id 批量取文件，保持传入顺序。"""
    if not file_ids:
        return []
    result = await session.execute(
        select(FileRecord).where(FileRecord.id.in_(list(file_ids)))
    )
    by_id = {row.id: row for row in result.scalars().all()}
    return [by_id[fid] for fid in file_ids if fid in by_id]


# ---------------------------------------------------------------------------
# 结构化症状（第 9.2 节）
# ---------------------------------------------------------------------------


async def add_symptom_record(
    session: AsyncSession, *, session_id: str, data: dict[str, Any]
) -> SymptomRecord:
    """保存一次症状抽取结果。"""
    row = SymptomRecord(
        id=new_id(),
        session_id=session_id,
        body_part=data.get("body_part", ""),
        symptoms=list(data.get("symptoms", [])),
        duration=data.get("duration", ""),
        severity=data.get("severity", ""),
        trend=data.get("trend", ""),
        triggers=list(data.get("triggers", [])),
        relievers=list(data.get("relievers", [])),
        accompanying=list(data.get("accompanying", [])),
        raw_text=data.get("raw_text", ""),
    )
    session.add(row)
    await session.flush()
    return row


async def get_latest_symptom(
    session: AsyncSession, *, session_id: str
) -> SymptomRecord | None:
    """取该会话最近一次症状记录。"""
    result = await session.execute(
        select(SymptomRecord)
        .where(SymptomRecord.session_id == session_id)
        .order_by(desc(SymptomRecord.created_at))
        .limit(1)
    )
    return result.scalar_one_or_none()


# ---------------------------------------------------------------------------
# 专科分析（第 20 节）
# ---------------------------------------------------------------------------


async def add_specialty_analysis(
    session: AsyncSession, *, session_id: str, trace_id: str, data: dict[str, Any]
) -> SpecialtyAnalysis:
    """保存一个专科子 Agent 的结果（含失败记录）。"""
    row = SpecialtyAnalysis(
        id=new_id(),
        session_id=session_id,
        trace_id=trace_id,
        specialty=data.get("specialty", ""),
        payload=data.get("payload", {}),
        risk_level=int(data.get("risk_level", 0)),
        model=data.get("model", ""),
        prompt_id=data.get("prompt_id", ""),
        prompt_version=str(data.get("prompt_version", "")),
        latency_ms=int(data.get("latency_ms", 0)),
        status=data.get("status", "ok"),
        error=data.get("error"),
    )
    session.add(row)
    await session.flush()
    return row


async def list_specialty_analyses(
    session: AsyncSession, *, session_id: str
) -> Sequence[SpecialtyAnalysis]:
    """列出会话的全部专科分析记录。"""
    result = await session.execute(
        select(SpecialtyAnalysis)
        .where(SpecialtyAnalysis.session_id == session_id)
        .order_by(SpecialtyAnalysis.created_at)
    )
    return result.scalars().all()


# ---------------------------------------------------------------------------
# 最终结果（第 39 节）
# ---------------------------------------------------------------------------


async def add_analysis_result(
    session: AsyncSession, *, session_id: str, trace_id: str, data: dict[str, Any]
) -> AnalysisResult:
    """保存一轮问诊的最终结果。"""
    row = AnalysisResult(
        id=new_id(),
        session_id=session_id,
        trace_id=trace_id,
        risk_level=int(data.get("risk_level", 0)),
        answer=data.get("answer", ""),
        sections=data.get("sections", {}),
        fused=data.get("fused", {}),
        safety_flags=list(data.get("safety_flags", [])),
    )
    session.add(row)
    await session.flush()
    return row


async def get_latest_result(
    session: AsyncSession, *, session_id: str
) -> AnalysisResult | None:
    """取会话最新的最终结果（第 48 节 Result API）。"""
    result = await session.execute(
        select(AnalysisResult)
        .where(AnalysisResult.session_id == session_id)
        .order_by(desc(AnalysisResult.created_at))
        .limit(1)
    )
    return result.scalar_one_or_none()


async def list_results(
    session: AsyncSession, *, session_id: str
) -> Sequence[AnalysisResult]:
    """列出会话的全部结果。"""
    result = await session.execute(
        select(AnalysisResult)
        .where(AnalysisResult.session_id == session_id)
        .order_by(AnalysisResult.created_at)
    )
    return result.scalars().all()


# ---------------------------------------------------------------------------
# Trace（第 55/56 节）
# ---------------------------------------------------------------------------


async def add_traces(
    session: AsyncSession, records: Sequence[dict[str, Any]]
) -> None:
    """批量写入 Trace 记录。一次问诊的多个阶段一次落库，避免多次往返。"""
    if not records:
        return
    session.add_all(
        [
            TraceRecord(
                id=item.get("id") or new_id(),
                trace_id=item["trace_id"],
                session_id=item["session_id"],
                seq=int(item.get("seq", 0)),
                stage=item.get("stage", ""),
                node=item.get("node", ""),
                status=item.get("status", "ok"),
                payload_in=item.get("payload_in", {}),
                payload_out=item.get("payload_out", {}),
                model=item.get("model", ""),
                prompt_id=item.get("prompt_id", ""),
                prompt_version=str(item.get("prompt_version", "")),
                latency_ms=int(item.get("latency_ms", 0)),
                error=item.get("error"),
            )
            for item in records
        ]
    )
    await session.flush()


async def list_traces(
    session: AsyncSession, *, trace_id: str
) -> Sequence[TraceRecord]:
    """按 trace_id 取完整调用链（第 56 节，供管理后台排查）。"""
    result = await session.execute(
        select(TraceRecord)
        .where(TraceRecord.trace_id == trace_id)
        .order_by(TraceRecord.seq)
    )
    return result.scalars().all()


async def delete_session_data(session: AsyncSession, *, session_id: str) -> None:
    """删除会话及其派生数据（用户主动删除咨询记录）。"""
    for table in (SpecialtyAnalysis, AnalysisResult, TraceRecord, SymptomRecord, Message):
        await session.execute(delete(table).where(table.session_id == session_id))
    await session.execute(delete(Session).where(Session.id == session_id))


__all__ = [
    "add_analysis_result",
    "add_message",
    "add_specialty_analysis",
    "add_symptom_record",
    "add_traces",
    "count_messages",
    "count_sessions",
    "create_file",
    "create_session",
    "create_user",
    "delete_session_data",
    "get_file",
    "get_latest_result",
    "get_latest_symptom",
    "get_session",
    "get_user_by_token",
    "list_files",
    "list_messages",
    "list_results",
    "list_sessions",
    "list_specialty_analyses",
    "list_traces",
    "new_id",
    "touch_user",
    "update_session_context",
]
