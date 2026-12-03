"""ORM 表定义（对应完善程序文档第 45 节数据层）。

四类数据与文档第 45 节的对应关系：

    用户数据      users
    会话数据      sessions / messages
    医疗分析数据  symptom_records / analyses / analysis_results
    文件数据      files
    （另加）      traces —— 第 55/56 节可观测性与 Trace

设计约定
--------
1. 主键统一用 32 位 uuid hex 字符串。问诊 ID 会被写进日志与前端 URL，
   自增整数会泄漏业务量级，也便于将来分库。
2. 时间统一 `DATETIME` 存 UTC 朴素时间（`utcnow()`），避免多机时区歧义。
3. 结构化数据用 MySQL 原生 `JSON` 列，而不是拼字符串——第 73 节原则九要求
   Agent 之间传递结构化医疗上下文，存的时候也不该丢结构。
4. 所有医疗分析表都带 `trace_id`，第 55 节要求能回答「最终风险等级是谁决定的」。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    """朴素 UTC 时间。MySQL DATETIME 不存时区，这里统一为 UTC。"""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    """所有 ORM 模型的基类。"""

    type_annotation_map = {dict[str, Any]: JSON, list[str]: JSON}


# ---------------------------------------------------------------------------
# 用户数据
# ---------------------------------------------------------------------------


class User(Base):
    """用户（对应文档第 66 节权限系统的「普通用户」）。

    轻量会话用户：只需昵称即可开始问诊，token 由后端签发。
    `role` 字段为第 66 节的「医生 / 医疗人员 / 系统管理员 / Agent 管理员」预留，
    future 增加密码认证时在此表追加 `password_hash` 即可，无需改动其他代码。
    """

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    token: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    nickname: Mapped[str] = mapped_column(String(64))
    role: Mapped[str] = mapped_column(String(32), default="user")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


# ---------------------------------------------------------------------------
# 会话数据
# ---------------------------------------------------------------------------


class Session(Base):
    """一次问诊会话。

    `medical_context` 是第 42 节 Medical Context Memory 的落库位置：
    已确认症状、症状持续时间、变化、用户补充信息、已完成的专科分析。
    第 43 节明确要求不要把原始聊天历史当上下文喂给模型，
    所以结构化上下文单独存这一列，与 `messages` 表分离。
    """

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    title: Mapped[str] = mapped_column(String(200), default="新的问诊")
    # active    进行中（用户随时可以接着说下一轮）
    # emergency 首次触发急症短路后**一直保持**，不因下一轮风平浪静而回落
    # closed    用户主动结束。目前没有「结束问诊」入口，所以这个值暂时写不进来，
    #           保留它是为了让将来加这个动作时不必改列宽/迁移历史数据。
    # 注意：**不要**把「本轮图跑完了」当成 closed——那是每一轮都会发生的事，
    #       见 `services/conversation_service.py::_session_status`。
    status: Mapped[str] = mapped_column(String(16), default="active")
    # 当前所处阶段的展示文案（第 47 节 Agent 状态展示），便于前端恢复时还原
    current_stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    risk_level: Mapped[int | None] = mapped_column(Integer, nullable=True)
    specialty_keys: Mapped[list[str]] = mapped_column(JSON, default=list)
    medical_context: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=utcnow, onupdate=utcnow
    )
    ended_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    __table_args__ = (Index("ix_sessions_user_updated", "user_id", "updated_at"),)


class Message(Base):
    """对话消息（第 42 节 Conversation Memory）。

    `attachment_ids` 保存本条消息关联的图片/报告，避免在 Agent State 里
    塞二进制（第 44 节要求 State 只保存文件引用）。
    """

    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    # user / assistant
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    attachment_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    # 该轮助手回复的结构化元信息：风险等级、调用的专科、阶段等
    meta: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    __table_args__ = (Index("ix_messages_session_created", "session_id", "created_at"),)


# ---------------------------------------------------------------------------
# 文件数据
# ---------------------------------------------------------------------------


class FileRecord(Base):
    """上传的文件（第 44 节文件与图片系统）。

    第 44 节要求「Agent State 保存文件引用和必要的解析信息，而不是大量二进制」，
    故磁盘路径与解析结果存这里，State 里只留 `id`。
    """

    __tablename__ = "files"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    session_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    # image = 症状图片；report = 检查报告/化验单
    kind: Mapped[str] = mapped_column(String(16), default="image")
    original_name: Mapped[str] = mapped_column(String(255))
    stored_path: Mapped[str] = mapped_column(String(512))
    mime: Mapped[str] = mapped_column(String(128), default="image/jpeg")
    size_bytes: Mapped[int] = mapped_column(Integer)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    # 报告类文件的文本抽取结果（PDF 走 pypdf），图片类为空
    parsed_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


# ---------------------------------------------------------------------------
# 医疗分析数据
# ---------------------------------------------------------------------------


class SymptomRecord(Base):
    """结构化症状（第 9.2 节症状信息抽取的落库形态）。"""

    __tablename__ = "symptom_records"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    body_part: Mapped[str] = mapped_column(String(128), default="")
    symptoms: Mapped[list[str]] = mapped_column(JSON, default=list)
    duration: Mapped[str] = mapped_column(String(128), default="")
    severity: Mapped[str] = mapped_column(String(64), default="")
    trend: Mapped[str] = mapped_column(String(128), default="")
    triggers: Mapped[list[str]] = mapped_column(JSON, default=list)
    relievers: Mapped[list[str]] = mapped_column(JSON, default=list)
    accompanying: Mapped[list[str]] = mapped_column(JSON, default=list)
    raw_text: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class SpecialtyAnalysis(Base):
    """一个专科子 Agent 的一次分析结果（第 20 节统一输出）。

    调用失败也要落库（status=failed），否则第 55 节「哪个 Agent 出错」无法回答。
    """

    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    trace_id: Mapped[str] = mapped_column(String(32), index=True)
    specialty: Mapped[str] = mapped_column(String(32), index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    risk_level: Mapped[int] = mapped_column(Integer, default=0)
    # 第 55 节：使用哪个模型、哪个 Prompt 版本产生的这条结果
    model: Mapped[str] = mapped_column(String(128), default="")
    prompt_id: Mapped[str] = mapped_column(String(128), default="")
    prompt_version: Mapped[str] = mapped_column(String(32), default="")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    # ok / failed / unavailable
    status: Mapped[str] = mapped_column(String(16), default="ok")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class AnalysisResult(Base):
    """一轮问诊的最终结果（第 39 节九段式最终回答）。"""

    __tablename__ = "analysis_results"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    session_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("sessions.id", ondelete="CASCADE"), index=True
    )
    trace_id: Mapped[str] = mapped_column(String(32), index=True)
    risk_level: Mapped[int] = mapped_column(Integer, default=0)
    # 完整最终回答（Markdown 文本），前端直接渲染
    answer: Mapped[str] = mapped_column(Text, default="")
    # 第 39 节的九个分节，结构化保存以便将来做评估（第 57 节）
    sections: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    # 融合后的专科结果（第 37/38 节），保留冲突检测与优先级排序的依据
    fused: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    safety_flags: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


# ---------------------------------------------------------------------------
# 可观测性
# ---------------------------------------------------------------------------


class TraceRecord(Base):
    """一次问诊中的单个阶段记录（第 56 节 Trace）。

    第 56 节要求每个 Trace 覆盖 User Input → Multimodal → Symptom →
    Risk → Routing → MCP Call → Fusion → Final Response。每个节点写一条。
    """

    __tablename__ = "traces"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(32), index=True)
    session_id: Mapped[str] = mapped_column(String(32), index=True)
    seq: Mapped[int] = mapped_column(Integer, default=0)
    # 阶段名（input_analysis / risk_screening / specialty_call / fusion ...）
    stage: Mapped[str] = mapped_column(String(64), index=True)
    node: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(16), default="ok")
    payload_in: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    payload_out: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    model: Mapped[str] = mapped_column(String(128), default="")
    prompt_id: Mapped[str] = mapped_column(String(128), default="")
    prompt_version: Mapped[str] = mapped_column(String(32), default="")
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    __table_args__ = (Index("ix_traces_trace_seq", "trace_id", "seq"),)


__all__ = [
    "AnalysisResult",
    "Base",
    "FileRecord",
    "Message",
    "Session",
    "SpecialtyAnalysis",
    "SymptomRecord",
    "TraceRecord",
    "User",
    "utcnow",
]
