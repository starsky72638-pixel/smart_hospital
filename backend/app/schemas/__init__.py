"""数据契约层（对应完善程序文档第 3 节 schemas 目录）。

文档第 3 节列出本层应包含：用户信息 / 症状信息 / 图片信息 / Agent 输入 / Agent 输出。
对应到本包的模块：

    common.py     共享枚举（意图、风险等级、专科 key、阶段）
    user.py       用户与会话
    symptom.py    结构化症状与多模态医疗上下文
    image.py      文件与图片
    agent_io.py   Main Agent 与专科子 Agent 之间的统一信封
    result.py     面向 API 的对话与结果契约

为什么契约要集中一层
------------------
第 73 节原则九要求「Agent 之间传递结构化医疗上下文，而不是互相传递自然语言
聊天记录」。集中定义契约是这条原则能落地的前提：任何两个模块之间的数据形状
都必须先在这里出现，才可能被校验和测试。
"""

from __future__ import annotations

from app.schemas.agent_io import (
    FinalAnswer,
    FollowUpDecision,
    FollowUpQuestion,
    FusionResult,
    InputAnalysis,
    MediaObservation,
    MultimodalAnalysis,
    RiskAssessment,
    RoutingDecision,
    SpecialistRequest,
    SpecialistResult,
)
from app.schemas.common import (
    FileKind,
    IntentType,
    NodeStage,
    RiskLevel,
    SpecialtyKey,
    stage_label,
)
from app.schemas.image import FileOut, FileUploadResponse
from app.schemas.result import (
    ChatRequest,
    ChatResponse,
    ResultOut,
    ResultSections,
    RiskInfo,
    StageEvent,
)
from app.schemas.symptom import MediaAsset, MedicalContext, SymptomProfile
from app.schemas.user import (
    SessionCreateRequest,
    SessionDetail,
    SessionListOut,
    SessionMessage,
    SessionSummary,
    UserLoginRequest,
    UserOut,
)

__all__ = [
    "ChatRequest",
    "ChatResponse",
    "FileKind",
    "FileOut",
    "FileUploadResponse",
    "FinalAnswer",
    "FollowUpDecision",
    "FollowUpQuestion",
    "FusionResult",
    "InputAnalysis",
    "IntentType",
    "MediaAsset",
    "MediaObservation",
    "MedicalContext",
    "MultimodalAnalysis",
    "NodeStage",
    "ResultOut",
    "ResultSections",
    "RiskAssessment",
    "RiskInfo",
    "RiskLevel",
    "RoutingDecision",
    "SessionCreateRequest",
    "SessionDetail",
    "SessionListOut",
    "SessionMessage",
    "SessionSummary",
    "SpecialistRequest",
    "SpecialistResult",
    "SpecialtyKey",
    "StageEvent",
    "SymptomProfile",
    "UserLoginRequest",
    "UserOut",
    "stage_label",
]
