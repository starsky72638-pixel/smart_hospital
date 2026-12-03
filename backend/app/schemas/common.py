"""跨模块共享的枚举与基类（对应完善程序文档第 13、40 节）。

职责边界：只放**被多个领域共用**的枚举与极小的基类。
领域对象（用户/症状/文件/Agent 输入输出）放在同级的其他模块里。

这些枚举是「结构化输出」原则（第 73 节原则九）的落地基础：
Agent 之间传递的是受约束的枚举值，而不是自由文本，主 Agent 才能可靠地
比较风险等级、判断调用哪个专科。
"""

from __future__ import annotations

from enum import Enum, IntEnum


class IntentType(str, Enum):
    """用户意图（第 9.1 节用户意图识别）。

    Input Analyzer 节点输出该枚举，决定主图的走向：
    补充症状类意图继续走完整分析流程，纯咨询类意图可以直接回答。
    """

    DESCRIBE_SYMPTOM = "describe_symptom"
    """初次描述症状。"""

    SUPPLEMENT_SYMPTOM = "supplement_symptom"
    """补充已有症状的信息（时长、诱因等）。"""

    UPLOAD_IMAGE = "upload_image"
    """上传了图片（患处照片）。"""

    UPLOAD_REPORT = "upload_report"
    """上传了检查报告/化验单。"""

    ASK_HISTORY = "ask_history"
    """询问既往咨询结果。"""

    ASK_ADVICE = "ask_advice"
    """询问就医建议/该挂什么科。"""

    OTHER = "other"
    """其他闲聊或系统性问题。"""


class RiskLevel(IntEnum):
    """统一风险等级（第 40 节）。

    数值即等级（0-4），可直接比较大小取最大值。
    """

    GENERAL = 0
    """一般咨询，无需立即就医。"""

    WATCH = 1
    """建议关注，可观察变化。"""

    RECENT_VISIT = 2
    """建议近期就医，预约相关专科。"""

    URGENT = 3
    """需要尽快就医。"""

    EMERGENCY = 4
    """紧急风险，建议立即急诊。"""

    @classmethod
    def clamp(cls, value: int | None) -> "RiskLevel":
        """把任意整数钳到合法等级，None 视为 0。

        LLM 返回结构化 JSON 时可能给出越界值（如 5 或 -1），
        这里统一收口，避免非法等级流进后续比较。
        """
        if value is None:
            return cls.GENERAL
        return cls(max(0, min(4, int(value))))


class SpecialtyKey(str, Enum):
    """当前专科集合（第 17 节）。

    取值必须与 `app.config.agent_config.SPECIALTIES` 的 `key` 一致；
    单元测试会校验两者同步，避免新增专科时漏改。

    ⚠ 2026-09-28「五官科合并」：原 `ENT = "ent"` 与
    `OPHTHALMOLOGY = "ophthalmology"` 已合并为 `ENT_EYE = "ent_eye"`。
    注意**模型面仍输出细粒度科室名**（眼科 / 耳鼻喉科），合并发生在
    `agent_config.ROUTING_LABEL_TO_KEY` 映射层——这里只是系统的 Agent 名单。
    """

    DERMATOLOGY = "dermatology"
    ORTHOPEDICS = "orthopedics"
    ENT_EYE = "ent_eye"


class FileKind(str, Enum):
    """上传文件的业务分类（第 44 节）。"""

    IMAGE = "image"
    """症状图片（患处照片）。"""

    REPORT = "report"
    """检查报告 / 化验单 / 影像报告。"""


class NodeStage(str, Enum):
    """主图阶段名（第 12 节流程 + 第 47 节前端状态展示）。

    前端只看到这些**阶段状态**，看不到模型的内部推理（第 46 节明确要求
    不要把 Chain of Thought 暴露给用户）。
    """

    INPUT_GUARDRAIL = "input_guardrail"
    INPUT_ANALYSIS = "input_analysis"
    MULTIMODAL_ANALYSIS = "multimodal_analysis"
    SYMPTOM_EXTRACTION = "symptom_extraction"
    RISK_SCREENING = "risk_screening"
    EMERGENCY_RESPONSE = "emergency_response"
    FOLLOWUP_ASK = "followup_ask"
    SPECIALIST_DISPATCH = "specialist_dispatch"
    SPECIALTY_ANALYSIS = "specialty_analysis"
    RESULT_FUSION = "result_fusion"
    RISK_REVIEW = "risk_review"
    FINALIZE = "finalize"
    OUTPUT_GUARDRAIL = "output_guardrail"


#: 阶段 → 前端展示文案（第 47 节「Agent 状态展示」）。
#: 刻意用用户能读懂的话，而不是节点名。
STAGE_LABELS: dict[str, str] = {
    NodeStage.INPUT_GUARDRAIL.value: "正在进行安全检查",
    NodeStage.INPUT_ANALYSIS.value: "正在理解您的问题",
    NodeStage.MULTIMODAL_ANALYSIS.value: "正在分析图片",
    NodeStage.SYMPTOM_EXTRACTION.value: "正在整理症状信息",
    NodeStage.RISK_SCREENING.value: "正在评估风险",
    NodeStage.EMERGENCY_RESPONSE.value: "发现需要紧急处理的情况",
    NodeStage.FOLLOWUP_ASK.value: "正在整理需要补充的信息",
    NodeStage.SPECIALIST_DISPATCH.value: "正在分派专科分析",
    NodeStage.SPECIALTY_ANALYSIS.value: "正在进行专科评估",
    NodeStage.RESULT_FUSION.value: "正在综合各专科意见",
    NodeStage.RISK_REVIEW.value: "正在复核风险等级",
    NodeStage.FINALIZE.value: "正在整理结果",
    NodeStage.OUTPUT_GUARDRAIL.value: "正在做输出安全检查",
}


def stage_label(stage: str) -> str:
    """取阶段的中文展示文案，未知阶段回退为原文。"""
    return STAGE_LABELS.get(stage, stage)


__all__ = [
    "FileKind",
    "IntentType",
    "NodeStage",
    "RiskLevel",
    "STAGE_LABELS",
    "SpecialtyKey",
    "stage_label",
]
