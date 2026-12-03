"""对话与结果的 API 契约（对应完善程序文档第 39、46、47、48 节）。

职责边界：定义 Chat API 与 Result API 的请求/响应形状。

第 46 节要求「不建议直接向用户暴露完整的 Chain of Thought / 内部推理过程」，
所以本模块里**没有**任何存放模型推理文本（reasoning）的字段；模型的推理依据
只进 Trace（第 55/56 节，供管理后台排查），不进面向用户的响应。

⚠ `StageEvent.digest` 不是这条规则的例外
---------------------------------------
它装的是节点**已经算出来、并且本来就随最终答复交付给用户**的结构化产物
（抽到的症状字段、风险等级与命中的危险信号、图像客观观察、被选中的专科与
分诊依据）。换句话说它是**换了个位置展示**，而不是**新暴露**了一份原本
不给用户看的东西。允许与禁止的边界逐条写在 `graph/stage_digest.py` 的
模块文档里——改这个字段前先读那里。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """发送一轮消息。"""

    session_id: str = Field(description="会话 id")
    content: str = Field(default="", max_length=4000, description="用户输入的文本")
    #: 用户本轮附带的文件（图片或报告）。第 44 节：只传引用。
    attachment_ids: list[str] = Field(default_factory=list)


class StageEvent(BaseModel):
    """SSE 推送的阶段状态（第 46/47 节）。

    这是前端「Agent 状态展示」的唯一数据来源。
    第 47 节的例子：

        ● 已获取症状
        ● 已分析图片
        ● 正在进行眼科分析
    """

    stage: str = Field(description="阶段 key，取自 NodeStage")
    label: str = Field(description="面向用户的中文文案")
    status: str = Field(default="running", description="running / done / error")
    detail: str = Field(default="", description="可选的补充说明，如「眼科」")
    digest: str = Field(
        default="",
        description=(
            "该步骤的**结构化产出摘要**（多行文本），供前端思考链展开区展示。"
            "只在 `status=done` 时可能有值——节点跑完才知道自己产出了什么。"
            "口径见 `graph/stage_digest.py`：只包含本来就交付给用户的结构化"
            "结果（症状字段 / 风险等级与危险信号 / 图像观察 / 分诊专科与依据），"
            "**不含**模型的内部推理（第 46 节）。字段为空时前端不渲染展开区。"
        ),
    )


class RiskInfo(BaseModel):
    """风险信息。`level` 为第 40 节的 0-4 级。"""

    level: int = 0
    label: str = Field(default="", description="等级中文名，如「紧急风险」")
    advice: str = Field(default="", description="对应的就医建议")
    is_emergency: bool = Field(default=False)
    signals: list[str] = Field(
        default_factory=list,
        description="急症信号。注意是**会话级累积**的：可能含更早轮次命中过的信号",
    )
    #: 契约层一致性标记（2026-10-01 P0-B2）：等级为紧急，但规则层与模型自称的
    #: signals 都印证不了任何已知危险类别时置 True。**判级不变**，只表示
    #: 「这条结论需要人工复核」。由来见 `graph/nodes.py::_unmatched_emergency_signals`。
    needs_review: bool = Field(
        default=False,
        description="高风险结论缺少印证，需人工复核（不影响 level）",
    )


class ChatResponse(BaseModel):
    """一轮问诊的完整响应。"""

    session_id: str
    trace_id: str
    reply: str = Field(description="助手回复正文（Markdown）")
    #: 是否需要用户补充信息（第 12 节的追问分支）
    needs_followup: bool = Field(default=False)
    followup_questions: list[str] = Field(default_factory=list)
    #: 本轮调用了哪些专科（用于前端展示「已调用」）
    specialties: list[str] = Field(default_factory=list)
    specialty_names: list[str] = Field(default_factory=list)
    risk: RiskInfo = Field(default_factory=RiskInfo)
    disclaimer: str = Field(default="", description="医疗安全声明，前端必须展示")
    #: 是否已产出最终九段式结果（第 39 节）
    finished: bool = Field(default=False)
    elapsed_ms: int = 0
    #: 本轮是否有环节走了**确定性兜底**（第 64 节）
    degraded: bool = Field(
        default=False,
        description=(
            "true 表示本轮至少有一个环节没能由模型产出、改由代码兜底"
            "（例如融合失败退回各专科原始拼接）。前端应当显式提示，"
            "不要让降级结果看起来与正常结果一模一样。"
        ),
    )
    degraded_stages: list[str] = Field(
        default_factory=list,
        description=(
            "走了兜底的环节 stage key（如 result_fusion），与 "
            "degraded_stage_labels 一一对应。给 key 是为了让前端复用自己那套"
            "阶段文案与图标，不必依赖后端措辞。"
        ),
    )
    degraded_stage_labels: list[str] = Field(
        default_factory=list,
        description="同上各环节的中文名，便于直接展示，也保证接口自解释。",
    )


class ResultSections(BaseModel):
    """第 39 节的九段式最终回答。"""

    symptom_summary: str = Field(default="", description="一、症状总结")
    analysis_direction: str = Field(default="", description="二、初步分析方向")
    specialty_analysis: list[dict[str, Any]] = Field(
        default_factory=list, description="三、相关专科分析"
    )
    concerns: list[str] = Field(default_factory=list, description="四、可能需要进一步关注的问题")
    missing_info: list[str] = Field(default_factory=list, description="五、建议补充的信息")
    suggested_exams: list[str] = Field(default_factory=list, description="六、建议检查")
    care_advice: str = Field(default="", description="七、就医建议")
    risk_notice: str = Field(default="", description="八、风险提示")
    disclaimer: str = Field(default="", description="九、免责声明")


class ResultOut(BaseModel):
    """最终分析结果（第 48 节 Result API）。"""

    id: str
    session_id: str
    trace_id: str
    risk: RiskInfo = Field(default_factory=RiskInfo)
    answer: str = Field(default="", description="完整九段式回答")
    sections: ResultSections = Field(default_factory=ResultSections)
    #: 因调用失败而未能提供的专科，第 64 节要求如实告知
    unavailable_specialties: list[str] = Field(default_factory=list)
    created_at: datetime


__all__ = [
    "ChatRequest",
    "ChatResponse",
    "ResultOut",
    "ResultSections",
    "RiskInfo",
    "StageEvent",
]
