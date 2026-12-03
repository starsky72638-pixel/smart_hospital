"""Agent 输入输出契约（对应完善程序文档第 19、20、27、37、38 节）。

职责边界：定义 Main Agent 与专科子 Agent 之间的**标准信封**。
本模块不含任何模型调用或业务逻辑。

第 19/20 节要求「所有专业 Agent 接收统一格式的上下文」「所有专业 Agent 都必须
返回统一的结构化结果」。`SpecialistRequest` 与 `SpecialistResult` 就是这两个统一
格式。第 73 节原则三「统一抽象接口」由此保证：新增科室只要收发这两个对象，
Main Agent 不需要知道它的内部实现。
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import IntentType, RiskLevel
from app.schemas.symptom import MedicalContext, SymptomProfile


def _as_str_list(value: Any) -> list[str]:
    """把模型可能返回的字符串/None 归一化成字符串列表。"""
    if value is None:
        return []
    if isinstance(value, str):
        parts = [
            chunk.strip()
            for chunk in value.replace("、", ",").replace("，", ",").split(",")
        ]
        return [p for p in parts if p]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value)]


# ---------------------------------------------------------------------------
# Main Agent 各节点的输出（第 14 节）
# ---------------------------------------------------------------------------


class InputAnalysis(BaseModel):
    """Input Analyzer 节点的输出（第 14.1 节）。"""

    intent: IntentType = Field(default=IntentType.DESCRIBE_SYMPTOM, description="用户意图")
    has_symptom: bool = Field(default=False, description="是否包含症状描述")
    has_image: bool = Field(default=False, description="是否包含图片")
    has_report: bool = Field(default=False, description="是否包含报告")
    normalized_text: str = Field(default="", description="规整后的用户主诉")
    reasoning: str = Field(default="", description="判断依据（进 Trace，不展示给用户）")

    @field_validator("intent", mode="before")
    @classmethod
    def _coerce_intent(cls, value: Any) -> Any:
        """模型可能返回枚举之外的意图，统一回落到 OTHER。"""
        if isinstance(value, IntentType):
            return value
        try:
            return IntentType(str(value).strip().lower())
        except (ValueError, AttributeError):
            return IntentType.OTHER


class MediaObservation(BaseModel):
    """单张图片/报告的理解结果（第 14.2 节 Multimodal Analyzer）。

    第 21 节明确要求：图片只能作为辅助信息，不能单独作为疾病最终诊断依据。
    因此这里的字段被限制为**客观观察**，刻意没有「诊断」字段。
    """

    file_id: str = Field(description="对应的 files 表主键")
    kind: str = Field(default="image", description="image 或 report")
    observation: str = Field(default="", description="客观描述看到的内容")
    quality: str = Field(default="", description="图片质量评价：清晰 / 模糊 / 光线不足")
    related_to_symptom: bool = Field(default=True, description="是否与主诉相关")
    note: str = Field(default="", description="无法识别或无关时的说明")


class MultimodalAnalysis(BaseModel):
    """Multimodal Analyzer 节点的输出。"""

    observations: list[MediaObservation] = Field(default_factory=list)
    summary: str = Field(default="", description="多模态信息汇总，供后续节点使用")


class RiskAssessment(BaseModel):
    """风险分析结果（第 14.4 节 Risk Analyzer + 第 40 节风险等级）。"""

    #: 由规则层/框架代码填充、不该让模型输出的字段（与 SpecialistResult
    #: 的 `_framework_fields` 同理）。`ModelGateway._schema_payload` 生成 Ollama
    #: grammar 时会剔除它们，并把剩余字段全部设为 required。
    #:
    #: 为什么必须剔除 `rule_hits` / `source`：
    #:   - `rule_hits` = 规则引擎命中的规则 id、`source` = 结论来源，都由第 41 节
    #:     的规则层或 `merged_with_rule()` 填充，模型不知道也不该编它们。
    #:   - 若把它们留给模型（且 required），模型只能凭字面瞎猜，会把 Prompt 里
    #:     「必须警惕的高危征象」清单逐条否定后塞进 `rule_hits` 数组，导致输出
    #:     无限膨胀、打满 max_tokens 被截断，进而被 extract_json 误解析成 list
    #:     （曾致 risk_analysis / risk_review 连续 3 次失败）。
    #:
    #: `needs_review`（2026-10-01 B2 新增）同理必须剔除：它是**契约层的一致性
    #: 标记**，由 `graph/nodes.py::risk_screening` 依据「规则层与模型层是否互相
    #: 印证」算出。把它留在 grammar 里，等于给已有的 5 个字段再加一个 required
    #: 布尔位——那会改变模型面契约、让此前所有 risk 轮次的输出指纹不再可比，
    #: 而且模型也会照抄/乱填它。
    _framework_fields: ClassVar[set[str]] = {"rule_hits", "source", "needs_review"}

    level: int = Field(default=0, description="风险等级 0-4")
    is_emergency: bool = Field(default=False, description="是否存在急症风险")
    needs_immediate_care: bool = Field(default=False, description="是否需要立即就医")
    signals: list[str] = Field(default_factory=list, description="命中的危险信号")
    rationale: str = Field(default="", description="判断依据")
    # 规则层与模型层分别给出结论，便于第 41 节的安全审计定位分歧
    rule_hits: list[str] = Field(default_factory=list, description="规则引擎命中的规则 id")
    source: str = Field(default="model", description="结论来源：rule / model / merged")
    #: 契约层一致性标记（**不改判级**）：模型给出紧急等级，但规则层与它自称的
    #: `signals` 都印证不了任何已知危险类别时置 True，供人工复核与统计。
    #: 由来见 `graph/nodes.py::_unmatched_emergency_signals`。
    needs_review: bool = Field(default=False, description="高风险结论缺少规则层印证，需人工复核")

    @field_validator("signals", "rule_hits", mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> list[str]:
        return _as_str_list(value)

    @property
    def risk_level(self) -> RiskLevel:
        """钳位后的风险等级枚举。"""
        return RiskLevel.clamp(self.level)

    def merged_with_rule(self, rule_level: RiskLevel, hits: list[str]) -> "RiskAssessment":
        """把规则层结论与模型层结论合并，**取较高风险**。

        第 41 节要求安全层不能完全依赖 LLM 守规矩。规则命中而模型没识别到时，
        必须以规则为准——这正是「独立安全层」的意义。
        """
        final_level = max(self.risk_level, rule_level)
        return RiskAssessment(
            level=int(final_level),
            is_emergency=final_level >= RiskLevel.EMERGENCY or self.is_emergency,
            needs_immediate_care=(
                final_level >= RiskLevel.URGENT or self.needs_immediate_care
            ),
            signals=list(dict.fromkeys([*self.signals, *hits])),
            rationale=self.rationale,
            rule_hits=list(dict.fromkeys([*self.rule_hits, *hits])),
            source="merged" if hits else self.source,
            # ⚠ 必须透传：`emergency_response` 会再用本方法把等级抬到 4，若这里丢掉，
            #   `risk_screening` 打上的待复核标记会在最终落库前被抹掉（8170 正是
            #   risk_screening → emergency_response 这条路径）。
            needs_review=self.needs_review,
        )


class RoutingDecision(BaseModel):
    """专科路由结果（第 16 节专科路由器）。

    第 16 节强调路由不能是「一个问题 → 一个 Agent」，
    必须支持「一个问题 → 多个 Agent」，所以这里是列表。
    """

    #: 路由节点 grammar 的枚举约束（中文科室名）。`ModelGateway._schema_payload`
    #: 读取它，把 `specialties` 数组的 `items` 锁成这 4 个中文值，从源头杜绝
    #: 「幻觉 key」（如 `otolaryngology`/`neurology`）导致的后处理丢弃。
    #:
    #: 注意字段类型仍是 `list[str]`（存英文 key）：enum 只作用于**生成给 Ollama
    #: 的 JSON Schema**，Pydantic 校验保持宽松（str 都接受），避免模型偶发英文
    #: 输出时触发校验失败重试。中文→key 的归一由 `_sanitize_routing` 用
    #: `agent_config.SPECIALTY_ALIASES` 完成，下游 dispatch 拿到的始终是英文 key。
    #:
    #: ⚠ 这 4 个中文值是**模型面标签空间**，自 2026-09-28「五官科合并」起
    #: 不再等于 Agent 名单：眼科与耳鼻喉科都会被 `ROUTING_LABEL_TO_KEY`
    #: 映射到同一个 `ent_eye`（五官科）。**不要**因为合并就把这里改成三值——
    #: 微调 7B 的 routing 任务是用这四个值训出来的，改枚举会立刻让它掉进分布外，
    #: 那等于要求重新训练。这里必须与 `agent_config.SPECIALTY_ROUTING_LABELS`
    #: 保持一致（import 期有断言保证标签 → Agent key 双向完备）。
    _enum_overrides: ClassVar[dict[str, tuple[str, ...]]] = {
        "specialties": ("眼科", "耳鼻喉科", "骨科", "皮肤科"),
    }

    #: 由**框架代码**填充、不该让模型输出的字段。
    #:
    #: `subtypes` 是合并后的细粒度来源（如 `ent_eye → ["eye", "ent"]`），
    #: 由 `_sanitize_routing` 依据模型输出的中文科室名填写。让模型自己输出它
    #: 只会多一份可能自相矛盾的副本，所以在 grammar 里剔除（第 14 节同款处理）。
    _framework_fields: ClassVar[set[str]] = {"subtypes"}

    specialties: list[str] = Field(
        default_factory=list, description="需要调用的专科 key，可为空"
    )
    subtypes: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "专科 key → 命中的细粒度子类（合并科室用，如 ent_eye → [eye, ent]）。"
            "仅供统计与回溯，不参与派发。"
            "⚠ 不能当「眼/耳鼻咽喉」的统计指标：它是模型原始中文标签的**忠实映射**，"
            "而模型对单侧主诉也常同时输出「眼科」+「耳鼻喉科」（见 agent_config."
            "SPECIALTY_LABEL_SUBTYPES 的实测记录），因此两侧子类会同时出现。"
        ),
    )
    reasons: dict[str, str] = Field(
        default_factory=dict, description="专科 key → 选择该专科的理由（进 Trace）"
    )
    focus_questions: dict[str, list[str]] = Field(
        default_factory=dict,
        description="专科 key → 需要该专科重点关注的问题（第 19 节）",
    )
    unmatched_reason: str = Field(
        default="", description="没有任何专科命中时的说明（第 72 节扩展位）"
    )

    @field_validator("specialties", mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> list[str]:
        return _as_str_list(value)


class FollowUpQuestion(BaseModel):
    """追问（第 12 节流程图的「生成追问」分支）。"""

    question: str = Field(default="", description="要问用户的问题")
    missing_fields: list[str] = Field(
        default_factory=list, description="这次追问想补齐的字段"
    )

    @field_validator("missing_fields", mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> list[str]:
        return _as_str_list(value)


class FollowUpDecision(BaseModel):
    """追问节点的模型输出（第 12 节「信息是否足够」分支）。

    与 `FollowUpQuestion` 的区别：那是**一个问题**，这是**这一轮要不要问、
    以及问哪几个**的决策。也正因为要决策「要不要」，`needs_followup` 是关键字段——
    模型可以判断信息已经够了而返回 false，主图据此继续走专科分析。
    """

    needs_followup: bool = Field(default=False, description="是否还需要用户补充信息")
    questions: list[str] = Field(default_factory=list, description="要问的问题，1-3 个")
    missing_fields: list[str] = Field(
        default_factory=list, description="这次追问想补齐的字段名"
    )

    @field_validator("questions", "missing_fields", mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> list[str]:
        return _as_str_list(value)

    def to_questions(self) -> list[FollowUpQuestion]:
        """转成逐条问题。`needs_followup=false` 时返回空列表。"""
        if not self.needs_followup:
            return []
        return [
            FollowUpQuestion(question=q, missing_fields=list(self.missing_fields))
            for q in self.questions
            if q
        ]


# ---------------------------------------------------------------------------
# 子 Agent 统一输入 / 输出（第 19、20、27 节）
# ---------------------------------------------------------------------------


class SpecialistRequest(BaseModel):
    """所有专业 Agent 接收的统一上下文（第 19 节）。

    字段严格对应第 19 节的四组：
      用户症状 / 伴随症状（都来自 symptom）/ 多模态数据 / Main Agent 上下文
    """

    session_id: str = Field(default="", description="会话 id，用于 Trace 串联")
    trace_id: str = Field(default="", description="本次问诊 Trace id")

    # ---- 用户症状（第 19 节第一组）----
    symptom: SymptomProfile = Field(default_factory=SymptomProfile)

    # ---- 多模态数据（第 19 节第三组）----
    medical_context: MedicalContext = Field(default_factory=MedicalContext)

    # ---- Main Agent 上下文（第 19 节第四组）----
    main_agent_hypothesis: str = Field(
        default="", description="Main Agent 的初步判断（非诊断）"
    )
    focus_questions: list[str] = Field(
        default_factory=list, description="需要该专科重点关注的问题"
    )

    @field_validator("focus_questions", mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> list[str]:
        return _as_str_list(value)

    def to_prompt_block(self) -> str:
        """渲染成喂给专科模型的文本块。"""
        blocks = [self.symptom.summary()]
        media_block = self.medical_context.to_prompt_block()
        if media_block:
            blocks.append(media_block)
        if self.main_agent_hypothesis:
            blocks.append(f"【分诊初步判断】{self.main_agent_hypothesis}")
        if self.focus_questions:
            blocks.append(
                "【需要重点关注】\n"
                + "\n".join(f"- {q}" for q in self.focus_questions)
            )
        return "\n\n".join(block for block in blocks if block)


class SpecialistResult(BaseModel):
    """所有专业 Agent 的统一输出（第 20 节）。

    字段与第 20 节的结构图一一对应。注意 `possible_directions` 的表达：
    必须是「可能方向」，不是「你就是某某疾病」（第 20 节明确要求）。
    """

    #: 由**框架代码**填充、且 Pydantic 里有默认值、不该让模型输出的字段。
    #:
    #: `ModelGateway._schema_payload` 生成 Ollama grammar 时会剔除这些字段，
    #: 并把剩余字段全部设为 required。注意 `specialty` / `specialty_name` **保留**：
    #: `specialty` 在 Pydantic 里是必填（无默认值），必须让模型输出（哪怕占位
    #: 空串），否则 model_validate 会报 Field required；这两个值之后由
    #: `SpecialistAgent.analyze` 以注册表为准覆盖。只有纯元信息字段（model、
    #: latency_ms 等）才有默认值、可安全剔除。
    _framework_fields: ClassVar[set[str]] = {
        "model",
        "prompt_id",
        "prompt_version",
        "latency_ms",
        "status",
        "error",
    }

    specialty: str = Field(description="专科 key")
    specialty_name: str = Field(default="", description="专科中文名")

    symptoms_summary: str = Field(default="", description="相关症状总结")
    possible_directions: list[str] = Field(
        default_factory=list, description="可能涉及的疾病方向（非诊断）"
    )
    supporting_symptoms: list[str] = Field(
        default_factory=list, description="支持该方向的症状"
    )
    uncertainties: list[str] = Field(default_factory=list, description="不确定因素")
    suggested_info: list[str] = Field(
        default_factory=list, description="建议补充的信息"
    )
    suggested_exams: list[str] = Field(
        default_factory=list, description="建议检查方向"
    )
    urgency: int = Field(default=0, description="就医紧急程度，取值同风险等级 0-4")
    disclaimer: str = Field(default="", description="专业免责声明")

    # ---- 元信息（不进模型 Prompt，进 Trace 与落库，第 55 节）----
    model: str = Field(default="", description="产生该结果的模型名")
    prompt_id: str = Field(default="", description="使用的 Prompt id")
    prompt_version: str = Field(default="", description="使用的 Prompt 版本")
    latency_ms: int = Field(default=0, description="耗时")
    status: str = Field(default="ok", description="ok / failed / unavailable")
    error: str = Field(default="", description="失败原因")

    @field_validator(
        "possible_directions",
        "supporting_symptoms",
        "uncertainties",
        "suggested_info",
        "suggested_exams",
        mode="before",
    )
    @classmethod
    def _coerce(cls, value: Any) -> list[str]:
        return _as_str_list(value)

    @property
    def urgency_level(self) -> RiskLevel:
        """钳位后的紧急程度。"""
        return RiskLevel.clamp(self.urgency)

    @property
    def is_usable(self) -> bool:
        """是否是可用的分析结果（失败/不可用时为 False）。"""
        return self.status == "ok"

    @classmethod
    def unavailable(
        cls,
        specialty: str,
        specialty_name: str,
        error: str,
        *,
        model: str = "",
        prompt_id: str = "",
        prompt_version: str = "",
    ) -> "SpecialistResult":
        """构造「该专科暂不可用」的占位结果。

        第 64 节明确禁止 Agent 调用失败后主 Agent 自己编一个结果。
        因此这里显式标记 status=unavailable，让融合节点如实告知用户，
        而不是产出看起来正常、实际是幻觉的内容。

        **面向用户的措辞与内部错误分离**：
        `error` 保留技术细节（进日志、Trace 与数据库，供排查），
        `uncertainties` 只告诉用户「这部分意见缺失了、请以面诊为准」。
        把 `Unknown tool: xxx_analysis` 这种字符串直接展示给患者，
        既无意义，也会让人以为系统坏了——实际它只是少了一个专科视角。

        ⚠ `model` / `prompt_version` 虽然这次没产出结论，仍然要填。
        它们是**排查失败原因时最先要看的两个变量**：`analyses` 表里一行
        `status=unavailable` 如果这两列都是空的，事后只能看到「皮肤科失败了」，
        看不到它当时跑在哪个模型、哪一版提示词上——而「换了模型之后这个专科
        开始失败」「Prompt 改了之后解析不出结果」正是最常见的两种故障。
        """
        return cls(
            specialty=specialty,
            specialty_name=specialty_name,
            status="unavailable",
            error=error,
            model=model,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            uncertainties=[
                f"{specialty_name}的专业分析本次未能完成，"
                f"这部分参考意见暂缺，请以医生面诊结论为准。"
            ],
        )


# ---------------------------------------------------------------------------
# 结果融合（第 37、38 节）
# ---------------------------------------------------------------------------


class FusionResult(BaseModel):
    """多专科结果融合（第 37 节）。

    第 37 节要求避免「把多个 Agent 的结果简单拼接」，
    必须做冲突检测、重复信息去除、风险等级重新判断、优先级排序。

    ⚠ P1-E1（2026-10-02）：本类的 `description` **不再是节标题**。
    原先每个字段的 description 就是「一、症状总结」这样的节标题，而提示词
    JSON 示例的值**也是**同一串节标题 ⇒ 模型在提示词与 schema 两处收到一致的
    「可照抄字符串」，把它当内容写进正文（实测泄漏进第六节）。现在 description
    只说**这个字段该装什么**，节标题由 `graph/answer.py` 渲染时写死，两不相干。
    """

    symptom_summary: str = Field(default="", description="用一到两句概括用户主诉（正文，不是标题）")
    analysis_direction: str = Field(
        default="", description="本例的初步分析方向；只写方向不写确诊（正文）"
    )
    specialty_sections: list[dict[str, Any]] = Field(
        default_factory=list, description="各专科意见，按与主诉的相关程度排序"
    )
    concerns: list[str] = Field(
        default_factory=list, description="本例需要进一步关注的问题，每条一句完整的话"
    )
    missing_info: list[str] = Field(default_factory=list, description="本例建议用户补充的信息")
    suggested_exams: list[str] = Field(default_factory=list, description="本例建议的检查方向")
    care_advice: str = Field(default="", description="本例的就医建议：去哪个科、多急（正文）")
    risk_notice: str = Field(
        default="", description="本例的风险提示：出现哪些情况要立即就医（正文）"
    )
    conflicts: list[str] = Field(
        default_factory=list, description="检测到的专科间分歧，没有则空数组"
    )
    unavailable_specialties: list[str] = Field(
        default_factory=list, description="调用失败、必须如实告知的专科"
    )
    risk_level: int = Field(default=0, description="融合后的风险等级")

    @field_validator("concerns", "missing_info", "suggested_exams", "conflicts", "unavailable_specialties", mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> list[str]:
        return _as_str_list(value)


class FinalAnswer(BaseModel):
    """最终回答节点的模型输出（第 39 节）。

    第 39 节要求最终回答是九段式。这里只覆盖其中的**七段**：

    - 第三节「相关专科分析」来自 `FusionResult.specialty_sections`，
      **原样搬运、不经模型改写**。让模型把各专科结论「再总结一遍」，
      就多了一次失真机会，而这一段恰恰是患者最需要准确的部分。
    - 第九节「免责声明」由安全层统一附加（`safety/guardrail.py`），
      属于系统级口径，不该由每次生成决定措辞。

    这两段在 `graph/nodes.py` 的 finalize 节点里拼进去。

    ⚠ P1-E1（2026-10-02）：description 与 `FusionResult` 同族改动 ——
    不再是节标题（原先 `description="一、症状总结"` 与提示词示例值同文，
    7B 会把示例当内容写出来）。见 `FusionResult` 的说明。
    """

    symptom_summary: str = Field(default="", description="用一到两句概括用户主诉（正文，不是标题）")
    analysis_direction: str = Field(
        default="", description="本例的初步分析方向；只写方向不写确诊（正文）"
    )
    concerns: list[str] = Field(
        default_factory=list, description="本例需要进一步关注的问题，每条一句完整的话"
    )
    missing_info: list[str] = Field(default_factory=list, description="本例建议用户补充的信息")
    suggested_exams: list[str] = Field(default_factory=list, description="本例建议的检查方向")
    care_advice: str = Field(default="", description="本例的就医建议：去哪个科、多急（正文）")
    risk_notice: str = Field(
        default="", description="本例的风险提示：出现哪些情况要立即就医（正文）"
    )

    @field_validator("concerns", "missing_info", "suggested_exams", mode="before")
    @classmethod
    def _coerce(cls, value: Any) -> list[str]:
        return _as_str_list(value)


__all__ = [
    "FinalAnswer",
    "FollowUpDecision",
    "FollowUpQuestion",
    "FusionResult",
    "InputAnalysis",
    "MediaObservation",
    "MultimodalAnalysis",
    "RiskAssessment",
    "RoutingDecision",
    "SpecialistRequest",
    "SpecialistResult",
]
