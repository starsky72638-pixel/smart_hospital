"""主 Agent（对应完善程序文档第 8、14、39、54 节）。

职责边界：**主 Agent 的全部模型能力**，一个方法一个节点。
本模块不认识 LangGraph，也不认识数据库——入参出参都是 `app.schemas` 里的领域对象。
把「状态怎么流转」留给 `graph/nodes.py`，把「提示词怎么写」留给 `prompts/`。

第 8 节把主 Agent 定义成「AI 医疗分诊中心 + Agent 编排器」，而不是医生。
落到代码上就是：这里没有任何一处自己给疾病方向，所有疾病方向都必须来自
专科子 Agent 的结果（第 54 节）。本模块唯一的例外是 `analyze_risk()`——
它判断的是「要不要立刻就医」，属于分诊职责，不是诊断。

为什么是「一个类 + 多个方法」而不是「每个节点一个类」
----------------------------------------------------
专科那边用「一个类 + 四份配置」，因为四个专科的**行为完全相同**、只有知识不同。
主 Agent 的九个节点正相反：入参不同、输出 schema 不同、提示词不同，
它们之间没有可复用的行为，硬拆成九个类只会得到九个只有一个方法的类。
真正共用的东西是「取模型、渲染 Prompt、校验输出、记日志」这一套动作，
它们被收敛到 `_complete()` 一个方法里。

错误处理
--------
本模块**让异常向上抛**（`ModelError`），不自己吞。原因：主 Agent 的某个节点失败
和专科失败的性质不同——专科失败只是少一个视角，可以如实告知用户后继续；
而意图识别或风险初筛失败意味着**整条链路失去了前提**，此时返回一个编造的默认值
（例如「风险等级 0」）比报错危险得多。由 `graph/nodes.py` 决定是降级还是中断。
"""

from __future__ import annotations

import asyncio
from typing import Any, Iterable, Mapping, Sequence

from app.agents.base_agent import AgentTimer, AgentUsage, BaseAgent
from app.config.agent_config import (
    SPECIALTIES,
    normalize_specialty_keys,
    routing_catalog_for,
    spec_target,
    subtypes_for_labels,
)
from app.logging_config import get_logger
from app.models import ModelRole
from app.prompts import (
    PROMPT_FINAL_ANSWER,
    PROMPT_FOLLOWUP,
    PROMPT_FUSION,
    PROMPT_INPUT_ANALYSIS,
    PROMPT_MAIN_SYSTEM,
    PROMPT_MULTIMODAL_ANALYSIS,
    PROMPT_OUTPUT_FORMAT,
    PROMPT_RISK_ANALYSIS,
    PROMPT_RISK_REVIEW,
    PROMPT_ROUTING,
    PROMPT_SAFETY,
    PROMPT_SYMPTOM_EXTRACTION,
    PROMPT_UNCERTAINTY,
    asked_questions_block,
    attachments_block,
    focus_questions_block,
    media_block,
    media_list_block,
    risk_block,
    specialist_block,
    specialty_catalog_block,
    symptom_block,
)
from app.rag import routing_evidence_for
from app.schemas.agent_io import (
    FinalAnswer,
    FollowUpDecision,
    FusionResult,
    InputAnalysis,
    MediaObservation,
    MultimodalAnalysis,
    RiskAssessment,
    RoutingDecision,
    SpecialistResult,
)
from app.schemas.common import RiskLevel
from app.schemas.symptom import MediaAsset, SymptomProfile

logger = get_logger(__name__)

#: 主 Agent 的公共策略层（第 32 节 Level 1/2）。
#: 顺序即层级：总纲 → 医疗安全 → 不确定性 → 输出规范。
_MAIN_SYSTEM_PROMPTS: tuple[str, ...] = (
    PROMPT_MAIN_SYSTEM,
    PROMPT_SAFETY,
    PROMPT_UNCERTAINTY,
    PROMPT_OUTPUT_FORMAT,
)

#: 融合与最终回答追加的「不臆造」约束（第 37、64 节）。
#: 这两步是用户真正读到的内容，必须比中间节点更严格。
_SYNTHESIS_PROMPTS: tuple[str, ...] = (
    PROMPT_MAIN_SYSTEM,
    PROMPT_SAFETY,
    PROMPT_UNCERTAINTY,
    PROMPT_OUTPUT_FORMAT,
)


class MainAgent(BaseAgent):
    """主 Agent 的全部节点能力。"""

    key = "main_agent"
    name = "主 Agent"

    @property
    def prompt_ids(self) -> tuple[str, ...]:
        return (
            *_MAIN_SYSTEM_PROMPTS,
            PROMPT_INPUT_ANALYSIS,
            PROMPT_MULTIMODAL_ANALYSIS,
            PROMPT_SYMPTOM_EXTRACTION,
            PROMPT_RISK_ANALYSIS,
            PROMPT_RISK_REVIEW,
            PROMPT_ROUTING,
            PROMPT_FOLLOWUP,
            PROMPT_FUSION,
            PROMPT_FINAL_ANSWER,
        )

    @property
    def model_role(self) -> ModelRole:
        """主 Agent 必须用多模态模型（第 35 节）：它要读用户上传的照片和报告。"""
        return ModelRole.MAIN

    # ---- 内部：一次模型调用的通用流程 ----

    async def _complete(
        self,
        schema: Any,
        prompt_id: str,
        *,
        task: str,
        variables: Mapping[str, Any] | None = None,
        images: Sequence[str] = (),
        policy: tuple[str, ...] = _MAIN_SYSTEM_PROMPTS,
        metadata: Mapping[str, Any] | None = None,
    ) -> Any:
        """渲染 Prompt → 调模型 → 校验输出 → 记日志。

        所有节点的差别只在「用哪个模板、填什么变量、要什么 schema」，
        所以这三件事之外的流程统一收在这里。

        Args:
            schema: 期望的 Pydantic 输出模型，校验失败由模型层回灌重试。
            prompt_id: 任务层模板 id。
            task: 模型层用来选 prompt 的任务标识，同时进 Trace。
            variables: 填进模板 `{{}}` 占位符的变量。
            images: 本轮随文字一起发给模型的图片（data URL），只有多模态节点用。
            policy: 公共策略层的 Prompt id 列表。
            metadata: 传给 provider 的附加上下文（mock 靠它生成合法形状）。
        """
        policy_text = self.prompts.compose(*policy)
        static_task, context_template = self.prompts.split_context(prompt_id)

        system = "\n\n---\n\n".join(b for b in (policy_text, static_task) if b)
        user = self.prompts.render_text(context_template, **dict(variables or {}))

        versions = self.prompt_versions
        with AgentTimer() as timer:
            try:
                result = await self.gateway.acomplete_model(
                    self.model_role,
                    schema=schema,
                    system=system,
                    user=user,
                    images=tuple(images),
                    task=task,
                    metadata={
                        "agent": self.key,
                        "prompt_id": prompt_id,
                        **dict(metadata or {}),
                    },
                )
            except Exception as exc:
                elapsed = timer.elapsed_ms
                self._log_call(
                    AgentUsage(
                        agent_key=f"{self.key}.{task}",
                        role=self.model_role.value,
                        prompt_versions=versions,
                        latency_ms=elapsed,
                        status="error",
                        error=str(exc),
                    )
                )
                raise

        self._log_call(
            AgentUsage(
                agent_key=f"{self.key}.{task}",
                model=self.gateway.provider(self.model_role).model_name,
                role=self.model_role.value,
                prompt_versions=versions,
                latency_ms=timer.elapsed_ms,
                status="ok",
            )
        )
        return result

    # ---- 第 14.1 节 Input Analyzer ----

    async def analyze_input(
        self,
        user_text: str,
        *,
        attachments: Iterable[Mapping[str, Any]] = (),
        prior_symptom: SymptomProfile | None = None,
        prior_summary: str = "",
        **metadata: Any,
    ) -> InputAnalysis:
        """识别用户意图（第 9.1、14.1 节）。"""
        result: InputAnalysis = await self._complete(
            InputAnalysis,
            PROMPT_INPUT_ANALYSIS,
            task="input_analysis",
            variables={
                "user_text": user_text or "（本轮用户没有文字描述）",
                "attachments": attachments_block(attachments),
                "prior_symptom": symptom_block(prior_symptom),
                "prior_summary": prior_summary or "（这是第一轮咨询）",
            },
            metadata={"user_text": user_text, **metadata},
        )
        return result

    # ---- 第 14.2 节 Multimodal Analyzer ----

    async def analyze_media(
        self,
        pending: Sequence[Mapping[str, Any]],
        *,
        user_text: str = "",
        images: Sequence[str] = (),
        **metadata: Any,
    ) -> MultimodalAnalysis:
        """理解图片与报告（第 11、14.2 节）。

        Args:
            pending: 待分析附件清单（`file_id` / `kind` / `name`）。
                清单里**只放需要读图的**——PDF 报告的文字已由
                `multimodal/document.py` 抽出，不需要再花一次视觉调用。
            images: 与 `pending` 顺序对应的图片 data URL。
                只发给主 Agent（多模态模型），专科 Agent 收到的是分析结果文本。
        """
        if not pending:
            # 没有附件就不调模型：省一次调用，也避免模型凭空描述一张不存在的图。
            return MultimodalAnalysis(observations=[], summary="")

        result: MultimodalAnalysis = await self._complete(
            MultimodalAnalysis,
            PROMPT_MULTIMODAL_ANALYSIS,
            task="multimodal_analysis",
            variables={
                "media_list": media_list_block(pending),
                "user_text": user_text or "（本轮用户没有文字描述）",
            },
            images=images,
            metadata={
                "user_text": user_text,
                "file_ids": [item.get("file_id", "") for item in pending],
                **metadata,
            },
        )
        return _align_observations(result, pending)

    # ---- 第 14.3 节 Symptom Extractor ----

    async def extract_symptom(
        self,
        user_text: str,
        *,
        prior_symptom: SymptomProfile | None = None,
        **metadata: Any,
    ) -> SymptomProfile:
        """把自然语言转成结构化症状（第 9.2、14.3 节）。

        返回的是**本轮抽到的增量**，不是合并后的全量——合并交给
        `SymptomProfile.merge()`。分开的好处是「用户这轮说了什么」在 Trace 里
        看得见，出问题时能定位到是哪一轮抽歪了。
        """
        result: SymptomProfile = await self._complete(
            SymptomProfile,
            PROMPT_SYMPTOM_EXTRACTION,
            task="symptom_extraction",
            variables={
                "user_text": user_text or "（本轮用户没有文字描述）",
                "prior_symptom": symptom_block(prior_symptom),
            },
            metadata={"user_text": user_text, **metadata},
        )
        # raw_text 以用户原文为准：模型偶尔会「顺手润色」，而原文是唯一可追溯的
        # 事实来源，问诊记录里不能出现模型改写过的主诉。
        if user_text:
            result.raw_text = user_text
        return result

    # ---- 第 14.4 节 Risk Analyzer ----

    async def analyze_risk(
        self,
        *,
        symptom: SymptomProfile | None = None,
        media: Iterable[MediaAsset | Mapping[str, Any]] = (),
        user_text: str = "",
        **metadata: Any,
    ) -> RiskAssessment:
        """模型侧风险初筛（第 14.4、40 节）。

        ⚠ 这里**不接受规则层命中结果**，只把模型自己看得到的信息喂给它。
        规则结论由调用方在模型返回之后用 `RiskAssessment.merged_with_rule()`
        合并。方法签名里没有 `rule_hits` 参数，是为了让「两路判断在合并前
        不能互相看见」成为类型层面的约束，而不只是注释里的君子协定。

        为什么这件事重要：如果告诉模型「规则命中了 chest_pain」，模型就会顺着
        说「确实有胸痛风险」。模型层于是退化成规则层的回声，两条独立判断变成
        一条——独立安全层（第 41 节）也就名存实亡了。
        """
        result: RiskAssessment = await self._complete(
            RiskAssessment,
            PROMPT_RISK_ANALYSIS,
            task="risk_analysis",
            variables={
                "symptom_block": symptom_block(symptom),
                "media_block": media_block(media),
                "user_text": user_text or "（本轮用户没有文字描述）",
            },
            metadata={"user_text": user_text, **metadata},
        )
        result.level = int(RiskLevel.clamp(result.level))
        result.source = "model"
        return result

    # ---- 第 16 节 专科路由器 ----

    async def route(
        self,
        *,
        symptom: SymptomProfile | None = None,
        media: Iterable[MediaAsset | Mapping[str, Any]] = (),
        user_text: str = "",
        available: Sequence[str] | None = None,
        analyzed: Iterable[str] = (),
        **metadata: Any,
    ) -> RoutingDecision:
        """决定调用哪些专科（第 16 节）。

        Args:
            available: 本轮允许路由到的专科 key。默认全部。
                这是**硬约束**（见下），主要用于测试构造「没有任何专科命中」
                的场景（第 72 节）。
            analyzed: 本会话**之前几轮**已经分析过、本轮仍可再选的专科 key。
                只作为目录里的标注喂给模型，**不是过滤条件**。原因见
                `graph/nodes.py::dispatch` 的说明：症状会变化，
                「已经分析过」不等于「永远不能再分析」。

        路由结果会被**强制收敛到 `available` 之内**。模型偶尔会返回目录里没有的
        key（幻觉，或上一版目录的残留），放行会让 dispatch 去调一个不存在的专科，
        最后以一个「专科不可用」的占位结果结束——用户看到的是系统坏了，
        而实际上路由本身就该被纠正。
        """
        specs = _select_specs(available)
        # RAG：检索路由证据库，为「该去哪个专科」提供外部证据。
        # 检索失败/无结果时返回空串，路由照常基于症状与专科目录判断。
        route_query = user_text or symptom_block(symptom)
        # 病灶 H6：routing_evidence_for 是同步函数（内部可能触发 tokenize 等
        # CPU 段），直接调用会阻塞 asyncio 事件循环、并发下互相卡死。
        # 用 to_thread 把它移出事件循环——注意这**只消除阻塞、不降 CPU 成本**。
        # 其内部 `try/except` 不变，失败仍静默降级为空串（RAG 铁律）。
        routing_evidence = await asyncio.to_thread(routing_evidence_for, route_query)
        result: RoutingDecision = await self._complete(
            RoutingDecision,
            PROMPT_ROUTING,
            task="routing",
            variables={
                "symptom_block": symptom_block(symptom),
                "media_block": media_block(media),
                "user_text": user_text or "（本轮用户没有文字描述）",
                "specialty_catalog": specialty_catalog_block(
                    routing_catalog_for(spec.key for spec in specs),
                    analyzed=analyzed,
                    target_of=spec_target,
                ),
                "routing_evidence": routing_evidence,
            },
            metadata={
                "user_text": user_text,
                "mock_specialties": [spec.key for spec in specs],
                **metadata,
            },
        )
        allowed_keys = [spec.key for spec in specs]
        symptom_text = symptom_block(symptom)
        result = _sanitize_routing(result, allowed_keys)
        result = _keyword_fallback(
            result,
            user_text=user_text,
            symptom_text=symptom_text,
            allowed=allowed_keys,
        )
        # 最后一道闸门：部位优先于字面词（由来见 `_itch_site_guard` 的 docstring）。
        result = _itch_site_guard(
            result,
            user_text=user_text,
            symptom_text=symptom_text,
            allowed=allowed_keys,
        )
        # D-1（2026-10-03）：与上一条**方向相反** —— 上一条处理「非皮肤部位的痒
        # 不该给皮肤科」，这一条处理「明明是体表皮肤的痒/红/疹，却被判给了五官科」。
        # 放在最后，保证它是本条链路的最终结论（实测病灶见 `_skin_site_guard`）。
        return _skin_site_guard(
            result,
            user_text=user_text,
            symptom_text=symptom_text,
            allowed=allowed_keys,
        )

    # ---- 第 12 节 追问分支 ----

    async def ask_followup(
        self,
        *,
        symptom: SymptomProfile | None = None,
        asked_questions: Iterable[str] = (),
        user_text: str = "",
        missing_fields: Iterable[str] = (),
        **metadata: Any,
    ) -> FollowUpDecision:
        """判断信息是否足够，不足则生成追问（第 12、13 节）。

        Args:
            missing_fields: 调用方（`graph/routing.py`）判定为缺失的字段名。
                只进 metadata，**不进 Prompt**——让模型自己看症状块判断该问什么，
                比把「你缺 duration」的结论直接喂给它更能得到贴切的问题。
                传给 provider 是为了让离线 mock 能给出确定性的、与状态一致的回答
                （见 `models/providers.py::_mock_followup`）。
        """
        result: FollowUpDecision = await self._complete(
            FollowUpDecision,
            PROMPT_FOLLOWUP,
            task="followup",
            variables={
                "symptom_block": symptom_block(symptom),
                "asked_questions": asked_questions_block(asked_questions),
                "user_text": user_text or "（本轮用户没有文字描述）",
            },
            metadata={
                "user_text": user_text,
                "missing_fields": list(missing_fields),
                **metadata,
            },
        )
        deduped = _dedupe_questions(result, asked_questions)
        # D-8（2026-10-03）：再挡一次「用户已经给过的信息」。`_dedupe_questions`
        # 只挡「同一句话问过两遍」，挡不住换个说法再要一遍已经抽到的字段
        # （实测 5333：正文已写"16 年四月检查出有腰突"，仍问"持续多久"）。
        return _drop_questions_for_known_fields(deduped, symptom)

    # ---- 第 37、38 节 结果融合 ----

    async def fuse(
        self,
        *,
        user_text: str = "",
        symptom: SymptomProfile | None = None,
        media: Iterable[MediaAsset | Mapping[str, Any]] = (),
        risk: RiskAssessment | None = None,
        specialist_results: Mapping[str, SpecialistResult | Mapping[str, Any]] | None = None,
        **metadata: Any,
    ) -> FusionResult:
        """融合各专科意见（第 37、38 节）。

        第 37 节要求「避免把多个 Agent 的结果简单拼接」，
        所以这里交给模型做冲突检测、去重与排序，而不是代码拼字符串。
        """
        results = dict(specialist_results or {})
        usable_keys, unusable_names = _split_by_usability(results)

        result: FusionResult = await self._complete(
            FusionResult,
            PROMPT_FUSION,
            task="fusion",
            policy=_SYNTHESIS_PROMPTS,
            variables={
                "user_text": user_text or "（本轮用户没有文字描述）",
                "symptom_block": symptom_block(symptom),
                "media_block": media_block(media),
                "risk_block": risk_block(risk),
                "specialist_block": specialist_block(results),
            },
            metadata={
                "user_text": user_text,
                "specialty_keys": usable_keys,
                "specialty_names": [_spec_name(k) for k in usable_keys],
                "risk_level": int(risk.level) if risk else 0,
                **metadata,
            },
        )

        # 不可用专科以**代码层的事实**为准，不信模型转述（第 64 节）：
        # 模型可能「体贴地」漏掉失败信息，让回答看起来更完整。
        # 但也不能无条件并集 —— 那会把模型凭空写的条目也报给用户：
        # 实测模型填过 "(未识别)" 这种占位垃圾，于是同一页上「一边引用五官科结论、
        # 一边写本次未能提供的专科意见：(未识别)」（2026-09-28 真实网页链路）。
        # 规则：① 代码侧名单必定入选（模型漏报也不丢，见 test_graph 全失败用例）；
        #       ② 模型额外报的，只收「确有其名的已知专科」且**本轮没成功返回**的。
        _known_name_to_key = {spec.name: spec.key for spec in SPECIALTIES}
        _usable = set(usable_keys)
        _extra = [
            name
            for name in result.unavailable_specialties
            if name in _known_name_to_key and _known_name_to_key[name] not in _usable
        ]
        _dropped = [n for n in result.unavailable_specialties if n not in _extra]
        if _dropped:
            logger.warning("融合模型报了不可信的不可用专科，已丢弃 | %s", _dropped)
        result.unavailable_specialties = _merge_unique(unusable_names, _extra)
        result.specialty_sections = _only_usable_sections(
            [
                _backfill_specialty_key(section, name_to_key=_known_name_to_key, usable=_usable)
                for section in result.specialty_sections
            ],
            _usable,
        )
        # 建议检查同款安全网：去占位语 + 跨科过滤（第 38 节）。
        # 与 unavailable_specialties / specialty_sections 的过滤是同一套「以代码层
        # 事实为准、不信模型自由发挥」的哲学，只是作用在 exams 这个此前裸透传的字段上。
        result.suggested_exams = _filter_suggested_exams(
            result.suggested_exams, results, usable_keys
        )
        result.risk_level = int(
            RiskLevel.clamp(max(result.risk_level, int(risk.level) if risk else 0))
        )
        return result

    # ---- 第 40 节 风险复核 ----

    async def review_risk(
        self,
        *,
        fused: FusionResult | None = None,
        specialist_results: Mapping[str, SpecialistResult | Mapping[str, Any]] | None = None,
        current: RiskAssessment | None = None,
        user_text: str = "",
        **metadata: Any,
    ) -> RiskAssessment:
        """融合之后再复核一次风险（第 40 节）。

        初筛只看用户主诉，此时专科意见还没产生。专科可能识别出初筛没看到的
        风险信号（例如皮肤科发现「大面积水疱伴发热」），所以复核这一步存在。

        复核**只能维持或提高**等级：调用方拿到结果后会与初筛取最大值（见
        `graph/nodes.py`）。降级必须由人来做，模型不能把已经识别出的急症
        信号撤回——那是「遗漏重要风险提示」（第 41 节明令禁止）。
        """
        base = current or RiskAssessment()
        result: RiskAssessment = await self._complete(
            RiskAssessment,
            PROMPT_RISK_REVIEW,
            task="risk_review",
            policy=_SYNTHESIS_PROMPTS,
            variables={
                "user_text": user_text or "（本轮用户没有文字描述）",
                "specialist_block": specialist_block(specialist_results or {}),
                "fusion_block": _fusion_block(fused),
                "risk_block": risk_block(base),
            },
            metadata={
                "user_text": user_text,
                "risk_level": int(base.level),
                **metadata,
            },
        )
        result.level = int(RiskLevel.clamp(result.level))
        result.source = "merged"
        result.rule_hits = list(dict.fromkeys([*base.rule_hits, *result.rule_hits]))
        result.signals = list(dict.fromkeys([*base.signals, *result.signals]))
        return result

    # ---- 第 39 节 最终回答 ----

    async def finalize(
        self,
        *,
        user_text: str = "",
        symptom: SymptomProfile | None = None,
        fused: FusionResult | None = None,
        risk: RiskAssessment | None = None,
        prior_summary: str = "",
        **metadata: Any,
    ) -> FinalAnswer:
        """生成最终回答的第 一/二/四/五/六/七/八 段（第 39 节）。

        第三段（专科分析）与第九段（免责声明）**不经过模型**：
        前者由 `FusionResult.specialty_sections` 原样搬运，后者由安全层附加。
        见 `graph/nodes.py::finalize`。

        `prior_summary`（上一轮留下的信息）必须传进来：用户常常在后续轮次里
        只补充症状，真正想问的事留在最初那一句，而 `user_text` 只装本轮输入。
        2026-10-01 实测：用户第一轮问「你建议我吃什么药」、第二轮只答了部位与时长，
        最终答复因此完全看不到那句话。见 `memory/conversation.py::summary()`。
        """
        result: FinalAnswer = await self._complete(
            FinalAnswer,
            PROMPT_FINAL_ANSWER,
            task="final_answer",
            policy=_SYNTHESIS_PROMPTS,
            variables={
                "user_text": user_text or "（本轮用户没有文字描述）",
                "symptom_block": symptom_block(symptom),
                "fusion_block": _fusion_block(fused),
                "risk_block": risk_block(risk),
                "prior_summary": prior_summary or "（这是第一轮咨询）",
            },
            metadata={
                "user_text": user_text,
                "risk_level": int(risk.level) if risk else 0,
                **metadata,
            },
        )

        # 第四/五/六节（concerns / missing_info / suggested_exams）是**结构化列表**，
        # 其语义内容融合层 `FusionResult` 已经确定性产出（且 suggested_exams 已过
        # P1-a 的归属校验与跨科过滤）。让 finalize 模型再生成一遍，等于：
        #   ① 同一份事实被 LLM 写了两次（必然引入重复与不一致）；
        #   ② finalize 这条路径**绕过了 P1-a 过滤**（跨科/占位风险原样回来）；
        #   ③ 把「已知事实」交给模型自由发挥，重蹈幻觉。
        # 因此这里用代码层事实覆盖模型结果（第 39 节）：fused 有值 → 用 fused；
        # fused 为空 → 保持为空（不回退模型，空段落由 render_markdown 自动省略）。
        # 一/二/七/八节仍是自由文本，继续由模型生成，不受影响。
        if fused is not None:
            result.concerns = list(fused.concerns)
            result.missing_info = list(fused.missing_info)
            result.suggested_exams = list(fused.suggested_exams)
        return result

    # ---- 能力自描述 ----

    def describe(self) -> dict[str, Any]:
        """能力自描述（第 27、50 节）。

        主 Agent **不注册成 MCP 工具**：第 25 节把 MCP 定位成「专科能力暴露层」，
        主 Agent 是这些能力的调用方，不是被调用方。把它也暴露出去会形成
        「主 Agent 通过 MCP 调自己」的回路。
        """
        info = super().describe()
        info.update(
            {
                "stages": [
                    "input_analysis",
                    "multimodal_analysis",
                    "symptom_extraction",
                    "risk_screening",
                    "routing",
                    "followup",
                    "fusion",
                    "risk_review",
                    "finalize",
                ],
                "specialties": [spec.key for spec in SPECIALTIES],
                "mcp_exposed": False,
            }
        )
        return info


# ---------------------------------------------------------------------------
# 纯函数辅助（无副作用，便于单测）
# ---------------------------------------------------------------------------


def _select_specs(available: Sequence[str] | None):
    """按 key 过滤专科声明；`None` 表示全部。"""
    if available is None:
        return SPECIALTIES
    wanted = set(available)
    return tuple(spec for spec in SPECIALTIES if spec.key in wanted)


def _spec_name(key: str) -> str:
    """专科 key → 中文名，未知时回退为 key。"""
    for spec in SPECIALTIES:
        if spec.key == key:
            return spec.name
    return key


def _align_observations(
    analysis: MultimodalAnalysis, pending: Sequence[Mapping[str, Any]]
) -> MultimodalAnalysis:
    """把模型返回的观察结果对齐到实际上传的文件。

    模型可能漏掉某张图、也可能编出一个不存在的 `file_id`。这里以**清单**为准：
    - 清单里有、模型没提的 → 补一条「未能识别」，而不是让它凭空消失。
      一张被静默忽略的图会让用户以为系统看过了，这是最坏的情况。
    - 模型编出来的 `file_id` → 丢弃。
    """
    by_id = {str(item.get("file_id", "")): item for item in pending}
    aligned = [obs for obs in analysis.observations if obs.file_id in by_id]
    seen = {obs.file_id for obs in aligned}

    for file_id, item in by_id.items():
        if file_id in seen:
            continue
        aligned.append(
            MediaObservation(
                file_id=file_id,
                kind=str(item.get("kind", "image")),
                observation="",
                quality="",
                related_to_symptom=False,
                note="本次未能识别该文件的内容，请以医生面诊为准。",
            )
        )

    analysis.observations = aligned
    return analysis


def _normalize_routing_mapping(
    mapping: Mapping[str, Any], allowed_set: set[str]
) -> dict[str, Any]:
    """归一化路由结果里 dict 的 key（中文/别名 → 英文 key），并过滤目录外值。

    `reasons` / `focus_questions` 的 key 与 `specialties` 一致，模型若输出中文或
    英文别名，这些 dict 的 key 也会跟着漂移。用与 `specialties` 相同的别名表归一，
    保证三者 key 对齐，下游按 key 取理由时不会扑空。多义/无法归一的 key 直接跳过。

    ⚠ **归一后可能撞键**（2026-09-28 五官科合并之后）：模型同时输出「眼科」与
    「耳鼻喉科」时，两者都归一成 `ent_eye`。旧实现是后者覆盖前者，结果是
    「合并后只看得到耳鼻喉的理由、眼科那条理由凭空消失」。因此这里改成**合并**：
    文本用「；」拼接，列表做去重拼接。合并科室恰恰是最可能出现两个来源的情况，
    撞键不是异常路径，而是常态，必须保留两侧信息。
    """
    result: dict[str, Any] = {}
    for raw_key, value in mapping.items():
        keys = normalize_specialty_keys(raw_key)
        if len(keys) != 1:
            continue
        key = keys[0]
        if key not in allowed_set:
            continue
        if key not in result:
            result[key] = value
            continue

        existing = result[key]
        if isinstance(existing, str) and isinstance(value, str):
            result[key] = "；".join(part for part in (existing.strip(), value.strip()) if part)
        elif isinstance(existing, list) and isinstance(value, list):
            merged = list(existing)
            for item in value:
                if item not in merged:
                    merged.append(item)
            result[key] = merged
        # 类型不一致（不该发生）：保留先到的那个，不做破坏性转换
    return result


#: `prompts/main_agent/routing.md` 输出 JSON 里 `unmatched_reason` 的示例值写的是
#: **字段含义说明**（"没有任何专科命中时的说明，否则为空字符串"），不是真实取值。
#: 7B 会把它当内容逐字抄回来（实测 2026-09-30 真实问诊）。与 `_PLACEHOLDER_EXAMS`
#: 属于同一类问题：小模型把填写要求当内容输出。
_PLACEHOLDER_UNMATCHED = frozenset(
    {
        "没有任何专科命中时的说明，否则为空字符串",
        "没有任何专科命中时的说明",
    }
)


def _sanitize_routing(
    decision: RoutingDecision, allowed: Sequence[str]
) -> RoutingDecision:
    """把路由结果收敛到允许的专科集合内，并补齐理由字段。

    这是 grammar 中文枚举之外的**第二重保障**：先用别名表把模型输出的任何写法
    （中文名、英文 key、标准英文 `otolaryngology`、英式拼写、缩写）归一成稳定的
    Agent key，再过滤掉目录之外的值。只有无法归一的（如 `neurology`）才丢弃——
    与旧版「凡是不等于 key 就丢」相比，`otolaryngology` 这类同义输出现在会被
    正确保留，不再造成假空预测。

    ⚠ 归一表在 2026-09-28 起把「眼科」「耳鼻喉科」都指向 `ent_eye`：模型输出的
    两个细粒度科室名会被**收敛到同一个 Agent**（这就是五官科合并），同时原始
    标签里的细粒度信息（eye / ent）被记进 `decision.subtypes` 供统计——合并
    不等于丢信息。
    """
    allowed_set = set(allowed)

    kept: list[str] = []
    normalized: list[str] = []
    dropped: list[str] = []
    raw_labels: list[str] = []
    for raw in decision.specialties:
        keys = normalize_specialty_keys(raw)
        if not keys:
            dropped.append(raw)
            continue
        for key in keys:
            if key not in allowed_set:
                dropped.append(raw)
                continue
            if key not in kept:
                kept.append(key)
            raw_labels.append(str(raw))
            if str(raw) != key:
                normalized.append(f"{raw}->{key}")

    if normalized:
        logger.info("路由专科名已归一化 | %s", normalized)
    if dropped:
        logger.warning("路由返回了无法识别的专科，已丢弃 | %s", dropped)

    decision.specialties = kept
    # 合并科室的细粒度来源（eye / ent）——只统计用，派发不看它
    decision.subtypes = subtypes_for_labels(raw_labels)
    decision.reasons = _normalize_routing_mapping(decision.reasons, allowed_set)
    decision.focus_questions = _normalize_routing_mapping(
        decision.focus_questions, allowed_set
    )

    if decision.unmatched_reason.strip() in _PLACEHOLDER_UNMATCHED:
        logger.warning("路由 unmatched_reason 照抄了提示词示例文字，已清空")
        decision.unmatched_reason = ""

    if not kept and not decision.unmatched_reason:
        decision.unmatched_reason = "本次没有匹配到合适的专科"
    return decision


#: 医疗安全补偿层专用的耳部症状关键词（保守白名单）。
#: 只收录「明确指向耳部」的高精确词，刻意**排除**「眼睛/视力/鼻/咽/喉」等
#: 其他五官词——那些由模型路由正常覆盖，补偿层不做越界补充。
#: 也不收录「头晕/眩晕」这类可能由神经/骨科解释的词，避免误补五官科。
_EAR_SYMPTOM_KEYWORDS: tuple[str, ...] = (
    "耳痛", "耳疼", "耳鸣", "耳朵", "耳内", "耳道", "外耳",
    "中耳", "听力", "耳聋", "耳闷", "耳胀", "耳痒", "耳流脓",
)


def _keyword_fallback(
    decision: RoutingDecision,
    user_text: str,
    symptom_text: str,
    allowed: Sequence[str],
) -> RoutingDecision:
    """医疗安全补偿层：对模型漏选的「明确耳部症状」补选 ent_eye。

    这是方案 A 的实现——**只补不删、不替代模型判断**。触发条件全部满足才补：
    1. `ent_eye` 在本轮允许的专科集合内（否则补了也会被派发层丢，无意义）；
    2. 用户文字或症状文本里命中耳部关键词；
    3. 模型返回结果里**没有** ent_eye（幂等，不重复补）。

    补偿层不产生 subtypes：subtypes 依赖模型的原始中文标签（眼/耳细粒度来源），
    而这里补的是 Agent key，没有可对应的原始标签。subtypes 仅统计用、派发不看，
    缺失不影响一次问诊（见 `agent_config.py::subtypes_for_labels` 说明）。

    保守原则：宁可不补，也不误补。命中词必须是耳部专属词，避免「耳鸣」作为
    病史/比喻出现时误触发（此时往往已无独立诊断价值，补一个五官科反而是噪声）。
    """
    if "ent_eye" not in set(allowed):
        return decision
    if "ent_eye" in decision.specialties:
        return decision
    haystack = f"{user_text or ''}\n{symptom_text or ''}"
    if not any(kw in haystack for kw in _EAR_SYMPTOM_KEYWORDS):
        return decision

    decision.specialties = [*decision.specialties, "ent_eye"]
    logger.info("医疗安全补偿层：命中耳部症状关键词，补选五官科 | 关键词命中")
    return decision


#: 「非皮肤部位的痒」→ 该部位所属的 Agent key（保守白名单）。
#: 只收**黏膜 / 腔体**部位——这些位置出现的「痒」几乎不可能是皮肤科问题。
#: 刻意**不收**膝、腰、背等体表关节部位：那些位置的「痒」恰恰常是皮肤问题。
_ITCH_SITE_TO_AGENT: tuple[tuple[tuple[str, ...], str], ...] = (
    (("咽喉", "嗓子", "喉咙", "喉部", "咽部", "咽"), "ent_eye"),
    (("鼻腔", "鼻子", "鼻"), "ent_eye"),
    (("眼",), "ent_eye"),
    (("耳",), "ent_eye"),
)

#: 命中任一「皮肤部位」词 ⇒ 本次的「痒」可由皮肤科解释，守卫不介入。
#: 判据刻意宽松（多收词只会让守卫**少**介入，不会误删专科）——删除的方向上
#: 宁可漏判，不可错删用户真正需要的专科。
_SKIN_SITE_KEYWORDS: tuple[str, ...] = (
    "皮肤", "皮疹", "红疹", "疹", "疙瘩", "水疱", "脱皮",
    "脸上", "面部", "面颊", "脸颊", "脸", "头皮", "头上",
    "身上", "全身", "躯干", "四肢", "手臂", "手掌", "手心", "手背",
    "手指", "手", "腿", "脚", "足部", "背", "胸", "腹", "臀", "腋",
    "腹股沟", "外阴", "肛周", "私处", "伤口", "瘢痕",
)

#: Mock / 离线联调输出的标记（`providers._MOCK_TAG` 的同款两种写法）。
#: 用它区分「真实模型判断」与「占位输出」——见 `_itch_site_guard` 的跳过分支。
_MOCK_MARKERS: tuple[str, ...] = ("（Mock）", "(Mock)")


def _itch_site_guard(
    decision: RoutingDecision,
    user_text: str,
    symptom_text: str,
    allowed: Sequence[str],
) -> RoutingDecision:
    """部位优先于字面词：非皮肤部位的「痒」不构成皮肤科依据。

    背景（2026-09-30 真实问诊 + 离线复现）：用户主诉「嗓子干痒」「鼻子有点堵，
    嗓子疼并且还觉得干涩」，7B 因「痒」字把主诉派给皮肤科，**连续 15/15 稳定
    复现**；两轮针对性提示词改写均未修正（变体 A 还导致 D2 用例退化）。结果是
    皮肤科返回「请拍摄清晰的局部照片以便我们更准确地判断」这类与主诉无关的建议，
    属用户可见的错误输出。

    与 `_keyword_fallback` 同一设计取向：**代码只管模型判断不了的事**。
    不同之处在于本条要**删**掉一个模型选出的专科，所以触发条件更窄，五条全中才动：

    0. 这条选择不是 Mock / 离线联调的占位输出（占位输出无判断可纠正，见下）；
    1. 皮肤科在模型的选择里；
    2. 文本里出现「痒」字；
    3. 全文**没有任何皮肤部位词**（有的话这次「痒」就可以由皮肤科解释 ⇒ 不介入）；
    4. 「痒」所属部位命中白名单（黏膜/腔体部位）且有对应 Agent。

    删除后，若该部位对应的 Agent 可用且未入选则补上——让「嗓子干痒」落到五官科，
    而不是变成空路由。
    """
    if "dermatology" not in decision.specialties:
        return decision

    # Mock / 离线联调路径不介入：`_mock_routing` **有意**返回全部专科，用来验证
    # 「多专科并行 → 汇聚 → 融合」这条链路，那里没有真实的模型判断可供纠正；
    # 删掉一个专科只会让离线验收检查不到完整路径（与 `_filter_suggested_exams`
    # 特意保留 `（Mock）` 前缀条目同一取向）。判据取 reasons：mock 会给每个入选
    # 专科都写上带标记的理由。
    if any(
        marker in str(value)
        for value in (decision.reasons or {}).values()
        for marker in _MOCK_MARKERS
    ):
        return decision

    haystack = f"{user_text or ''}\n{symptom_text or ''}"
    if "痒" not in haystack:
        return decision
    if any(kw in haystack for kw in _SKIN_SITE_KEYWORDS):
        return decision

    target = ""
    hit_word = ""
    for keywords, agent_key in _ITCH_SITE_TO_AGENT:
        for kw in keywords:
            if kw in haystack:
                target, hit_word = agent_key, kw
                break
        if target:
            break
    if not target:
        return decision

    decision.specialties = [
        key for key in decision.specialties if key != "dermatology"
    ]
    # 理由与关注问题同步摘掉，避免 Trace 里留下「选了皮肤科」的残影。
    decision.reasons = {
        key: value
        for key, value in (decision.reasons or {}).items()
        if key != "dermatology"
    }
    decision.focus_questions = {
        key: value
        for key, value in (decision.focus_questions or {}).items()
        if key != "dermatology"
    }

    added = False
    if target in set(allowed) and target not in decision.specialties:
        decision.specialties = [*decision.specialties, target]
        added = True
    if not decision.specialties and not decision.unmatched_reason:
        decision.unmatched_reason = "本次没有匹配到合适的专科"

    logger.warning(
        "部位-字面词守卫：非皮肤部位的「痒」不构成皮肤科依据，已移除皮肤科 | "
        "命中部位词=%s | 补选=%s | 最终=%s",
        hit_word,
        target if added else "(未补)",
        decision.specialties,
    )
    return decision


#: 「体表皮肤部位」词（**收窄**版）。
#: ⚠ 与 `_SKIN_SITE_KEYWORDS` 的区别：那个是**宽**表，用于「让守卫少介入」；
#: 这个是**窄**表，用于「确证这是体表皮肤问题」，所以**刻意不收**「胸 / 腹 / 背 /
#: 手 / 脚 / 全身」这类可能指内脏或过于宽泛的词。
_SKIN_SITE_STRICT: tuple[str, ...] = (
    "皮肤", "皮疹", "红疹", "疹子", "疙瘩", "水疱", "脱皮", "脱屑", "皮下",
    "脸上", "面部", "面颊", "脸颊", "头皮", "额头", "脖子", "颈部",
    "手臂", "手掌", "手心", "手背", "手指", "小腿", "大腿", "脚", "足部",
    "腹股沟", "外阴", "肛周", "私处", "腋", "臀",
)

#: 「体表皮肤表现」词 —— 必须是**皮肤表现**，不是任意不适。
#: 与 `_SKIN_SITE_STRICT` 取**同时命中**才算数，避免「胸前区疼痛」被误补皮肤科。
_SKIN_SYMPTOM_HINTS: tuple[str, ...] = (
    "痒", "皮疹", "红疹", "疹子", "红斑", "发红", "红肿", "脱皮", "脱屑",
    "水疱", "疙瘩", "起泡", "破溃", "渗出", "斑块", "风团", "色素",
)

#: 「五官科证据」词 —— 只要命中任意一个，就不认为 `ent_eye` 的入选没有依据。
#: 刻意收得**宽**（含「咳」「声音嘶哑」等呼吸/喉部词）：多收只会让守卫**少**介入，
#: 而删除的方向上宁可漏判，不可错删用户真正需要的专科（与 `_itch_site_guard` 同取向）。
_ENT_EYE_EVIDENCE: tuple[str, ...] = (
    "眼", "视力", "视物", "结膜", "角膜", "瞳孔", "流泪", "眼屎",
    "耳", "听力", "耳鸣", "耳痛",
    "鼻", "鼻塞", "鼻涕", "嗅觉", "鼻出血",
    "咽", "喉", "嗓子", "扁桃体", "声嘶", "声音嘶哑", "咳",
)


def _skin_site_guard(
    decision: RoutingDecision,
    user_text: str,
    symptom_text: str,
    allowed: Sequence[str],
) -> RoutingDecision:
    """「体表皮肤部位 + 皮肤症状」⇒ 皮肤科必须有依据（D-1，2026-10-03）。

    与 `_itch_site_guard` **方向相反、互为补集**：那条处理「非皮肤部位的痒，
    不该给皮肤科」；这条处理「明明是体表皮肤的痒/红/疹，却被判给了五官科」。

    实测病灶（逐阶段探针 `_probe_d1_routing.out.txt`，2026-10-03）：

        输入 `大腿内侧很痒，然后肤色也有点发红，除此之外身体没有什么其他的
        不适，出现这个症状大概有一两个月了`
        模型**原始输出** = `['耳鼻喉科', '眼科']` —— 而 `reasons` 的键写成了
        `{'骨科': '', '皮肤科 ': ''}`，**键与选中的专科完全对不上**（皮肤科还带
        一个尾空格）。同一族输入的短句版 `大腿内侧皮肤发红瘙痒持续一两个月了`
        则正确判给皮肤科。
        ⇒ **纯模型层不稳定**：三个后处理层（`_sanitize_routing` /
          `_keyword_fallback` / `_itch_site_guard`）**一层都没动它**。

    这是**医疗安全补偿层**，沿用 `_keyword_fallback` 的取向（只补有依据的、
    只删无依据的，不替代模型的有效判断）。两条动作，各自独立生效：

    1. **删无依据的**：文本里**完全没有**任何五官科证据词
       （`_ENT_EYE_EVIDENCE`），却出现了「体表部位 + 皮肤表现」，而 `ent_eye`
       被选中 ⇒ 这个入选没有任何字面依据 ⇒ 移除它。
       （有任意一个五官证据词就保留，例如「眼睛四周红痒」。）
    2. **补有依据的**：同一前提下 `dermatology` 不在选择里且在本轮允许范围内
       ⇒ 补上。

    ⚠ 「体检出腰突，大腿内侧发痒」这类**病史词**不会触发补选（"腰突"既不在
      体表部位窄表、也不在皮肤表现表）；「胸前区疼痛」只有部位宽词、没有皮肤
      表现 ⇒ 不触发。误补的代价（多一次专科分析）小于漏判的代价（整份报告
      全错），但仍按"两条同时命中"从严。

    Mock / 离线联调路径不介入（与 `_itch_site_guard` 同一判据，见那里的说明）。
    """
    if "dermatology" not in set(allowed):
        return decision
    if any(
        marker in str(value)
        for value in (decision.reasons or {}).values()
        for marker in _MOCK_MARKERS
    ):
        return decision

    haystack = f"{user_text or ''}\n{symptom_text or ''}"
    if not any(kw in haystack for kw in _SKIN_SITE_STRICT):
        return decision
    if not any(kw in haystack for kw in _SKIN_SYMPTOM_HINTS):
        return decision

    changed: list[str] = []
    if "ent_eye" in decision.specialties and not any(
        kw in haystack for kw in _ENT_EYE_EVIDENCE
    ):
        decision.specialties = [k for k in decision.specialties if k != "ent_eye"]
        decision.reasons = {
            k: v for k, v in (decision.reasons or {}).items() if k != "ent_eye"
        }
        decision.focus_questions = {
            k: v
            for k, v in (decision.focus_questions or {}).items()
            if k != "ent_eye"
        }
        changed.append("移除无依据的 ent_eye")

    if "dermatology" not in decision.specialties:
        decision.specialties = [*decision.specialties, "dermatology"]
        changed.append("补选 dermatology")

    if not decision.specialties and not decision.unmatched_reason:
        decision.unmatched_reason = "本次没有匹配到合适的专科"

    if changed:
        logger.warning(
            "体表皮肤证据守卫：命中「体表部位 + 皮肤表现」且无任何五官证据 | "
            "%s | 最终=%s",
            "；".join(changed),
            decision.specialties,
        )
    return decision


#: 追问问题 → 它想补的核心字段（保守：只收**明确**指向该字段的问法）。
#: 用于 D-8：「用户已经给过的信息，不要再问一遍」。
#:
#: ⚠ 刻意**不收**裸「多久」：`多久洗一次澡？` 这类问题里「多久」不是问病程，
#:   收进来会误删一个用户还没答的问题 —— 而误删的代价大于多问一遍
#:   （与 `_dedupe_questions` 用完全相等判断同一取向）。故只收带语境的问法。
_QUESTION_FIELD_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "duration",
        ("多久了", "持续多久", "持续多长", "多长时间", "有多久", "多久才",
         "发生多久", "出现多久"),
    ),
    ("body_part", ("哪个部位", "什么部位", "哪个位置", "什么位置", "具体部位")),
    ("symptoms", ("什么症状", "有哪些症状", "有哪些不适", "怎样的不适", "具体症状")),
)


def _drop_questions_for_known_fields(
    decision: FollowUpDecision, symptom: SymptomProfile | None
) -> FollowUpDecision:
    """去掉「用户已经提供过」的信息对应的追问（D-8，2026-10-03）。

    实测（5333）：用户正文里已经写了「16 年四月检查出有腰突」，追问仍然问
    「持续多久」。`_dedupe_questions` 只能挡「同一句话问过两遍」，挡不住这种
    **换一个字段再问一遍**——用户在追问线上的流失是陡峭的，重复索要已给的
    信息会让他觉得系统没在听。

    做法：只对三个核心字段（`duration` / `body_part` / `symptoms`）做判定 ——
    这三条正是 `routing.CORE_FIELDS`，也是"要不要追问"的代码层门槛。
    某字段已有值时，命中该字段**明确问法**的问题被删掉（删到一条不剩时
    `needs_followup` 直接置 False，与 `_dedupe_questions` 的收尾一致）。

    安全边界：问法关键词取得很窄（`什么部位` 而不是 `部位`），因为误删一个
    用户还没答的问题，代价大于多问一遍。
    """
    if symptom is None:
        return decision
    known = {
        field
        for field, _ in _QUESTION_FIELD_HINTS
        if str(getattr(symptom, field, "") or "").strip()
    }
    if not known:
        return decision

    kept: list[str] = []
    dropped = 0
    for question in decision.questions:
        text = str(question)
        asked_field = next(
            (
                field
                for field, hints in _QUESTION_FIELD_HINTS
                if field in known and any(hint in text for hint in hints)
            ),
            "",
        )
        if asked_field:
            dropped += 1
            logger.info(
                "追问去重：%s 已有值，去掉重复索要的问题 | %s", asked_field, text[:40]
            )
            continue
        kept.append(question)

    if dropped:
        decision.questions = kept
    if not decision.questions:
        decision.needs_followup = False
    return decision


def _dedupe_questions(
    decision: FollowUpDecision, asked: Iterable[str]
) -> FollowUpDecision:
    """去掉已经问过的问题（第 13 节「已询问信息」）。

    模型不一定老实遵守 Prompt 里的「不要重复」，所以这里再过滤一次。
    用完全相等判断而不是相似度：问法的细微差别（「多久了」vs「持续多长时间」）
    在用户看来就是两个不同的问题，误删一个用户还没答的问题代价更大。
    """
    history = {q.strip() for q in asked if q and q.strip()}
    if not history:
        return decision

    kept = [q for q in decision.questions if q.strip() not in history]
    dropped = len(decision.questions) - len(kept)
    if dropped:
        logger.info("追问去重：过滤掉 %d 个已经问过的问题", dropped)

    decision.questions = kept
    if not kept:
        # 想问的都问过了，再问一轮也得不到新信息 —— 直接放行去专科分析
        decision.needs_followup = False
    return decision


def _split_by_usability(
    results: Mapping[str, SpecialistResult | Mapping[str, Any]]
) -> tuple[list[str], list[str]]:
    """把专科结果分成「可用」与「不可用」，返回 (可用 key, 不可用中文名)。"""
    usable: list[str] = []
    unusable: list[str] = []
    for key, raw in results.items():
        get = raw.get if isinstance(raw, Mapping) else lambda n, d="": getattr(raw, n, d)
        name = get("specialty_name") or _spec_name(key)
        if get("status", "ok") == "ok":
            usable.append(key)
        else:
            unusable.append(name)
    return usable, unusable


def _backfill_specialty_key(
    section: Mapping[str, Any],
    *,
    name_to_key: Mapping[str, str],
    usable: set[str],
) -> dict[str, Any]:
    """把模型写歪的 `specialty` 字段按**代码侧事实**纠正回英文 key。

    背景（2026-10-01 实测）：`fusion.md` 要求 `specialty` 照抄上游列出的英文 key，
    但 7B 经常写不对——同一入参三次分别给出 `""`、`"_ent_eye"`（多一个下划线）、
    干脆不产出。`_only_usable_sections()` 只认精确相等的 key（那是第 64 节
    防编造的**正确**行为），于是**一条合规的专科意见因为一个字段格式错就整段丢失**，
    用户看到的是九段式里第三节凭空消失。

    所以这里做一次「能确定归属就补全」的纠正，只在**能证明**它属于本轮某个可用专科时
    才改写：按中文名映射，或在字符串里能唯一定位到某个可用 key。
    纠正不了的原样返回，交给 `_only_usable_sections()` 丢弃——
    **绝不因为要「补全」而把模型编造的专科放行**。
    """
    raw_key = str(section.get("specialty") or "").strip()
    raw_name = str(section.get("specialty_name") or "").strip()

    def _fix(key: str) -> dict[str, Any]:
        fixed = dict(section)
        fixed["specialty"] = key
        if not fixed.get("specialty_name"):
            fixed["specialty_name"] = _spec_name(key)
        return fixed

    if raw_key in usable:
        return dict(section)

    # ① 中文字段名能唯一映射到某个可用 key
    mapped = name_to_key.get(raw_name)
    if mapped in usable:
        return _fix(mapped)

    # ② 字符串里能唯一定位到某个可用 key（覆盖 "_ent_eye"、"五官科（ent_eye）" 这类）
    lowered = raw_key.lower()
    hits = [key for key in usable if key.lower() and key.lower() in lowered]
    if len(hits) == 1:
        return _fix(hits[0])

    # ③ 中文名写在 specialty 字段里（模型把两个字段填反）
    mapped = name_to_key.get(raw_key)
    if mapped in usable:
        return _fix(mapped)

    return dict(section)


def _only_usable_sections(sections: list[dict[str, Any]], usable: set[str]) -> list[dict[str, Any]]:
    """丢掉模型给不可用专科编造的段落（第 64 节）。

    提示词里已经写明「不要为不可用的专科写 `specialty_sections`」，
    但提示词是**请求**，不是保证。这里做代码层的强制过滤。
    """
    kept: list[dict[str, Any]] = []
    for section in sections:
        key = str(section.get("specialty", ""))
        if key in usable:
            kept.append(section)
        else:
            logger.warning("融合结果里出现了不可用专科的段落，已丢弃 | %s", key)
    return kept


def _merge_unique(left: Iterable[str], right: Iterable[str]) -> list[str]:
    """合并两组字符串并去重，保持左侧顺序。"""
    return list(dict.fromkeys([*left, *right]))


#: 融合提示词模板里可能被 7B 当内容照抄的占位/模板文字（第 38 节）。
#: 与 `unavailable_specialties` 的「(未识别)」是同一类问题：小模型把填写要求当内容输出。
_PLACEHOLDER_EXAMS = (
    "六、建议检查方向",
    "六、建议检查",
    "各专科去重后的合集",
    "建议检查方向",
    "建议检查",
    "（未识别）",
    "(未识别)",
    "占位",
    "待补充",
)


def _normalize_exam(value: str) -> str:
    """归一化检查项，仅用于**比较归属**，不改写展示值。

    去掉首尾空白与全半角括号/冒号/逗号等标点后缀，让「裂隙灯检查」与
    「裂隙灯检查：」能匹配上。不做词干化——过度归一化会误删合法项。
    """
    return value.strip().strip(" \t\r\n：:，,。；;（）()[]【】")


def _filter_suggested_exams(
    exams: Iterable[str],
    specialist_results: Mapping[str, Any],
    usable_keys: Iterable[str],
) -> list[str]:
    """过滤融合模型的 `suggested_exams`：去占位语 + 跨科过滤（第 38 节）。

    融合层 exams 是**模型第二次生成**的自由文本，没有任何专科标签。而事实真相
    就躺在 `specialist_results` 里——每个 status=ok 的专科自己已经给出了建议检查。
    因此「合法的融合 exams」理应是这些专科检查的并集；模型额外塞进来的、匹配不到
    任何可用专科检查的条目，就是跨科扩张或幻觉，这里按代码层事实剔除。

    三条硬规则（保守，宁可少删不误删）：
      ① 占位语一律删（见 `_PLACEHOLDER_EXAMS`），但**保留 `（Mock）` 前缀**——
         mock 模式下整条链路都是占位，删了会破坏离线验收路径。
      ② 跨科过滤**只在合法集合非空时生效**：可用专科都没给检查时，不做归属
         过滤（避免误删模型基于主诉合理补充的检查）。
      ③ 归一化匹配**失败即保留**（而不是失败即删）——只有能确证不属于任何
         可用专科的条目才删。
    """
    usable = set(usable_keys)

    # 合法检查集合 = 各 status=ok 专科的 suggested_exams 归一化并集
    legit: set[str] = set()
    for key, raw in specialist_results.items():
        if key not in usable:
            continue
        get = raw.get if isinstance(raw, Mapping) else lambda n, d=None: getattr(raw, n, None)
        if get("status", "ok") != "ok":
            continue
        for exam in get("suggested_exams") or []:
            if isinstance(exam, str) and exam.strip():
                legit.add(_normalize_exam(exam))

    kept: list[str] = []
    for exam in exams:
        if not isinstance(exam, str):
            continue
        text = exam.strip()
        if not text:
            continue
        # ① 占位语清洗（Mock 标记保留）
        if text.startswith("（Mock）") or text.startswith("(Mock)"):
            kept.append(text)
            continue
        if text in _PLACEHOLDER_EXAMS or _normalize_exam(text) in {
            _normalize_exam(p) for p in _PLACEHOLDER_EXAMS
        }:
            logger.warning("融合模型的建议检查含占位语，已丢弃 | %r", text)
            continue
        # ② 跨科过滤（仅当合法集合非空）
        if legit and _normalize_exam(text) not in legit:
            logger.warning("融合模型的建议检查不属于任何可用专科，已按跨科丢弃 | %r", text)
            continue
        kept.append(text)

    # 去重（保持顺序），但不要去掉模型有意的重复语义项之外的东西
    return list(dict.fromkeys(kept))


def _fusion_block(fused: FusionResult | None) -> str:
    """把融合结果渲染成文本块，供风险复核与最终回答节点使用。

    **包含第三节专科分析**：最终回答要衔接专科意见，看不到就会写出与专科
    结论脱节的话。这也正是第三节不需要模型重写的原因——它已经在这里被读到了。
    """
    if fused is None:
        return "（尚未进行结果融合）"

    lines: list[str] = []
    if fused.symptom_summary:
        lines.append(f"症状总结：{fused.symptom_summary}")
    if fused.analysis_direction:
        lines.append(f"初步分析方向：{fused.analysis_direction}")

    for section in fused.specialty_sections:
        name = section.get("specialty_name") or section.get("specialty") or "专科"
        lines.append(f"\n【{name}】")
        if section.get("summary"):
            lines.append(str(section["summary"]))
        for direction in section.get("directions") or []:
            lines.append(f"  - 可能方向：{direction}")
        for exam in section.get("exams") or []:
            lines.append(f"  - 建议检查：{exam}")

    if fused.conflicts:
        lines.append("\n【专科之间的分歧】")
        lines.extend(f"- {item}" for item in fused.conflicts)
    if fused.unavailable_specialties:
        # ⚠ 这里**只放数据**，不要再拼任何要求句。
        # 历史写法是「【未能完成的专科】眼科（必须在回答中如实说明，不要编造它们的结论）」，
        # 结果 7B 把那句要求当内容抄进了给用户的正文（实测 2026-09-28 真实网页链路）。
        # 「未能提供」那一段本来就由 app/graph/answer.py 确定性生成，模型不需要被提醒。
        lines.append(f"\n【未能完成的专科】{'、'.join(fused.unavailable_specialties)}")
    return "\n".join(lines)


def build_main_agent(**kwargs: Any) -> MainAgent:
    """构造主 Agent（第 50 节 Agent Registry）。"""
    return MainAgent(**kwargs)


__all__ = [
    "MainAgent",
    "build_main_agent",
]
