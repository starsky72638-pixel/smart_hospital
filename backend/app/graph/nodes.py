"""主图节点（对应完善程序文档第 12、14、15、41、46、47、64 节）。

职责边界：**状态 ↔ 领域对象 的适配层**，加上三件横切的事——
推送前端状态、记录 Trace、以及每个节点的失败降级策略。

本模块是「谁调谁」的唯一真相：

    graph/nodes.py  →  agents/（MainAgent、adapter）  →  MCP  →  专科 Agent

它自己不写提示词（在 `prompts/`）、不拼模型请求（在 `models/`）、
不做医学判断（在 `agents/`）。

失败降级的统一原则（第 64 节）
------------------------------
**降级可以，编造不行。** 每个节点都有明确的降级路径，但降级产物必须是
「如实说明这里没拿到结果」，而不是一个看起来正常的默认值。
唯一不允许降级的是 `risk_screening` 的**安全性方向**：模型失败时绝不能
默认成「风险等级 0」，而是退回规则层的独立结论。

关于图片字节
------------
`state["media_files"]` 里放的是**文件路径**，不是字节、更不是 data URL。
data URL 动辄几百 KB，进了 State 就会被 checkpointer 每个超步序列化一遍。
真正的读盘与编码在 `multimodal_analysis` 节点内部完成，用完即弃。

关于 SSE（第 46、47 节）
------------------------
每个节点进入/退出时推一条**阶段状态**（`StageEvent`），前端据此展示
「正在分析图片」「正在进行眼科分析」。推送的只有阶段名与中文文案，
**不含任何模型推理内容**——第 46 节明确要求不要把 Chain of Thought
暴露给用户。
"""

from __future__ import annotations

import pathlib
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Iterable, Mapping, Sequence

from app.agents.main_agent import MainAgent, build_main_agent
from app.config.agent_config import SPECIALTIES, get_specialty
from app.graph.answer import render_markdown, render_sections, risk_advice, risk_badge
from app.graph.stage_digest import (
    dispatch_digest,
    emergency_digest,
    followup_digest,
    fusion_digest,
    media_digest,
    risk_digest,
    specialty_digest,
    symptom_digest,
)
from app.graph.media_hallucination_guard import (
    dedup_direction_fields,
    mark_cross_specialty,
    scrub_final_text_fields,
    scrub_followup_questions,
    scrub_specialist_result,
)
from app.graph.routing import (
    MAX_FOLLOWUP_ROUND,
    MAX_SPECIALISTS_PER_ROUND,
    missing_core_fields,
)
from app.graph.state import (
    MedicalState,
    as_medical_context,
    as_symptom,
)
from app.logging_config import get_logger
from app.mcp import SpecialistAgentAdapter, get_adapter
from app.models import ModelError
from app.multimodal import apply_observations, prepare_media
from app.observability.trace import current_trace
from app.prompts import (
    PROMPT_FINAL_ANSWER,
    PROMPT_FOLLOWUP,
    PROMPT_FUSION,
    PROMPT_INPUT_ANALYSIS,
    PROMPT_MULTIMODAL_ANALYSIS,
    PROMPT_RISK_ANALYSIS,
    PROMPT_RISK_REVIEW,
    PROMPT_ROUTING,
    PROMPT_SYMPTOM_EXTRACTION,
)
from app.safety import InputScreening, RuleHit, emergency_response_text, sanitize_output, screen_input
from app.schemas.agent_io import (
    FinalAnswer,
    FollowUpDecision,
    FusionResult,
    RiskAssessment,
    RoutingDecision,
    SpecialistRequest,
)
from app.schemas.common import IntentType, NodeStage, RiskLevel, stage_label
from app.schemas.result import StageEvent
from app.schemas.symptom import MediaAsset, SymptomProfile

logger = get_logger(__name__)

# 追问轮数上限与单轮专科数上限定义在 `graph/routing.py`（分叉发生的地方），
# 这里重新导出，保持 `from app.graph.nodes import MAX_FOLLOWUP_ROUND`
# 这类用法不必关心它们住哪。


# ---------------------------------------------------------------------------
# Agent 单例
# ---------------------------------------------------------------------------

_agent: MainAgent | None = None
_adapter: SpecialistAgentAdapter | None = None


def get_main_agent() -> MainAgent:
    """主 Agent 进程内单例。

    不在模块顶部直接构造：那会让 import `graph.nodes` 就触发
    `PromptManager` 与 `ModelGateway` 的初始化，测试里想注入假的
    Gateway 就没机会了。
    """
    global _agent
    if _agent is None:
        _agent = build_main_agent()
    return _agent


def get_specialist_adapter() -> SpecialistAgentAdapter:
    """专科适配器单例（第 29 节：业务层调用专科能力的唯一入口）。"""
    global _adapter
    if _adapter is None:
        _adapter = get_adapter()
    return _adapter


def reset_nodes() -> None:
    """清空单例，供测试与配置热更新使用。"""
    global _agent, _adapter
    _agent = None
    _adapter = None


# ---------------------------------------------------------------------------
# 横切：阶段推送 + Trace
# ---------------------------------------------------------------------------


def _emit(
    stage: NodeStage, status: str, detail: str = "", digest: str = ""
) -> None:
    """向前端推一条阶段事件（第 46、47 节）。

    在非流式调用（普通 `ainvoke`）下 `get_stream_writer()` 会抛
    `RuntimeError`，所以这里吞掉——**非流式不是错误**，只是没有人在听。
    让推送失败中断问诊才是错误。

    `digest` 是节点跑完后才有的结构化产出摘要（见 `graph/stage_digest.py`），
    所以只有 `done` 会带值；`running` 时传空串，前端不渲染展开区。
    """
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
    except Exception:  # noqa: BLE001 - 非流式上下文，没有订阅者
        return

    try:
        writer(
            StageEvent(
                stage=stage.value,
                label=stage_label(stage.value),
                status=status,
                detail=detail,
                digest=digest,
            ).model_dump()
        )
    except Exception:  # noqa: BLE001 - 前端断连等；不影响图继续跑完
        logger.debug("阶段事件推送失败 | %s | %s", stage.value, status)


@asynccontextmanager
async def node_span(
    stage: NodeStage,
    *,
    detail: str = "",
    payload_in: Mapping[str, Any] | None = None,
) -> AsyncIterator[Any]:
    """包住一个节点的全部横切动作：推送 + Trace + 异常记录。

    用法::

        async with node_span(NodeStage.MULTIMODAL_ANALYSIS, payload_in={...}) as span:
            result = await agent.analyze_media(...)
            span.set_output(result.model_dump())

    异常会被记进 Trace 后**原样抛出**，由节点自己决定降级还是中断
    （本模块各节点都选择降级）。

    节点想让前端思考链展开区显示内容时，在块内调 `span.set_digest(text)`
    （内容口径见 `graph/stage_digest.py`）。摘要在 `done` 时随事件一起推走；
    `error` 不带摘要——那一步没产出可展示的东西，硬塞一段反而是假的。
    """
    trace = current_trace()
    _emit(stage, "running", detail)
    try:
        with trace.stage(stage.value, node=stage.value, payload_in=payload_in) as span:
            yield span
    except Exception:
        _emit(stage, "error", detail)
        raise
    _emit(stage, "done", detail, digest=span.digest)


def _note_model(span: Any, agent: MainAgent, prompt_id: str = "") -> None:
    """把本节点实际用到的 Prompt 版本与模型名写进 Trace（第 55 节）。

    两个都是「尽力而为」：拿不到就留空。它们只影响 Trace 的可读性，
    不该让一次问诊失败。
    """
    if prompt_id:
        span.set_prompt(prompt_id, agent.prompt_versions.get(prompt_id, ""))
    try:
        span.set_model(agent.gateway.provider(agent.model_role).model_name)
    except Exception:  # noqa: BLE001 - 仅用于展示
        pass


def _rule_screen(state: MedicalState, extra_text: str = "") -> InputScreening:
    """跑一次规则安检。

    `extra_text` 用于把图片/报告的解析文本一并纳入扫描——报告上写着
    「急性」同样是需要立刻看到的信号，不能只看用户自己打的字。
    """
    return screen_input(
        state.get("user_text") or "",
        extra_text=extra_text,
        age_group=state.get("age_group") or "",
    )


def _unmatched_emergency_signals(signals: Sequence[str]) -> bool:
    """模型自称的危险信号是否**一条都匹配不到已知危险类别**（第 41 节独立性校验）。

    为什么需要它（2026-10-01 P0-B2 实测）：8170（慢性夜间右侧腰肾区痛）模型给出
    4 级「紧急风险」，而规则层 `rule_level=0`；并且该结论在
    「提示词 1.0.0 / 1.1.0 × JSON 字段序 A / B」**四种组合下全部为 4**
    ⇒ 提示词层与 schema 顺序层都不是它的解，属模型对该输入的稳定判断偏差。

    ⚠ 本函数**不改变判级**。第 41 节要求「模型层与规则层两路独立判断」，
    强行按规则层降级等于改写失败语义（会造成漏诊侧风险）。这里只回答一个
    可审计的问题：模型说是紧急，它自己给出的 `signals` 能不能对上系统已知的
    任一危险类别？对不上就打 `needs_review`，把这一类结论变成**可观测、可统计、
    可人工复核**，而不是静默地按 4 级短路掉全部专科分析。

    实现上直接复用规则层（`risk_rules.json` 的 13 条规则），不另建关键词表——
    否则「已知危险类别」就有了第二处定义，迟早与规则层漂移。

    边界（刻意如此）：只要命中**任一等级**的规则就算被印证，不要求必须命中 4 级规则。
    宁可少报待复核，也不要让这里变成第二个判级器。
    """
    text = " ".join(item for item in signals if item).strip()
    if not text:
        return True
    return not screen_input("", extra_text=text).hits


# ---------------------------------------------------------------------------
# 1. 输入安检（第 41 节，独立安全层）
# ---------------------------------------------------------------------------

async def input_guardrail(state: MedicalState) -> dict[str, Any]:
    """规则层输入安检，**不调用模型**。

    这一步的存在意义就是「不依赖 LLM」（第 41 节）：即使模型服务全挂，
    胸痛的用户依然会在下一步被短路到紧急就医提示。

    此处只看用户文字。图片与报告的文字要等 `multimodal_analysis` 解析完
    才存在，那部分由 `risk_screening` 再扫一次（见该节点）。
    """
    async with node_span(
        NodeStage.INPUT_GUARDRAIL,
        payload_in={"text_len": len(state.get("user_text") or "")},
    ) as span:
        screening = _rule_screen(state)
        span.set_output(
            {
                "level": int(screening.level),
                "hits": screening.hit_ids,
                "signals": screening.signals,
            }
        )

    return {
        "rule_risk_level": int(screening.level),
        "emergency_signals": screening.hit_ids,
        "rule_signals": screening.signals,
        "current_stage": NodeStage.INPUT_GUARDRAIL.value,
    }


# ---------------------------------------------------------------------------
# 2. 意图识别（第 14.1 节）
# ---------------------------------------------------------------------------


def infer_intent(state: MedicalState) -> str:
    """按**确定性规则**推导本轮用户意图（第 14.1 节）。

    为什么不再调模型（P1-A1，2026-10-02 实测）：

    本节点的产物只有 `intent` 一个字段，而它**全仓只写不读**——
    主图不按意图分叉（所有症状描述走同一条分析链），Service 层不组装它，
    前端不展示它，`/api/chat` 响应里没有它。与此同时它的单价和
    `symptom_extraction` 一样贵：同一段用户输入要**再喂一次 7B**。

    20 例真实链路实测：`task=input_analysis` 共 17 次调用、合计 118.3s，
    占整条链路 740.7s 的 **16.0%**（均值 6.96s/例）。删掉的是一次
    「输入相同、输出无人消费」的模型调用。

    ⚠ 与文档原方案（A1 的「保留占位节点直接透传」）的差异：那种做法会让
    `intent` 变成**空串**。空串不是「未知」，是「没算」——将来只要有任何
    一处开始读它，读到的就是假值，且不会报错。这里改为由**已存在的状态
    事实**确定性推导，语义与模型给出的一致，且零成本、零随机性。

    Args:
        state: 当前图状态。只读 `media_files` / `symptom` / `round_index`。

    Returns:
        `IntentType` 的字符串值。
    """
    files = state.get("media_files") or []
    kinds = {str(item.get("kind") or "") for item in files}
    if "report" in kinds:
        return IntentType.UPLOAD_REPORT.value
    if "image" in kinds:
        return IntentType.UPLOAD_IMAGE.value
    # 已知症状 + 非首轮 ⇒ 用户在补充信息（时长/诱因/变化等）
    if as_symptom(state).model_dump(exclude_defaults=True) and int(state.get("round_index") or 1) > 1:
        return IntentType.SUPPLEMENT_SYMPTOM.value
    return IntentType.DESCRIBE_SYMPTOM.value


async def input_analysis(state: MedicalState) -> dict[str, Any]:
    """识别用户意图（第 14.1 节）—— **纯代码节点，不调用模型**（P1-A1）。

    本节点保留在图里，是为了：① 保留 `input_analysis` 这个阶段事件与
    Trace span（前端「正在理解您的问题」文案不变、DB 的 `traces` 表里
    仍有一行 `stage=input_analysis`）；② 保留 `intent` 字段的赋值位置。

    ⚠ **本函数体内不得出现任何 `await agent.…` 调用**。这是 A1 的
    性能收益来源，也是"会不会悄悄退回去"的唯一防线——单测
    `test_input_analysis_makes_no_model_call` 会把它钉死。
    """
    async with node_span(
        NodeStage.INPUT_ANALYSIS,
        payload_in={"text_len": len(state.get("user_text") or "")},
    ) as span:
        intent = infer_intent(state)
        span.set_output({"intent": intent, "source": "rule"})

    return {
        "intent": intent,
        "current_stage": NodeStage.INPUT_ANALYSIS.value,
    }


# ---------------------------------------------------------------------------
# 3. 多模态理解（第 11、14.2 节）
# ---------------------------------------------------------------------------


async def multimodal_analysis(state: MedicalState) -> dict[str, Any]:
    """读取附件、解析 PDF、理解图片（第 11、14.2 节）。

    本节点做三件事，顺序不能换：

    1. 从 `state["media_files"]` 的路径读字节，交给 `multimodal.prepare_media`
       分流：PDF 抽文字（立即可用），图片编码成 data URL（待模型分析）。
    2. 把需要视觉模型的图片发给主 Agent（多模态模型，第 35 节）。
    3. 按 `file_id` 把观察结果回填到附件上。

    失败降级为**如实标记「未识别」**，而不是留空让下游以为「看过了但没异常」。
    """
    files = list(state.get("media_files") or [])
    user_text = state.get("user_text") or ""

    async with node_span(
        NodeStage.MULTIMODAL_ANALYSIS,
        payload_in={"files": [item.get("file_id") for item in files]},
    ) as span:
        prior = list(state.get("media") or [])
        current_ids = {str(item.get("file_id", "")) for item in files}

        if not files:
            span.mark("skipped")
            return {
                "media": prior,
                "image_observations": [],
                "multimodal_summary": "",
                "current_stage": NodeStage.MULTIMODAL_ANALYSIS.value,
            }

        prepared = prepare_media(
            [
                {**item, "raw": _read_bytes(item.get("path"))}
                for item in files
            ]
        )

        if not prepared.needs_vision:
            # 只有 PDF（或全部读取失败）：不需要视觉调用
            span.set_output(
                {
                    "vision": 0,
                    "assets": len(prepared.assets),
                    "skipped": prepared.skipped,
                }
            )
            # 报告类附件也有解析出来的正文，同样属于「已经交付给用户」的内容
            span.set_digest(media_digest(prepared.assets))
            return {
                "media": _merge_media(prepared.assets, prior, current_ids),
                "image_observations": [],
                "multimodal_summary": "",
                "current_stage": NodeStage.MULTIMODAL_ANALYSIS.value,
            }

        agent = get_main_agent()
        try:
            analysis = await agent.analyze_media(
                prepared.pending,
                user_text=user_text,
                images=prepared.images,
            )
        except ModelError as exc:
            logger.warning("多模态分析失败，如实标记未识别 | %s", exc)
            span.set_output({"degraded": True, "error": str(exc)})
            assets = [
                MediaAsset(
                    file_id=a.file_id,
                    kind=a.kind,
                    name=a.name,
                    observation="本次未能识别该文件的内容，请以医生面诊为准。",
                )
                if not a.observation
                else a
                for a in prepared.assets
            ]
            return {
                "media": _merge_media(assets, prior, current_ids),
                "image_observations": [],
                "multimodal_summary": "本次上传的图片未能完成分析。",
                "current_stage": NodeStage.MULTIMODAL_ANALYSIS.value,
            }

        _note_model(span, agent, PROMPT_MULTIMODAL_ANALYSIS)
        assets = apply_observations(
            prepared.assets,
            analysis.observations,
            vision_ids=prepared.pending_ids(),
        )
        span.set_output(
            {
                "vision": len(prepared.pending),
                "observations": len(analysis.observations),
                "summary": analysis.summary,
                "skipped": prepared.skipped,
            }
        )
        span.set_digest(media_digest(analysis.observations, analysis.summary))

    return {
        "media": _merge_media(assets, prior, current_ids),
        "image_observations": [obs.model_dump() for obs in analysis.observations],
        "multimodal_summary": analysis.summary,
        "current_stage": NodeStage.MULTIMODAL_ANALYSIS.value,
    }


# ---------------------------------------------------------------------------
# 4. 症状抽取（第 14.3 节）
# ---------------------------------------------------------------------------


async def symptom_extraction(state: MedicalState) -> dict[str, Any]:
    """抽取结构化症状，并与历史症状增量合并（第 14.3、42 节）。

    失败降级为**保留原症状**（不覆盖、不清空）。用户这轮说的没抽到，
    至少之前抽到的还在——比清空强，也比编一段强。
    """
    agent = get_main_agent()
    prior = as_symptom(state)

    async with node_span(
        NodeStage.SYMPTOM_EXTRACTION,
        payload_in={"prior_empty": prior.is_empty()},
    ) as span:
        try:
            extracted = await agent.extract_symptom(
                state.get("user_text") or "", prior_symptom=prior
            )
        except ModelError as exc:
            logger.warning("症状抽取失败，保留已有症状 | %s", exc)
            span.set_output({"degraded": True, "error": str(exc)})
            return {"current_stage": NodeStage.SYMPTOM_EXTRACTION.value}

        merged = prior.merge(extracted)
        _note_model(span, agent, PROMPT_SYMPTOM_EXTRACTION)
        span.set_output({"extracted": extracted.model_dump(), "merged": merged.summary()})
        # 展示**合并后**的症状（含历史轮次已抽到的），因为下游与最终答复用的
        # 就是它；只展示本轮抽取结果会和答复里的症状对不上。
        span.set_digest(symptom_digest(merged))

    return {
        "symptom": merged.model_dump(),
        "current_stage": NodeStage.SYMPTOM_EXTRACTION.value,
    }


# ---------------------------------------------------------------------------
# 5. 风险初筛（第 14.4、40、41 节）
# ---------------------------------------------------------------------------


async def risk_screening(state: MedicalState) -> dict[str, Any]:
    """模型初筛 + 规则层合并（第 40、41 节）。

    ⚠ **安全性最关键的节点**。模型失败时绝不允许默认成「风险 0」——
    降级路径是退回规则层结论。实际效果是：模型不可用时，胸痛的用户
    仍然被判为 4 级并走紧急路径。

    这里会**再跑一次规则安检**，这次把图片与报告的解析文本一起扫。
    `input_guardrail` 跑在图的最前面，那时 PDF 还没解析出来。
    """
    agent = get_main_agent()
    symptom = as_symptom(state)
    media = [MediaAsset.model_validate(m) for m in state.get("media") or []]

    async with node_span(
        NodeStage.RISK_SCREENING,
        payload_in={"prior_rule_level": int(state.get("rule_risk_level") or 0)},
    ) as span:
        screening = _rule_screen(
            state, "\n".join(m.observation for m in media if m.observation)
        )
        # 两轮规则结果取并集：前面命中过的不能因为这次没扫到就丢掉
        rule_level = RiskLevel.clamp(
            max(int(screening.level), int(state.get("rule_risk_level") or 0))
        )
        rule_hits = list(
            dict.fromkeys([*(state.get("emergency_signals") or []), *screening.hit_ids])
        )
        rule_signals = list(
            dict.fromkeys([*(state.get("rule_signals") or []), *screening.signals])
        )

        try:
            model_risk = await agent.analyze_risk(
                symptom=symptom,
                media=media,
                user_text=state.get("user_text") or "",
            )
        except ModelError as exc:
            logger.warning(
                "风险初筛模型调用失败，退回规则层结论 | 规则等级=%d | %s",
                int(rule_level),
                exc,
            )
            span.set_output(
                {"degraded": True, "error": str(exc), "level": int(rule_level)}
            )
            # 模型侧没跑成，就**只**展示规则层的结论——不给一个模型根本没
            # 给出的等级，那会让人以为模型判过。
            span.set_digest(
                risk_digest(
                    final_level=int(rule_level),
                    rule_level=int(rule_level),
                    rule_signals=rule_signals,
                )
            )
            return {
                "risk": RiskAssessment(
                    level=int(rule_level),
                    is_emergency=rule_level >= RiskLevel.EMERGENCY,
                    needs_immediate_care=rule_level >= RiskLevel.URGENT,
                    signals=rule_signals,
                    rationale="模型侧风险分析未能完成，本次采用规则层的独立结论。",
                    rule_hits=rule_hits,
                    source="rule",
                ).model_dump(),
                "rule_risk_level": int(rule_level),
                "emergency_signals": rule_hits,
                "rule_signals": rule_signals,
                "current_stage": NodeStage.RISK_SCREENING.value,
            }

        merged = model_risk.merged_with_rule(rule_level, rule_hits)
        merged.signals = list(dict.fromkeys([*merged.signals, *rule_signals]))

        # ---- 契约层一致性校验（2026-10-01 P0-B2）：只标记，不改判级 ----
        # 触发条件：最终等级是紧急，但 (a) 规则层一条都没命中，且
        #           (b) 模型自己给的 signals 也匹配不到任何已知危险类别。
        # 两个条件同时成立才标记，避免把「规则层已印证/规则层未覆盖但模型中肯」
        # 的正常情况误标成待复核。
        review_reason = ""
        if merged.risk_level >= RiskLevel.EMERGENCY and not merged.rule_hits:
            if _unmatched_emergency_signals(merged.signals):
                merged.needs_review = True
                review_reason = (
                    "模型判定为紧急风险，但规则层未命中任何危险类别，"
                    "且模型给出的 signals 也匹配不到已知危险类别"
                )
                logger.warning(
                    "风险等级缺少印证，已标记待复核（不改判级） | 等级=%d | "
                    "模型级=%d | 规则级=%d | signals=%s",
                    int(merged.level),
                    int(model_risk.level),
                    int(rule_level),
                    merged.signals,
                )

        _note_model(span, agent, PROMPT_RISK_ANALYSIS)
        span.set_output(
            {
                "model_level": int(model_risk.level),
                "rule_level": int(rule_level),
                "final_level": int(merged.level),
                "source": merged.source,
                "needs_review": merged.needs_review,
                "review_reason": review_reason,
            }
        )
        span.set_digest(
            risk_digest(
                final_level=int(merged.level),
                model_level=int(model_risk.level),
                rule_level=int(rule_level),
                # 两侧信号分开传：`merged.signals` 是并集，合成一行会造出
                # 「Level 0 却命中危险信号」这种自相矛盾的展示（见函数说明）。
                rule_signals=rule_signals,
                model_signals=model_risk.signals,
                needs_review=merged.needs_review,
            )
        )

    return {
        "risk": merged.model_dump(),
        "rule_risk_level": int(rule_level),
        "emergency_signals": rule_hits,
        "rule_signals": rule_signals,
        "current_stage": NodeStage.RISK_SCREENING.value,
    }


# ---------------------------------------------------------------------------
# 6. 紧急响应（第 15、41 节）
# ---------------------------------------------------------------------------


async def emergency_response(state: MedicalState) -> dict[str, Any]:
    """高风险短路：直接给紧急就医提示，**不调模型**。

    文案由 `safety.guardrail.emergency_response_text()` 写死。
    理由：等到模型返回再告诉胸痛的用户「快点去急诊」，本身就是安全缺陷。
    """
    risk = RiskAssessment.model_validate(state.get("risk") or {})
    signals = list(state.get("rule_signals") or []) or list(risk.signals)

    async with node_span(
        NodeStage.EMERGENCY_RESPONSE, payload_in={"signals": signals}
    ) as span:
        if not signals:
            # 模型识别出的急症而规则层没命中：用模型给出的危险信号，
            # 仍然不再调一次模型。
            signals = ["需要紧急处理的危险信号"]

        screening = InputScreening(
            level=RiskLevel.EMERGENCY,
            hits=[
                RuleHit(rule_id="emergency", label=item, level=4, keywords=())
                for item in signals
            ],
        )
        merged_risk = risk.merged_with_rule(RiskLevel.EMERGENCY, signals)
        level = int(merged_risk.level)
        sections = render_sections(FinalAnswer(), None, risk_level=level)
        span.set_output({"level": level, "signals": signals})
        span.set_digest(emergency_digest(signals))

    return {
        "final_answer": emergency_response_text(screening),
        "result_sections": sections,
        # ⚠ 必须把合并后的等级**写回状态**，不能只在本地变量里算一下。
        #
        # 从 `input_guardrail` 短路过来时（规则命中 4 级），`risk_screening`
        # 根本没跑过，状态里没有 `risk` 这个键。只返回 final_answer 的话，
        # 下游读到的风险等级是 0——于是 API 一边渲染「请立即就医」，
        # 一边给出「一般咨询 / 无需立即就医」，落库的风险等级也是 0。
        # 而**恰恰是最危险的那条路径**会走到这里。
        "risk": merged_risk.model_dump(),
        "rule_risk_level": level,
        "rule_signals": signals,
        "followup_questions": [],
        "needs_followup": False,
        "finished": True,
        "current_stage": NodeStage.EMERGENCY_RESPONSE.value,
    }


# ---------------------------------------------------------------------------
# 7. 追问（第 12、13 节）
# ---------------------------------------------------------------------------

# 核心字段 → 确定性追问话术。模型判「不必追问」而代码判据仍缺时用它兜底，
# 让「核心信息缺失必然问一轮」不依赖 7B 的判断（实测同一模型对
# 「我的头很昏，鼻子有点堵，嗓子疼」会判 needs_followup=false，
# 尽管 body_part / duration 都还空着）。
_FIELD_QUESTIONS: dict[str, str] = {
    "body_part": "具体是哪个部位不舒服？",
    "symptoms": "主要有哪些不舒服的表现？",
    "duration": "这种情况持续多久了？",
}


def _fallback_questions(state: MedicalState) -> list[str]:
    """模型说「不用追问」时，用固定话术补齐代码层确认过的核心缺口。

    与 `routing.should_ask_followup()` 同一口径：只问「核心字段还没有值、
    且之前没问过」的字段（`asked_fields`），避免换个说法重复追问。
    返回空列表表示确实没有可问的，节点就照模型的判断跳过。
    """
    asked = set(state.get("asked_fields") or [])
    pending = [field for field in missing_core_fields(state) if field not in asked]
    return [_FIELD_QUESTIONS[field] for field in pending if field in _FIELD_QUESTIONS]


async def followup_ask(state: MedicalState) -> dict[str, Any]:
    """生成追问问题（第 12 节）。

    只有 `routing.should_ask_followup()` 判为「值得问一轮」时才会执行到这里。
    失败降级为**不追问、直接进专科分析**——追问失败不该让用户卡住。
    """
    agent = get_main_agent()
    symptom = as_symptom(state)
    asked = list(state.get("asked_questions") or [])
    asked_fields = list(state.get("asked_fields") or [])

    async with node_span(
        NodeStage.FOLLOWUP_ASK, payload_in={"asked": len(asked)}
    ) as span:
        try:
            decision = await agent.ask_followup(
                symptom=symptom,
                asked_questions=asked,
                user_text=state.get("user_text") or "",
                # 我们这边看到的缺口，进 metadata 供 provider 使用（不进 Prompt）
                missing_fields=missing_core_fields(state),
            )
        except ModelError as exc:
            logger.warning("追问生成失败，跳过追问直接分析 | %s", exc)
            span.set_output({"degraded": True, "error": str(exc)})
            return {
                "needs_followup": False,
                "followup_questions": [],
                "current_stage": NodeStage.FOLLOWUP_ASK.value,
            }

        questions = [q.question for q in decision.to_questions()]
        _note_model(span, agent, PROMPT_FOLLOWUP)
        span.set_output({"questions": questions, "needs_followup": bool(questions)})

        # P1-B4 续：追问里不能出现「有没有图片可以看看」这类索图问题（2026-10-02
        # 全量实测 13635 命中）。用户是纯文字主诉，问他要图片等于没看他写的东西。
        # 提示词补了规则，但本项目已四次证明 7B 对这类禁令不服从（见
        # `media_hallucination_guard` 顶部说明），所以这里做确定性过滤。
        #
        # ⚠ 这一段原先在 `async with` **外面**。为了让前端展开区展示的是
        # **最终真的问出口的那几句**，它必须在 span 内执行——否则摘要里会出现
        # 一句被过滤掉的索图问题，界面就在展示系统实际没问过的话。
        questions, dropped_q = scrub_followup_questions(questions)
        if dropped_q:
            logger.info("追问里出现索图问题，已过滤 | 删=%s", dropped_q)
            span.set_output({"dropped_image_questions": dropped_q})

        if not questions:
            # 模型判了「信息已足够」。但代码判据（routing.should_ask_followup）是
            # 独立的一道门槛：核心字段缺着就说明这轮问不出东西来后面还会缺，
            # 两者背离时以「先把缺口补上」为准——但只补还没问过的，不重复问。
            questions = _fallback_questions(state)
            if questions:
                logger.info(
                    "模型判定不必追问，但核心字段缺口仍在，改用确定性追问 | 话术=%s",
                    questions,
                )
            else:
                # 完全静默会让排查的人以为追问功能坏了：日志里只看得到 routing 的
                # 「信息不足，追问字段=[...]」，紧接着就进专科分析了。
                logger.info(
                    "模型判定信息已足够，本轮不追问 | 代码侧缺口=%s | 模型声明缺口=%s",
                    missing_core_fields(state),
                    list(decision.missing_fields or []),
                )
                return {
                    "needs_followup": False,
                    "followup_questions": [],
                    "current_stage": NodeStage.FOLLOWUP_ASK.value,
                }

        span.set_digest(followup_digest(questions, missing_core_fields(state)))

    return {
        "needs_followup": True,
        "followup_questions": questions,
        # 本轮问过的记进状态，下一轮据此去重（第 13 节「已询问信息」）
        "asked_questions": list(dict.fromkeys([*asked, *questions])),
        # 字段级的记录：`routing.should_ask_followup()` 靠它避免换个说法再问一遍
        "asked_fields": list(
            dict.fromkeys([*asked_fields, *_asked_fields(state, decision)])
        ),
        "final_answer": _render_followup_reply(questions),
        "finished": False,
        "current_stage": NodeStage.FOLLOWUP_ASK.value,
    }


def _asked_fields(state: MedicalState, decision: FollowUpDecision) -> list[str]:
    """这一轮到底「要了哪几类信息」。

    优先信模型给的 `missing_fields`——它最清楚自己刚问的是什么。
    模型没给时才回落到代码层算出的核心字段缺口。

    **不做过滤**：模型报的字段名可能不在 `CORE_FIELDS` 里（比如它问的是
    有没有发热）。那些名字照记不误。`should_ask_followup()` 的判据是
    「核心字段里还有哪些没被要过」，多出来的名字不参与判断，
    但它们真实记录了「这一轮问的是什么」，人工看状态时不会被误导。
    """
    declared = [f for f in (decision.missing_fields or []) if f]
    return list(dict.fromkeys(declared or missing_core_fields(state)))


def _render_followup_reply(questions: Sequence[str]) -> str:
    """追问的回复正文。

    刻意不用模型生成这段：问题本身已经是模型输出的，再让模型把它们
    包装成一段寒暄，只是多一次调用和一次失真机会。
    """
    lines = ["为了给出更贴切的参考意见，还需要您补充几点：", ""]
    lines.extend(f"{index}. {q}" for index, q in enumerate(questions, start=1))
    lines.append("")
    lines.append("您可以直接用文字回答，也可以补充照片或检查报告。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. 分派（第 16、19 节）
# ---------------------------------------------------------------------------


async def dispatch(state: MedicalState) -> dict[str, Any]:
    """路由 + 构造每个专科的统一请求（第 16、19 节）。

    路由失败降级为**关键词匹配**（`SpecialtySpec.keywords` 就是为此准备的），
    仍然没有命中则返回空路由——宁可少调几个专科，也不要乱调。
    """
    agent = get_main_agent()
    symptom = as_symptom(state)
    media = [MediaAsset.model_validate(m) for m in state.get("media") or []]
    user_text = state.get("user_text") or ""
    completed = list(state.get("completed_specialties") or [])

    # ⚠ 候选集是**全部**专科，不能把已分析过的剔出去。
    #
    # 这里曾经写成 `candidates = [k for k in 全部 if k not in completed]`，
    # 后果是一轮问诊把所有专科跑完之后，用户补充「眼睛比昨天更红了，
    # 还开始疼」——恰恰**最需要重跑眼科**的一句话——候选集是空的，
    # 路由压根不会被调用，用户收到的是「本次没有匹配到合适的专科方向」。
    #
    # 第 42 节 Medical Context Memory 要的是「不重复劳动」，不是
    # 「同一个专科这辈子只准分析一次」。信息是分轮次到达的，
    # 新信息落在旧专科上是常态，所以正确做法是把「已分析过」当作
    # **目录里的标注**交给模型判断：没有新信息时它自然不会重选，
    # 有新信息时它才重选。`analyzed` 参数就是这个标注。
    candidates = [spec.key for spec in SPECIALTIES]

    async with node_span(
        NodeStage.SPECIALIST_DISPATCH,
        payload_in={"candidates": candidates, "analyzed": completed},
    ) as span:
        if not candidates:
            # 只在专科目录**配置为空**时走到这里（≠「都分析过了」）。
            # 仍然短路，因为把一个空目录喂给模型只会得到空路由，
            # 白花一次调用。
            span.mark("skipped")
            routing = RoutingDecision(
                unmatched_reason="当前没有配置任何专科能力。"
            )
        else:
            try:
                routing = await agent.route(
                    symptom=symptom,
                    media=media,
                    user_text=user_text,
                    available=candidates,
                    analyzed=completed,
                )
                _note_model(span, agent, PROMPT_ROUTING)
            except ModelError as exc:
                logger.warning("专科路由失败，退回关键词匹配 | %s", exc)
                routing = _keyword_routing(user_text, symptom, candidates)
                span.set_output({"degraded": True, "error": str(exc)})

        selected = routing.specialties[:MAX_SPECIALISTS_PER_ROUND]
        context = as_medical_context(state)
        requests = {
            key: SpecialistRequest(
                session_id=state.get("session_id") or "",
                trace_id=state.get("trace_id") or "",
                symptom=symptom,
                medical_context=context,
                main_agent_hypothesis=routing.reasons.get(key, ""),
                focus_questions=list(routing.focus_questions.get(key) or []),
            ).model_dump(mode="json")
            for key in selected
        }

        span.set_output(
            {
                "selected": selected,
                "reasons": routing.reasons,
                "unmatched_reason": routing.unmatched_reason,
            }
        )
        # `selected` 是派发后的 Agent key（如 `ent_eye`），摘要里翻回中文名，
        # 与专科步骤上的 `detail` 用同一套叫法。
        span.set_digest(
            dispatch_digest(selected, routing.reasons, routing.unmatched_reason)
        )

    return {
        "routing": routing.model_dump(),
        "specialist_requests": requests,
        "current_stage": NodeStage.SPECIALIST_DISPATCH.value,
    }


def _keyword_routing(
    user_text: str, symptom: SymptomProfile, candidates: Iterable[str]
) -> RoutingDecision:
    """路由的确定性兜底：按专科关键词匹配。

    只在模型路由失败时使用。命中即选，不做优先级排序——
    兜底的价值是「不至于一个专科都不调」，不是「选出最优专科」。
    """
    text = f"{user_text}\n{symptom.summary()}"
    selected: list[str] = []
    reasons: dict[str, str] = {}

    for key in candidates:
        spec = get_specialty(key)
        if spec is None:
            continue
        hits = [kw for kw in spec.keywords if kw in text]
        if hits:
            selected.append(key)
            reasons[key] = f"关键词匹配命中：{'、'.join(hits[:3])}"

    logger.info("关键词兜底路由 | 命中=%s", selected or "无")
    return RoutingDecision(
        specialties=selected,
        reasons=reasons,
        unmatched_reason="" if selected else "没有匹配到合适的专科（关键词兜底）",
    )


# ---------------------------------------------------------------------------
# 9. 专科分析（第 18、20、62 节）
# ---------------------------------------------------------------------------


async def specialty_analysis(payload: dict[str, Any]) -> dict[str, Any]:
    """一个专科的分析（第 18、20、62 节）。

    ⚠ **这不是普通节点，只能通过 `Send` 调用。** 入参是 Send 的载荷，
    不是整张 `MedicalState`：

    ```python
    Send("specialty_analysis", {"specialty": "ent_eye", "request": {...}})
    ```

    为什么用 `Send` 而不是「四个专科各建一个节点 + 条件边选子集」
    ---------------------------------------------------------
    后者看起来更直观，但在 LangGraph 里是错的。`add_edge([a, b, c, d], join)`
    的语义是「等**全部四个**节点完成」（源码 `add_edge` 文档原话：
    wait for ALL of the start nodes to complete）。路由只选中两个时，
    另外两个永远不会运行，汇聚节点于是永远等不到 → **图静默终止**：
    没有 `fused`、没有 `final_answer`、`finished` 仍是 False，用户界面空白。

    更糟的是这个错误在 mock 模式下看不出来：mock 路由默认返回全部四个专科，
    正好凑齐了等待条件。真实模型路由到一两个专科时才会暴露。

    `Send` 的语义正是这里需要的（已实测验证）：同一个节点被派发 N 次、
    在同一个超步里并行执行，下游节点**恰好运行一次**，且各次返回值
    按 reducer 合并回父状态。N 为 1 或 4 都成立。

    返回值里 `specialist_results` 与 `completed_specialties` 都带 reducer
    （见 `graph/state.py`）——多个 Send 副本在同一个超步里写它们。
    """
    key = str(payload.get("specialty") or "")
    spec = get_specialty(key)
    raw = payload.get("request")

    if spec is None or not raw:
        # Send 载荷由 dispatch 构造，缺东西说明是装配错误。
        # 如实记一笔并返回空更新：不生成任何结果——
        # 编一个「该专科无异常」是这里最坏的做法（第 64 节）。
        logger.error("专科节点收到无效载荷，跳过 | specialty=%s | has_request=%s", key, bool(raw))
        return {}

    request = SpecialistRequest.model_validate(raw)
    adapter = get_specialist_adapter()

    async with node_span(
        NodeStage.SPECIALTY_ANALYSIS,
        detail=spec.name,
        payload_in={"specialty": spec.key},
    ) as span:
        result = await adapter.call(spec, request)

        # P1-B4：专科结果进入图的**唯一入口**，在这里做一次确定性清洗。
        # 无图病例下 7B 会稳定写出「图片不清晰，需要重新拍摄」这类凭空捏造，
        # 且提示词/schema 层四种改法均无效（详见 media_hallucination_guard 模块
        # 文档）。一个拦点守住五个下游：落库、specialist_block→fusion、
        # _fallback_fusion→missing_info、_fusion_block→finalize，以及**前端展示**。
        #
        # 附件有无由 `route_specialties` 经 Send 载荷传来（本节点看不到 state）。
        cleaned = scrub_specialist_result(
            result.model_dump(mode="json"),
            has_media=bool(payload.get("has_media")),
        )

        span.set_output(
            {
                "status": result.status,
                "urgency": result.urgency,
                "directions": result.possible_directions[:3],
                "error": result.error,
                "b4_scrubbed": cleaned.get("_b4_scrubbed") or [],
            }
        )
        # ⚠ 摘要必须读**清洗后**的 `cleaned`，不能读原始 `result`。
        #
        # 这里踩过一次：直接拿 `result` 生成摘要，会把清洗掉的那句
        # 「图片不清晰，无法看清边界」重新端到前端——本轮明明没有附件，
        # 界面上却写着「看不清图」，与答复正文自相矛盾。幻视清洗是**唯一入口**，
        # 展示口径必须与它一致（这正是本项目在第 64 节反复强调的「一个拦点」）。
        #
        # 只有拿到有效结论才展示要点。失败时留空——步骤本身已经标红，
        # 这里再编一句「该专科无异常」是最坏的做法（第 64 节）。
        span.set_digest(specialty_digest(cleaned) if result.status == "ok" else "")

    return {
        "specialist_results": {spec.key: cleaned},
        "completed_specialties": [spec.key],
        "current_stage": NodeStage.SPECIALTY_ANALYSIS.value,
    }


async def no_specialty(payload: dict[str, Any]) -> dict[str, Any]:
    """没有专科可调用时的承接节点（第 72 节）。

    **它刻意什么都不做**，存在的唯一理由是让图有地方可去。

    没有它的时候，空路由会让条件边一个分支都不激活，该超步之后就没有
    后继节点了——图直接结束，整轮问诊静默终止（实测：没有 `fused`、
    没有 `final_answer`、`finished` 仍是 False，用户界面一片空白）。
    而「没有匹配到专科」是完全正常的输入，「最近有点累」就不该硬塞给某个专科。

    同样通过 `Send` 调用，入参是空载荷（它不需要任何上下文）。

    不改 `specialist_results`：那里本来就该是空的。
    融合节点对空结果的处理已经写好（见 `_fallback_fusion`），
    这里塞一个占位进去反而会让它以为「有个专科返回了空结论」。
    """
    async with node_span(NodeStage.SPECIALIST_DISPATCH, detail="无匹配专科") as span:
        span.mark("no_specialty")
    return {"current_stage": NodeStage.SPECIALIST_DISPATCH.value}


# ---------------------------------------------------------------------------
# 10. 结果融合（第 37、38、64 节）
# ---------------------------------------------------------------------------


async def result_fusion(state: MedicalState) -> dict[str, Any]:
    """融合各专科意见（第 37、38 节）。

    失败降级为**确定性拼接**：把可用的专科结论直接串起来，并保留
    「哪些专科不可用」的事实。绝不允许出现「融合失败所以告诉用户没问题」。
    """
    agent = get_main_agent()
    results = dict(state.get("specialist_results") or {})
    symptom = as_symptom(state)
    media = [MediaAsset.model_validate(m) for m in state.get("media") or []]
    risk = RiskAssessment.model_validate(state.get("risk") or {})

    async with node_span(
        NodeStage.RESULT_FUSION, payload_in={"specialties": list(results)}
    ) as span:
        if not results:
            # 一个专科都没调用（第 72 节：当前系统未覆盖的方向）。
            # 不调模型：没有专科意见可融合，让模型自由发挥只会产出
            # 未经专科支撑的疾病方向（第 54 节明令禁止）。
            span.mark("skipped")
            fused = _fallback_fusion(
                {}, risk, symptom=symptom, user_text=state.get("user_text") or ""
            )
        else:
            try:
                fused = await agent.fuse(
                    user_text=state.get("user_text") or "",
                    symptom=symptom,
                    media=media,
                    risk=risk,
                    specialist_results=results,
                )
                _note_model(span, agent, PROMPT_FUSION)
            except ModelError as exc:
                logger.warning("结果融合失败，退回确定性拼接 | %s", exc)
                fused = _fallback_fusion(
                    results, risk, symptom=symptom, user_text=state.get("user_text") or ""
                )
                span.set_output({"degraded": True, "error": str(exc)})

        # ---- P1-E1：模型交付不齐时，由代码补齐它结构上欠我们的东西 ----
        #
        # 实测（2026-10-02，6 例完整链路）：fusion 账本全部 `att=1/3 finish=stop`
        # （**从未失败**），但它交回来的东西缺口很大 —— `specialty_sections`
        # 6/6 全空、`analysis_direction` 6/6 全空，于是「二、三」两节整节消失。
        # `_fallback_fusion` 只在**调用抛异常**时生效，所以它一直没机会兜。
        #
        # 这里的策略是**模型优先、缺了才补**（绝不做无条件覆盖，否则会把模型
        # 写好的内容冲掉）：
        #   · 第三节：模型给了就用模型的；为空而专科有 ok 结果 ⇒ 代码按注册表顺序构造
        #   · 第二节：为空 ⇒ 用确定性兜底文案（与 `_fallback_fusion` 同一口径）
        #   · 第八节：为空 ⇒ 用 `risk_advice(level)` 兜底（原先完全没有这道兜底）
        #
        # ⚠ 这些"是代码补的"标记必须写进 `payload_out`，**不能**用 `span.mark()`：
        #   `mark()` 覆写的是 span.status，而 traces.status 列是 String(16)
        #   （`db/models.py:266`）。本行原先写 `span.mark("sections_rebuilt_by_code")`
        #   （24 字）⇒ 7 例完整链路在**落库**时 `(1406, "Data too long for column
        #   'status' at row 7")` 整请求 500 —— 模型全部成功、账本齐全，却在最后
        #   一步写 trace 时炸掉。`mark()` 只用于 `skipped` / `no_specialty` 这类短状态。
        e1_filled: list[str] = []

        if not fused.specialty_sections:
            built = build_specialty_sections(results)
            if built:
                fused.specialty_sections = built
                e1_filled.append("specialty_sections")

        reference = _fallback_fusion(
            results, risk, symptom=symptom, user_text=state.get("user_text") or ""
        )
        if not (fused.analysis_direction or "").strip():
            # ⚠ 不能无脑借 `_fallback_fusion().analysis_direction`。
            #
            # `reference` 的第二节文案是「本次未能完成各专科意见的综合整理，
            # 以下为各专科意见的原始汇总。」—— 它在**真降级**（融合调用抛异常）
            # 时是准确的，但这里触发的原因完全不同：模型融合成功了，只是**没写
            # 第二节的引导语**。借过来就等于对用户说「系统失败了」。
            #
            # 实测（2026-10-02 最终交卷 20 例）：第三节完整的 6 例里，第二节
            # 全部命中这句自贬文案 —— 专科意见明明汇总齐了，用户读到的却是
            # 「未能完成综合整理」。这是"系统在正常工作却自报失败"，
            # 比缺一节更伤：它让用户与演示观众无法分辨哪次才是真的坏了。
            #
            # 修法：专科意见齐备时，改用一句**如实**的引导语（并且它有个附带
            # 好处 —— 「未能完成综合整理」此后只在真降级时出现，那句话本身
            # 就成了可信的降级信号）。只有连专科意见都没有时，才退回
            # `reference`（此时它给的是「均未能返回分析结果」或「未匹配到专科」，
            # 两种都是准确的）。
            filled = _direction_for_sections(fused.specialty_sections)
            fused.analysis_direction = filled or reference.analysis_direction
            e1_filled.append("analysis_direction")
        if not (fused.risk_notice or "").strip():
            fused.risk_notice = reference.risk_notice
            e1_filled.append("risk_notice")

        span.set_output(
            {
                "sections": [s.get("specialty") for s in fused.specialty_sections],
                "unavailable": fused.unavailable_specialties,
                "risk_level": fused.risk_level,
                "conflicts": fused.conflicts,
                "e1_filled_by_code": e1_filled,
                # 第五节的**唯一**内容来源。之前没落库，于是"第五节为什么空了"
                # 事后完全查不出来（2026-10-03 实测：为了给 `render_sections`
                # 的第五节兜底取证，翻遍 traces 都拿不到这个值）。
                # `missing_info` 是 list[str]，JSON 列无长度限制（第 56 节）。
                "missing_info": list(fused.missing_info),
            }
        )
        # ⚠ `sections[].specialty` 存的是 **Agent key**（`ent_eye`），中文名在
        # `specialty_name`。展示要中文，否则界面上会出现「纳入专科：ent_eye」。
        # ⚠ 刻意不传 `fused.conflicts`：它只喂下游模型（`_fusion_block()`），
        #   九段式交付物里没有它，搬给用户看就越过了第 46 节那条线。
        #   详见 `stage_digest.fusion_digest` 的说明。
        span.set_digest(
            fusion_digest(
                sections=[
                    s.get("specialty_name") or s.get("specialty")
                    for s in fused.specialty_sections
                ],
                unavailable=fused.unavailable_specialties,
                risk_level=fused.risk_level,
            )
        )

    return {
        "fused": fused.model_dump(mode="json"),
        "current_stage": NodeStage.RESULT_FUSION.value,
    }


def _symptom_display(symptom: SymptomProfile | None, user_text: str) -> str:
    """结果页「一、症状总结」的文本。

    结构化抽取失败时**退回用户原话**。原先这里直接取 `symptom.summary()`，
    而抽取失败时它返回「（尚未获取到有效症状信息）」——用户明明打了
    「骨头痛」，结果页却说他没提供有效信息，读起来像系统把他的话弄丢了。
    原话一直都在 `user_text` 里，没有理由不用。

    只在**结构化字段为空**时才退回原话：抽到了症状就以结构化结果为准，
    否则会把「部位：头部 / 主要症状：疼痛」和一大段口语混在一起。
    """
    if symptom is not None and not symptom.is_empty():
        return symptom.summary()

    # 抽取成功但没抽出东西时，模型写的 raw_text 比原始输入更干净，优先用
    text = ((symptom.raw_text if symptom else "") or user_text or "").strip()
    if not text:
        return symptom.summary() if symptom is not None else ""

    if len(text) > 200:
        text = f"{text[:200]}…"
    return f"您描述的症状：{text}\n（本轮未能完成结构化症状抽取，以上为您的原话。）"


def build_specialty_sections(
    results: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """从专科结果**确定性**构造第三节内容（P1-E1）。

    为什么必须是代码构造的一次机会：
    `result_fusion` 实测里 fusion 模型**从未返回过 `specialty_sections`**
    （6/6 完整链路全空），而专科明明 `status=ok` ⇒ 「三、相关专科分析」整节
    从来没出现过。这是"让模型做了它做不了的事"的典型：第三节要的是
    **专科原话的结构化搬运**，不是二次创作（`FinalAnswer` 的说明里也写着
    第三节"原样搬运、不经模型改写"）。

    排序按 `SPECIALTIES` 注册表顺序，稳定可复现 —— 不依赖模型排序。

    只收 `status == "ok"` 的专科；`unavailable` 的由调用方列进
    `unavailable_specialties` 并如实告知（第 64 节）。
    """
    order = {spec.key: index for index, spec in enumerate(SPECIALTIES)}
    ok_items = [
        (key, raw)
        for key, raw in results.items()
        if raw.get("status", "ok") == "ok"
    ]
    ok_items.sort(key=lambda kv: order.get(kv[0], len(order)))

    sections: list[dict[str, Any]] = []
    for key, raw in ok_items:
        sections.append(
            {
                "specialty": key,
                "specialty_name": raw.get("specialty_name") or key,
                "summary": raw.get("symptoms_summary", ""),
                "directions": list(raw.get("possible_directions") or []),
                "exams": list(raw.get("suggested_exams") or []),
            }
        )
    return sections


def _direction_for_sections(sections: list[Mapping[str, Any]] | None) -> str:
    """专科意见齐备时，「二、初步分析方向」的引导语。

    只在**引导语**层面说话：告知用户下面汇总了哪几个专科的意见，**不替模型
    编分析** —— 代码没有临床判断能力，硬凑一句「考虑 XX 病」正是第 54 节
    明令禁止的「未经专科支撑的疾病方向」。

    为什么需要它（2026-10-02 实测）：`result_fusion` 原先在第二节为空时直接
    借 `_fallback_fusion().analysis_direction`，而那句是「本次未能完成各专科
    意见的综合整理，以下为各专科意见的原始汇总。」—— 专科意见明明齐备，
    用户读到的却是「系统失败了」。最终交卷 20 例里，第三节完整的 6 例
    **全部**命中这句，是每轮输出都在犯的高频自贬。

    返回空串表示「没有专科意见可汇总」，由调用方决定退回哪句兜底。
    """
    names: list[str] = []
    for section in sections or []:
        raw = section.get("specialty_name") or ""
        key = section.get("specialty") or ""
        # `specialty_name` 会被上游兜底成 key 本身（`build_specialty_sections`
        # 里的 `raw.get("specialty_name") or key`），所以它长得像 key 时同样要
        # 翻译。不翻的话界面上会出现「综合 ent_eye 的意见」——把内部 Agent key
        # 甩给用户（第 46 节：内部标识不进用户视野）。
        spec = get_specialty(raw) or get_specialty(key)
        name = spec.name if spec else raw
        if name:
            names.append(name)
    if not names:
        return ""
    return f"综合{'、'.join(names)}的意见，初步分析方向如下。"


def _fallback_fusion(
    results: Mapping[str, Mapping[str, Any]],
    risk: RiskAssessment,
    *,
    symptom: SymptomProfile | None = None,
    user_text: str = "",
) -> FusionResult:
    """融合失败时的确定性兜底（第 64 节）。

    做法很朴素：可用的专科原样进第三节，不可用的原样进「未能提供」。
    朴素正是这里要的——它不会把失败说成成功，也不会丢掉任何一个专科。
    """
    sections = build_specialty_sections(results)
    unavailable: list[str] = []
    exams: list[str] = []
    missing: list[str] = []

    for key, raw in results.items():
        if raw.get("status", "ok") != "ok":
            unavailable.append(raw.get("specialty_name") or key)
            continue
        exams.extend(raw.get("suggested_exams") or [])
        missing.extend(raw.get("suggested_info") or [])

    # 「没匹配到专科」和「匹配到了但全都失败」必须分开说。这两种情况
    # 原先共用同一句话，于是「骨科分析失败」会显示成「本次没有匹配到
    # 合适的专科方向」——而同一页的第七节又列着「本次未能提供的专科意见：
    # 骨科」，前后自相矛盾，用户会觉得系统连自己做了什么都不知道。
    if sections:
        direction = "本次未能完成各专科意见的综合整理，以下为各专科意见的原始汇总。"
        care = "建议携带上述信息到相应专科门诊，由医生面诊判断。"
    elif unavailable:
        direction = (
            f"本次匹配到的专科（{'、'.join(unavailable)}）均未能返回分析结果，"
            "因此暂时无法给出专科层面的分析。"
        )
        care = "建议稍后重试；若症状持续或加重，请直接到相应专科门诊由医生面诊判断。"
    else:
        direction = "本次没有匹配到合适的专科方向，无法给出专科层面的分析。"
        care = "建议补充症状的持续时间、变化过程与诱因，或直接到综合门诊由医生面诊判断。"

    # P1-E1：`risk_notice` 也必须有兜底。
    # 原先这个字段**完全没有兜底**，模型给空串就整节消失（实测 595）。
    # 口径复用 `risk_advice()`，与 config/risk_rules.json 一致，不引入新判断。
    notice = risk_advice(int(risk.level)) if risk is not None else ""

    # P1-B4 续：同一份事实不要在「二、四、五」三节各印一遍。
    # 融合模型的自由文本（`fused.analysis_direction` 等）常把专科的
    # 「建议补充信息：…」整段搬进「初步分析方向」，而 finalize 的兜底又把它抄进
    # 四/五节，用户于是看到三处重复（2026-10-02 实测 9091，正文 628 字里三次）。
    # 去重只删**整条相等或整条被包含**的项，宁可少删不误删。
    _dedup = dedup_direction_fields(
        {
            "analysis_direction": direction,
            "missing_info": missing,
        }
    )

    return FusionResult(
        symptom_summary=_symptom_display(symptom, user_text),
        analysis_direction=_dedup.get("analysis_direction", direction),
        specialty_sections=sections,
        concerns=[],
        missing_info=list(dict.fromkeys(_dedup.get("missing_info") or [])),
        suggested_exams=list(dict.fromkeys(exams)),
        care_advice=care,
        risk_notice=notice,
        conflicts=[],
        unavailable_specialties=unavailable,
        risk_level=int(risk.level),
    )


# ---------------------------------------------------------------------------
# 11. 风险复核（第 40 节）
# ---------------------------------------------------------------------------


async def risk_review(state: MedicalState) -> dict[str, Any]:
    """专科意见出来之后再复核一次风险（第 40 节）。

    复核只能维持或提高等级：取 `max(初筛, 复核, 各专科自报紧急程度)`。
    失败时保持初筛结论——**绝不因为复核失败而降低等级**。
    """
    agent = get_main_agent()
    current = RiskAssessment.model_validate(state.get("risk") or {})
    fused = FusionResult.model_validate(state.get("fused") or {})
    results = dict(state.get("specialist_results") or {})

    async with node_span(
        NodeStage.RISK_REVIEW, payload_in={"current_level": int(current.level)}
    ) as span:
        reviewed: RiskAssessment | None = None
        try:
            reviewed = await agent.review_risk(
                fused=fused,
                specialist_results=results,
                current=current,
                user_text=state.get("user_text") or "",
            )
            _note_model(span, agent, PROMPT_RISK_REVIEW)
        except ModelError as exc:
            logger.warning("风险复核失败，维持初筛等级 | %s", exc)
            span.set_output({"degraded": True, "error": str(exc)})

        specialty_level = max(
            (
                int(RiskLevel.clamp(raw.get("urgency") or 0))
                for raw in results.values()
                if raw.get("status", "ok") == "ok"
            ),
            default=int(RiskLevel.GENERAL),
        )
        final = RiskLevel.clamp(
            max(
                int(current.level),
                int(reviewed.level) if reviewed else 0,
                specialty_level,
            )
        )

        span.set_output(
            {
                "initial": int(current.level),
                "reviewed": int(reviewed.level) if reviewed else None,
                "specialty_max": specialty_level,
                "final": int(final),
            }
        )

    merged = RiskAssessment(
        level=int(final),
        is_emergency=final >= RiskLevel.EMERGENCY,
        needs_immediate_care=final >= RiskLevel.URGENT,
        signals=list(
            dict.fromkeys([*current.signals, *(reviewed.signals if reviewed else [])])
        ),
        rationale=(reviewed.rationale if reviewed else "") or current.rationale,
        rule_hits=list(
            dict.fromkeys([*current.rule_hits, *(reviewed.rule_hits if reviewed else [])])
        ),
        source="merged",
    )

    fused.risk_level = int(final)
    return {
        "risk": merged.model_dump(),
        "fused": fused.model_dump(mode="json"),
        "current_stage": NodeStage.RISK_REVIEW.value,
    }


# ---------------------------------------------------------------------------
# 12. 最终回答（第 39 节）
# ---------------------------------------------------------------------------


async def finalize(state: MedicalState) -> dict[str, Any]:
    """生成九段式最终回答（第 39 节）。

    失败降级为**用融合结果直接拼一版**。这一步不能失败到「什么都不给」——
    用户已经等完了整条分析链，此时返回一个错误页是最差的收尾。
    """
    agent = get_main_agent()
    fused = FusionResult.model_validate(state.get("fused") or {})
    risk = RiskAssessment.model_validate(state.get("risk") or {})
    symptom = as_symptom(state)

    async with node_span(
        NodeStage.FINALIZE, payload_in={"risk": int(risk.level)}
    ) as span:
        try:
            answer = await agent.finalize(
                user_text=state.get("user_text") or "",
                symptom=symptom,
                fused=fused,
                risk=risk,
                # 上一轮留下的信息必须一路传到最终回答：`user_text` 只装本轮输入，
                # 用户真正想问的事常常在最初那一句里（2026-10-01 实测见
                # `memory/conversation.py::summary()` 与 final_answer.md 1.0.2）。
                prior_summary=state.get("prior_summary") or "",
            )
            _note_model(span, agent, PROMPT_FINAL_ANSWER)
        except ModelError as exc:
            logger.warning("最终回答生成失败，退回结构化拼接 | %s", exc)
            # P1-B4 续：兜底**必须复用融合层的确定性产出**，不能直接抄 `fused` 的字段。
            #
            # 为什么不能直接抄 `fused.concerns` / `fused.missing_info`
            # （2026-10-02 端到端实测，9091）：
            # 融合是**模型节点**。模型跑成功时 `FusionResult.concerns` 装的是它自己
            # 生成的自由文本；而 `analysis_direction` 常常是**整段汇总**，里面天然
            # 带着「[皮肤科]建议补充信息：…」这种前缀。finalize 这层再把它抄进
            # 四/五节，于是同一句在「二、四、五、七」四段各印一遍（实测正文 628 字
            # 里三次），用户看到的是重复与串位。
            # 走 `_fallback_fusion` 则与「融合模型调用失败」时**逐字同一条路径**：
            #   · `concerns` 恒为 []（由 finalize 的 `if fused is not None` 覆盖写回）
            #   · `missing_info` 只装专科的 `suggested_info`（不再混入 summary/directions）
            #   · `suggested_exams` 同样只取自专科
            # 一份事实只有一个来源、只印一次。
            fallback = _fallback_fusion(
                dict(state.get("specialist_results") or {}),
                risk,
                symptom=symptom,
                user_text=state.get("user_text") or "",
            )
            answer = FinalAnswer(
                symptom_summary=fallback.symptom_summary,
                analysis_direction=fallback.analysis_direction,
                concerns=list(fallback.concerns),
                missing_info=list(fallback.missing_info),
                suggested_exams=list(fallback.suggested_exams),
                care_advice=fallback.care_advice,
                risk_notice=fallback.risk_notice,
            )
            span.set_output({"degraded": True, "error": str(exc)})

        sections = render_sections(
            answer,
            fused,
            risk_level=int(risk.level),
            specialty_names=_specialty_names(),
            user_text=state.get("user_text") or "",
            prior_summary=state.get("prior_summary") or "",
        )

        # ---- P1-E1：finalize 自由文本里的同类幻觉（11313 漏网的根除）----
        #
        # 实测 11313：皮肤科 `uncertainties`/`suggested_info` **都干净**，
        # 但用户可见的第五节写着「需要上传图片帮助分析一下！」。
        # ⇒ 幻觉不在专科字段，而在 finalize 自己生成的自由文本里。
        # 上一轮的守卫只插在 `specialty_analysis` 出口，覆盖不到这里。
        #
        # ⚠ 医嘱字段（care_advice / suggested_exams）按字段豁免「拍片/核磁」
        #   —— 那是指 X 线检查（实测 4288），不是索图。
        media_present = bool(state.get("media") or [])
        sections = scrub_final_text_fields(sections, has_media=media_present)

        # ---- P1-E1：跨科提及**只标记不删改**（用户裁决②）----
        #
        # 历史观测：第八段曾写出「眼科」而该例是骨科主诉。但**本轮 20 例未复现**，
        # 没有发生率数据。生硬切词会破坏正常转诊话术（「如加重请到眼科急诊」
        # 本身可能是正确的分诊建议），故先只记录到 Trace 与日志，
        # 拿到真实发生率再决定是否升级为删改。与 B2 的 `needs_review` 同族。
        allowed_keys = [
            s.get("specialty") for s in fused.specialty_sections if s.get("specialty")
        ]
        if not allowed_keys:
            allowed_keys = [
                key for key, raw in (state.get("specialist_results") or {}).items()
                if raw.get("status", "ok") == "ok"
            ]
        sections = mark_cross_specialty(sections, allowed_keys=allowed_keys)
        cross = sections.get("_e1_cross_specialty")
        if cross:
            logger.info("最终回答提到本轮未调用的科室（仅标记，未改正文） | %s", cross)

        # 不可用专科以**代码层的事实**为准，不看模型说了什么（第 64 节）
        unavailable = list(fused.unavailable_specialties)
        markdown = render_markdown(
            sections,
            risk_label=risk_badge(int(risk.level)),
            unavailable=unavailable,
        )
        span.set_output({
            "unavailable": unavailable,
            "length": len(markdown),
            "e1_scrubbed": sections.get("_e1_scrubbed") or [],
            "e1_cross_specialty": cross or {},
        })

    return {
        "final_answer": markdown,
        "result_sections": sections,
        "finished": True,
        "current_stage": NodeStage.FINALIZE.value,
    }


def _specialty_names() -> dict[str, str]:
    """专科 key → 中文名。"""
    return {spec.key: spec.name for spec in SPECIALTIES}


# ---------------------------------------------------------------------------
# 13. 输出安检（第 41 节）
# ---------------------------------------------------------------------------


async def output_guardrail(state: MedicalState) -> dict[str, Any]:
    """输出侧安全校验 + 免责声明补齐（第 41 节）。

    检查正文、各专科段落与就医建议；发现问题就标记，并补上统一的免责声明。
    **不改写医学内容**——理由见 `safety.guardrail.sanitize_output`。
    """
    from app.safety import DISCLAIMER_TEXT, VIOLATION_NOTICE

    text = state.get("final_answer") or ""
    sections = dict(state.get("result_sections") or {})

    async with node_span(NodeStage.OUTPUT_GUARDRAIL) as span:
        extra = [
            str(section.get("summary") or "")
            for section in (sections.get("specialty_analysis") or [])
        ]
        extra.append(str(sections.get("care_advice") or ""))

        _, review = sanitize_output("\n\n".join([text, *extra]))
        span.set_output(
            {
                "ok": review.ok,
                "flags": review.flags,
                "missing_disclaimer": review.missing_disclaimer,
            }
        )

    final_text = text
    if review.missing_disclaimer:
        final_text = f"{final_text.rstrip()}\n\n> {DISCLAIMER_TEXT}"
    if review.violations and VIOLATION_NOTICE not in final_text:
        final_text = f"{VIOLATION_NOTICE}\n\n{final_text}"

    # 第九段由安全层统一填，前端据此强制展示（第 39 节）
    sections["disclaimer"] = DISCLAIMER_TEXT

    return {
        "final_answer": final_text.strip(),
        "result_sections": sections,
        "safety_flags": _safety_flags(review),
        "current_stage": NodeStage.OUTPUT_GUARDRAIL.value,
    }


def _safety_flags(review: Any) -> list[str]:
    """把安检结论翻译成落库用的标记（第 41、57 节）。

    与 `OutputReview.flags` 的区别在于**免责声明那一条**。

    `OutputReview.flags` 会把缺失记为 `disclaimer_missing`。但走到这里时
    我们已经把它补上了——再记「缺失」就是在描述一个不存在的状态，
    第 57 节的评估统计会因此得出「模型从来不带免责声明」的错误结论，
    而这个结论是评估体系最可能拿去改 Prompt 的输入。

    所以这里改成记录**我们做了什么**（`disclaimer_added`），
    而不是**我们发现了什么**。两件事都有价值，但落库的字段叫
    `safety_flags`，它应该描述这次问诊的处置动作。
    """
    flags = [f"{hit.id}:{hit.matched}" for hit in review.violations]
    if review.missing_disclaimer:
        flags.append("disclaimer_added")
    return flags


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _attachment_meta(state: MedicalState) -> list[dict[str, Any]]:
    """本轮附件的轻量元信息，供意图识别节点判断「有没有图/报告」。"""
    return [
        {
            "file_id": item.get("file_id", ""),
            "kind": item.get("kind", "image"),
            "name": item.get("name", ""),
        }
        for item in (state.get("media_files") or [])
    ]


def _merge_media(
    assets: Sequence[MediaAsset],
    prior: Sequence[Mapping[str, Any]],
    current_ids: set[str],
) -> list[dict[str, Any]]:
    """把本轮解析结果并入累计的媒体列表（第 11、42 节）。

    历史资料要保留：上一轮上传的化验单，这一轮仍然应该参与专科分析——
    用户不会在补充「已经四天了」的时候把片子再传一遍。

    本轮的文件按 `file_id` 覆盖历史（重新上传同一个文件时以最新解析为准），
    历史里不在本轮清单中的排在前面，保持「先来的先展示」。
    """
    merged = [
        dict(item) for item in prior if str(item.get("file_id", "")) not in current_ids
    ]
    merged.extend(asset.model_dump() for asset in assets)
    return merged


def _read_bytes(path: Any) -> bytes:
    """读取附件字节。读不到就返回空字节，由 `prepare_media` 记成「未读取到」。

    不在这里抛异常：一个附件读不出来，其他附件和文字描述仍然该被分析。
    """
    if not path:
        return b""
    try:
        return pathlib.Path(str(path)).read_bytes()
    except OSError as exc:
        logger.warning("附件读取失败 | %s | %s", path, exc)
        return b""


__all__ = [
    "MAX_FOLLOWUP_ROUND",
    "MAX_SPECIALISTS_PER_ROUND",
    "dispatch",
    "emergency_response",
    "finalize",
    "followup_ask",
    "get_main_agent",
    "get_specialist_adapter",
    "input_analysis",
    "input_guardrail",
    "multimodal_analysis",
    "no_specialty",
    "node_span",
    "output_guardrail",
    "reset_nodes",
    "result_fusion",
    "risk_review",
    "risk_screening",
    "specialty_analysis",
    "symptom_extraction",
]
