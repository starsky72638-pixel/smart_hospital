"""节点「思考过程」摘要 —— 前端思考链展开区的真实内容（第 47 节）。

⚠ 两条铁律
==========

1. 只搬**已经交付给用户的结构化产物**，不新暴露内部推理
----------------------------------------------------
第 46 节明令「不建议直接向用户暴露完整的 Chain of Thought」。
本模块的字面边界是**换位置**，不是**加信息**：

    ✅ 允许：抽到的症状字段、命中的危险信号与等级、图像客观观察、
       被选中的专科与主 Agent 的分诊依据、专科给出的可能性方向。
       —— 这些原本就随最终答复交付给用户，只是原先只出现在结尾。
    ❌ 禁止：模型的自由推理文本、提示词中间产物、被丢弃的候选、
       「模型是怎么一步步想的」这类过程性内容。

    特别注意：风险节点的 `RiskAssessment.rationale` **不进摘要**。
    它是喂给下游模型的「判断依据」，从未面向用户；把它搬上来才是
    真正越过了第 46 节那条线。

    同类还有 `FusionResult.conflicts`：它只被 `agents/main_agent/agent.py`
    的 `_fusion_block()` 拼进**下游模型的上下文**，九段式交付物里根本没有
    它的位置（`answer.render_sections()` 的返回键里没有 conflicts）。
    2026-10-03 手风琴验证时它一度被搬进摘要并冠以「结论分歧」，实际内容
    是一句被拼坏的「建议补充信息：…。「可能方向包括:…」——正是本条要拦的。

2. 不编造
--------
每一行都必须来自调用方**真实传入的字段值**。拿不到值就少输出一行，
**绝不**填占位符、示例文案或「（略）」。本项目已查实「示例值照抄」
是最顽固的失败模式（`backend/app/prompts/risk_analysis.md:47` 那一次），
前端展示层再犯一次就白治了。

    ⚠ 这一条对**模型生成**的字段要用 `answer.is_placeholder_text` 主动筛，
    不能只靠「值为空就不输出」。实测（2026-10-03 真实链路）：五官科把
    `prompts/specialist/ent_eye.md:81` 的 JSON 示例原文
    `"possible_directions": ["可能涉及的疾病方向"]` 逐字抄成了值，
    于是摘要显示「可能性方向：可能涉及的方向」——一句空话，但**它不是空值**。
    最终答复层早已拦住这类（`answer._clean_list_values` / `_trim`），
    摘要必须复用**同一个**判定函数，否则「答复干净、界面还脏」。

⚠ 长度上限
---------
摘要会逐字进 SSE 帧并在浏览器里渲染。7B 偶有超长输出（一屏
「可能性方向」），所以每个值都截断、每个列表都限量、整段再兜一刀。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from app.graph.answer import is_placeholder_text, risk_badge

#: 单个值的最大长度（字符）。
MAX_VALUE_CHARS = 120
#: 列表最多展示几项，超出用「等 N 项」收口。
MAX_ITEMS = 3
#: 整段摘要上限（字符）。SSE 每帧都带着它，不能失控。
MAX_DIGEST_CHARS = 400


def _clip(text: Any, limit: int = MAX_VALUE_CHARS) -> str:
    """压缩空白并截断。空值一律返回空串，调用方据此跳过整行。"""
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 1].rstrip() + "…"


def _join(values: Iterable[Any] | None, limit: int = MAX_ITEMS) -> str:
    """把一组短文本拼成顿号串，超出限量时明示总项数。"""
    items = [item for item in (_clip(value) for value in values or []) if item]
    if not items:
        return ""
    if len(items) > limit:
        return "、".join(items[:limit]) + f" 等 {len(items)} 项"
    return "、".join(items)


def _drop_placeholders(values: Iterable[Any] | None) -> list[str]:
    """剔掉「模型照抄提示词示例」的占位语 —— 与 `answer.py` **同一口径**。

    为什么复用而不是另写一份正则：`answer._PLACEHOLDER_LEAKS` 是踩坑攒出来的
    （`可能涉及的方向`、`该专科给出的可能方向`、`概括用户主诉`…），两份清单
    迟早分叉，届时又会出现「答复干净、界面还脏」。
    """
    return [str(v) for v in (values or []) if not is_placeholder_text(str(v))]


def _real(values: Iterable[Any] | None, limit: int = MAX_ITEMS) -> str:
    """`_join` + 占位语过滤：**模型生成的**列表字段走这条。

    与 `_join` 的分工：代码侧常量（专科名、规则层信号、信息缺口字段名）
    走 `_join`，不做占位语判定——那些值不可能来自模型照抄，过滤只会带来
    「把真实结论当噪声删掉」的误伤风险。
    """
    return _join(_drop_placeholders(values), limit)


def _getter(obj: Any):
    """同时兼容 pydantic 模型与 dict 的取值器。

    节点在两种形态之间来回切换（有的拿到模型对象，有的已经是
    `model_dump()` 之后的 dict），统一在这里抹平，避免每个摘要函数
    各写一遍 `isinstance` 分支。
    """
    if obj is None:
        return lambda name: ""
    if isinstance(obj, Mapping):
        return lambda name: obj.get(name) or ""
    return lambda name: getattr(obj, name, "") or ""


def _render(lines: Sequence[tuple[str, str]]) -> str:
    """`[(标签, 值)]` → 多行摘要；空值行整体丢弃。"""
    body = [f"{label}：{value}" for label, value in lines if value]
    if not body:
        return ""
    return "\n".join(body)[:MAX_DIGEST_CHARS]


#: 描述性字段里等价于「没有这条信息」的取值。
#:
#: ⚠ 只用于**症状**这类描述性字段（`_describe`）。
#: 风险节点的「规则层命中信号：无」是**结论**，必须照原样输出，
#: 所以那里走的是普通 `_clip`，不经过这个集合——两件事不能混。
_NO_INFO_VALUES = frozenset(
    {
        "无",
        "没有",
        "暂无",
        "未提供",
        "未提及",
        "不详",
        "未知",
        "不明确",
        "无明显异常",
        "none",
        "n/a",
        "na",
        "-",
        "—",
        "/",
    }
)


def _describe(value: Any, limit: int = MAX_VALUE_CHARS) -> str:
    """描述性字段取值：空白、「无 / 未提供」这类无信息值、占位语都返回空串。

    实测（2026-10-03）模型会给 `time_pattern` 直接填「无」。照原样输出会得到
    「时间特点：无」——它占了一行却什么都没说，正是本模块要避免的空壳感。
    """
    text = _clip(value, limit)
    if not text or text.lower() in _NO_INFO_VALUES:
        return ""
    return "" if is_placeholder_text(text) else text


# ---------------------------------------------------------------------------
# 各阶段的摘要构造
# ---------------------------------------------------------------------------


def media_digest(observations: Sequence[Any] | None, summary: str = "") -> str:
    """视觉模型对图片 / 报告的客观观察（第 44 节）。

    这是需求里「展示视觉模型对图像的观察描述」的落点，值取自
    `MediaObservation.observation` —— 与最终答复里用的是同一份文本。
    """
    lines: list[tuple[str, str]] = []
    counters = {"image": 0, "report": 0}
    for obs in observations or []:
        get = _getter(obs)
        text = _clip(get("observation"))
        if not text or is_placeholder_text(text):
            continue
        kind = "report" if str(get("kind")) == "report" else "image"
        counters[kind] += 1
        label = f"{'报告' if kind == 'report' else '图'} {counters[kind]}"
        quality = _clip(get("quality"))
        if quality:
            text = f"{text}（清晰度：{quality}）"
        lines.append((label, text))
    if not lines:
        # 没能逐项给出观察时不编造，退回汇总文本；再空就整步无摘要。
        summary_text = _clip(summary)
        if summary_text and not is_placeholder_text(summary_text):
            lines.append(("观察小结", summary_text))
    return _render(lines)


def symptom_digest(symptom: Any) -> str:
    """抽取到的结构化症状字段（第 14.3 节）。

    字段与 `SymptomProfile` 一一对应，不是另起一套说法。
    """
    get = _getter(symptom)
    # 描述性字段走 `_describe`：「无 / 未提供」这类值不留行，免得摘要是空壳；
    # 列表字段走 `_real`：把「示例值照抄」挡掉（与最终答复同一口径）。
    return _render(
        [
            ("发病部位", _describe(get("body_part"))),
            ("主要症状", _real(get("symptoms"))),
            ("持续时间", _describe(get("duration"))),
            ("严重程度", _describe(get("severity"))),
            ("变化趋势", _describe(get("trend"))),
            ("时间特点", _describe(get("time_pattern"))),
            ("诱发因素", _real(get("triggers"))),
            ("缓解因素", _real(get("relievers"))),
            ("伴随症状", _real(get("accompanying"))),
        ]
    )


def risk_digest(
    *,
    final_level: int,
    model_level: int | None = None,
    rule_level: int | None = None,
    rule_signals: Sequence[str] | None = None,
    model_signals: Sequence[str] | None = None,
    needs_review: bool = False,
) -> str:
    """风险判级与依据（第 40、41 节）。

    给出的是可核对的**结构化**结论：合并后的等级、模型与规则两侧的原始判级、
    两侧各自命中的信号。刻意**不含** `rationale` 自由文本（见模块头部第 1 条）。

    ⚠ 规则层信号与模型信号**分开列**，不合成一行
    -------------------------------------------
    实测（2026-10-03 手风琴验证）出现过「最终 Level 0、但 `merged.signals`
    非空」的组合：模型在 `signals` 里写了一条规则层并不认得的「视力突然改变」。
    若把它们合成一行写成「命中危险信号：视力突然改变」，看起来就像**规则层
    命中了却没升等级**——那是自相矛盾的陈述。分开列则如实说明：
    规则层没命中，是模型自己提了一条。
    """
    lines: list[tuple[str, str]] = [
        ("风险等级", f"Level {int(final_level)}（{risk_badge(int(final_level))}）"),
    ]
    if model_level is not None and rule_level is not None:
        lines.append(
            (
                "两侧判级",
                f"模型初筛 Level {int(model_level)} / 规则层 Level {int(rule_level)}",
            )
        )
    # 规则层是独立证据（第 41 节的规则安检），它的「无」是有信息量的结论，
    # 所以始终显式输出；且它是**代码常量**（危险信号表），不走占位语过滤——
    # 万一被过滤成「无」就是一句假话。
    lines.append(("规则层命中信号", _join(rule_signals) or "无"))
    if model_level is not None:
        # 模型侧是自由文本，走 `_real`：`risk_review.md:41` 的 JSON 示例尾句
        # （「复核后确认的危险信号，没有则空数组」）与 `risk_analysis.md:11`
        # 记录的 6929 整句照抄，都是靠这条兜底。
        lines.append(("模型提示信号", _real(model_signals) or "无"))
    if needs_review:
        lines.append(("待复核", "等级缺少规则层印证"))
    return _render(lines)


def emergency_digest(signals: Sequence[str] | None) -> str:
    """急症短路时命中的危险信号（第 15、41 节）。"""
    return _render([("命中危险信号", _join(signals))])


def followup_digest(
    questions: Sequence[str] | None,
    missing_fields: Sequence[str] | None = None,
) -> str:
    """追问的临床考量（第 12 节）。

    `missing_fields` 是代码侧 `routing.missing_core_fields()` 的真实输出，
    说明「为什么还要问一轮」；`questions` 是本轮实际要问的话。
    """
    return _render(
        [
            ("信息缺口", _join(missing_fields, 4)),
            ("本轮追问", _real(questions, 3)),
        ]
    )


def dispatch_digest(
    selected: Sequence[str] | None,
    reasons: Mapping[str, str] | None = None,
    unmatched_reason: str = "",
) -> str:
    """专科分诊决策（第 16 节）。

    `selected` 是**派发后的 Agent key**（例如 `ent_eye`），这里翻回中文名
    再展示——用户在界面上看到的专科名与专科步骤上的 `detail` 保持一致。
    `reasons` 是主 Agent 给每个专科的一行「为什么派给你」，
    它会随 `SpecialistRequest.main_agent_hypothesis` 一起交给专科 Agent，
    属于分诊结论本身。
    """
    from app.config.agent_config import get_specialty

    keys = list(selected or [])
    names = []
    for key in keys:
        spec = get_specialty(key)
        names.append(spec.name if spec else str(key))

    lines: list[tuple[str, str]] = []
    if names:
        lines.append(("已推荐专科", _join(names, 4)))
        for key, name in zip(keys, names):
            reason = _clip((reasons or {}).get(key, ""), 100)
            # 分诊依据是主 Agent 写的自由文本，过一遍占位语判定
            # （`fusion.md` 里的「概括用户主诉」这类任务描述曾被照抄）。
            if reason and not is_placeholder_text(reason):
                lines.append((f"{name} 分诊依据", reason))
    elif unmatched_reason and not is_placeholder_text(unmatched_reason):
        lines.append(("未匹配原因", _clip(unmatched_reason)))
    return _render(lines)


def specialty_digest(result: Any) -> str:
    """专科 Agent 的结论要点（第 29 节）。

    ⚠ `uncertainties` 只取前 2 条：本项目已查实它是「无图脑补」的源头
    （`media_hallucination_guard` 模块文档），展示时不宜铺开。

    ⚠ 这里**每个字段都是模型生成的自由文本**，全部走 `_real`/`_describe`。
    实测（2026-10-03）`possible_directions` 曾被抄成 `["可能涉及的疾病方向"]`
    （`ent_eye.md:81` 的示例原文），`suggested_exams` 还混进过一个自造 token。
    注：后者（形如 `mathexam:dermoscopy`）**不是**占位语，过滤不掉——
    见 `docs`/本轮汇报：已确认为模型自身幻觉（代码库、rag-raw、Milvus
    6 个 collection 全字段探测均 0 命中）。
    """
    get = _getter(result)
    return _render(
        [
            ("症状归纳", _describe(get("symptoms_summary"), 150)),
            ("可能性方向", _real(get("possible_directions"), 3)),
            ("支持依据", _real(get("supporting_symptoms"), 3)),
            ("不确定因素", _real(get("uncertainties"), 2)),
            ("建议检查", _real(get("suggested_exams"), 3)),
        ]
    )


def fusion_digest(
    *,
    sections: Sequence[str] | None = None,
    unavailable: Sequence[str] | None = None,
    risk_level: int | None = None,
) -> str:
    """融合结果概况（第 37、38 节）。

    给出「哪几个专科的意见被纳入、哪几个没拿到、最终等级」——
    这正是演示时想说明的「多专科协同」。专科名已经是中文（`specialty_name`）。

    ⚠ 为什么这里**没有** `conflicts`
    -------------------------------
    它是 `_fusion_block()`（`agents/main_agent/agent.py:1203`）拼给**下游模型**
    的上下文，九段式交付物里没有这个字段（`answer.render_sections()` 的返回键
    里没有 conflicts，前端也没有消费点）。把它搬进摘要属于「新暴露从未面向
    用户的中间产物」，与模块头部第 1 条（`rationale` 同理）冲突。
    2026-10-03 手风琴验证曾短暂展示过它，内容是被拼坏的
    「建议补充信息：…。「可能方向包括:…」，冠以「结论分歧」只会误导。
    """
    lines: list[tuple[str, str]] = [("纳入专科", _join(sections, 4))]
    if unavailable:
        lines.append(("未取得意见", _join(unavailable, 4)))
    if risk_level is not None:
        lines.append(("融合后等级", f"Level {int(risk_level)}"))
    return _render(lines)


__all__ = [
    "MAX_DIGEST_CHARS",
    "MAX_ITEMS",
    "MAX_VALUE_CHARS",
    "dispatch_digest",
    "emergency_digest",
    "followup_digest",
    "fusion_digest",
    "media_digest",
    "risk_digest",
    "specialty_digest",
    "symptom_digest",
]
