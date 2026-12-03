"""P1-B4：无图病例的「脑补图片」幻觉——代码层确定性拦截。

问题（已取证，20 例无图实测 18 例命中）
--------------------------------------
纯文字病例（本轮无任何附件）下，专科 Agent 会把**不存在的图片**写进
`uncertainties` 字段。实测原文（皮肤科，样本 9091）：

    uncertainties: ["图片不清晰，无法看清红疹边界，需要重新拍摄"]
    uncertainties: ["图片不清晰，无法看清皮损边界。请上传一张高清的局部照片以便进一步分析。…"]

这条内容随后被 `specialist_block()` 渲染成「不确定因素」喂给融合节点，
又被 `_fallback_fusion()` 的 `missing.extend(raw["suggested_info"])` 直通，
最终以「四、可能需要进一步关注的问题」呈现给用户——即用户看到系统在
要求他上传一张**他从未上传过、也不需要上传**的照片。

为什么在代码层修（而不是提示词层）
----------------------------------
本轮已穷尽提示词/契约层的四种改法，**模型输出逐字不变**：

    ① blocks.py 空附件分支改成显式禁令（含"严禁提及图片"）
    ② final_answer 模板新增附件情况段 + 硬约束
    ③ 三个专科模板各加一段"严禁写图片不清晰"
    ④ SpecialistResult.uncertainties / suggested_info 的 schema description
       改成白名单式硬指令（"出现即为错误输出"）

四次的输出分别是：
    ["图片不清晰，无法看清皮损边界。请上传一张高清的局部照片…"]
    ["图片不清晰、无法看清红疹边界，需要重新拍摄"]
    ["图片不清晰、无法看清红疹边界，需要重新拍摄"]
    ["图片不清晰,无法看清皮肤边界", "需要重新拍摄"]

后三次**逐字相同**。结论：7B 对「uncertainties → 图片不清晰」已形成
稳定映射，提示词层没有杠杆。因此改为**确定性过滤**——不依赖模型服从。

拦截点选在哪、为什么
--------------------
选 `specialty_analysis` 节点出口（每个专科结果进入图的唯一入口）。
一处守住四个下游消费方：

    specialist_results ─┬─→ 落库（前端专科卡片可见）
                        ├─→ specialist_block() → fusion 节点 → fused.concerns
                        ├─→ _fallback_fusion() → missing_info
                        └─→ _fusion_block() → finalize 节点

只在**本轮确实没有图片/报告**时生效：真收到图片时，"看不清"是合法观察，
必须原样保留（否则会把真实的读图结论误删）。
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

#: 命中任意一个即认为该条内容在谈论图像。
#:
#: 收得比较宽是有意的：这些词在**无附件**的语境下没有任何合法用法，
#: 因此不会误伤——例如「视力模糊」属于症状主诉，由 `_SYMPTOM_CONTEXT_WORDS`
#: 单独豁免（见 `looks_like_image_hallucination`）。
_IMAGE_WORDS: tuple[str, ...] = (
    "图片",
    "照片",
    "影像",
    "图像",
    "拍片",
    "拍摄",
    "拍张",
    "上传",
    "重新发送",
    "重新拍",
    "看不清",
    "不清晰",
    "清晰度",
    "视野受限",
)

#: 「模糊」单独处理：它既可能是图像描述（"照片模糊"），
#: 也可能是症状描述（"视力模糊"）。只有与图像词同现时才判为幻觉。
_AMBIGUOUS_WORD = "模糊"

#: 出现这些词说明是在描述**症状**而非抱怨图片质量。
#: 注意：这里只做"是否与图像词同现"的辅助判断，不单独决定放行。
_SYMPTOM_CONTEXT_WORDS: tuple[str, ...] = (
    "视力",
    "眼睛",
    "视物",
    "眼底",
    "视野",
)

#: 需要清洗的字段。都是专科结果里**会流向用户**的自由文本列表。
#: 不含 possible_directions（疾病方向不该出现图片词，一旦出现也是幻觉，
#: 但删掉会让整条方向消失，风险更大——留给后续单独评估）。
_SCRUB_FIELDS: tuple[str, ...] = (
    "uncertainties",
    "suggested_info",
    "symptoms_summary",
    "supporting_symptoms",
)

#: 这些字段是**医嘱类**字段：其中的「拍片」「核磁」「CT」指的是**正规影像检查**，
#: 在无图语境下完全合法（实测 4288：`一般需要拍片、核磁共振等明确诊断`，
#: 这是 X 线检查建议，被误判成索图）。
#:
#: P1-E1（2026-10-02，用户裁决①）：**按字段语义区分豁免**——
#: `care_advice` / `suggested_exams` 等医嘱字段允许"拍片/做核磁"，
#: 只在"输入附件/不确定性"相关字段里拦索图行为。
_MEDICAL_ORDER_FIELDS: frozenset[str] = frozenset(
    {"care_advice", "suggested_exams", "exams", "directions", "possible_directions"}
)

#: 仅在**医嘱类字段**里被豁免的影像检查词。它们在这些字段里指检查项目，不是索图。
#: ⚠ 只在 `_MEDICAL_ORDER_FIELDS` 中出现时才豁免；出现在 `uncertainties` 等字段里
#: 仍然是幻觉（"请拍张照片发我"）。
#:
#: 注意：本表**只用于文档与单测参照**，实际豁免由 `looks_like_image_hallucination`
#: 的"医嘱字段只拦 `_ORDER_FIELD_ASK_WORDS`"这条白名单逻辑实现（更不易漏词）。
_IMAGING_EXAM_WORDS: tuple[str, ...] = (
    "拍片",
    "拍片子",
    "核磁",
    "磁共振",
    "CT",
    "X线",
    "X 线",
    "超声",
    "B超",
)

#: 医嘱字段里**仍然**要拦的索图措辞（"拍片"是检查，但"拍张照片给我"不是）。
_ORDER_FIELD_ASK_WORDS: tuple[str, ...] = (
    "上传",
    "照片",
    "图片",
    "重新拍",
    "重新发送",
    "发个",
    "看不清",
    "不清晰",
    "清晰度",
)

#: 整条内容全部由这些"空壳"构成时，删掉后无需补任何东西。
_EMPTY_SHELL = re.compile(r"^[\s，。、；：,.;:—\-]*$")


def has_media(media: Sequence[Mapping[str, Any]] | None) -> bool:
    """本轮是否真的收到了图片或报告。

    只认 `image` / `report` 两类；其余 kind 既不算图像也不算报告。
    """
    for item in media or []:
        kind = str((item or {}).get("kind") or "")
        if kind in {"image", "report"}:
            return True
    return False


def looks_like_image_hallucination(text: str, *, field: str = "") -> bool:
    """这条文本是否在谈论一个不存在的图片。

    判据（按顺序）：
      1. 空 / 纯标点 → 不算（由调用方按普通空值处理）
      2. **医嘱字段**（见 `_MEDICAL_ORDER_FIELDS`）：
         只拦 `_ORDER_FIELD_ASK_WORDS`（上传/照片/图片/看不清…），
         「拍片/核磁/CT」这类**检查项**放行 —— 见 `_IMAGING_EXAM_WORDS`。
      3. 其他字段：命中 `_IMAGE_WORDS` 任一 → 是幻觉
      4. 只含「模糊」：
         - 与症状词（视力/眼睛/…）同现 → **不是**（例如「视力模糊」）
         - 否则 → 是（例如「照片模糊」在无图时必然捏造）

    Args:
        field: 该文本来自哪个字段。空串表示"未知字段"，按非医嘱处理（从严）。
    """
    if not text or _EMPTY_SHELL.match(text):
        return False

    if field in _MEDICAL_ORDER_FIELDS:
        # 医嘱字段：先看有没有真正的索图措辞（"拍片"不在其中，故被放行）。
        return any(w in text for w in _ORDER_FIELD_ASK_WORDS)

    if any(word in text for word in _IMAGE_WORDS):
        return True

    if _AMBIGUOUS_WORD in text:
        # "视力模糊" 是症状；没有症状词兜着时，"模糊"只能指图像质量。
        if any(ctx in text for ctx in _SYMPTOM_CONTEXT_WORDS):
            return False
        return True

    return False


def scrub_text(text: Any, *, field: str = "") -> str | None:
    """清洗单条文本。返回 None 表示整条应被丢弃。"""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    if looks_like_image_hallucination(stripped, field=field):
        return None
    return stripped


def scrub_list(values: Any, *, field: str = "") -> list[str]:
    """清洗字符串列表：逐条过滤，保持原顺序并去重。"""
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, Iterable) or isinstance(values, Mapping):
        return []
    out: list[str] = []
    for item in values:
        cleaned = scrub_text(item, field=field)
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def scrub_specialist_result(
    result: Mapping[str, Any],
    *,
    has_media: bool = False,
) -> dict[str, Any]:
    """清洗一份专科结果（第 64 节的 `SpecialistResult.model_dump()`）。

    本轮**有**图片/报告时原样返回——"看不清"是真的观察，不能删。

    `has_media` 由调用方（`specialty_analysis` 节点）从 Send 载荷取得：
    该节点只拿载荷、看不到整张 state，所以"有没有附件"必须随载荷传进来。

    返回新 dict，不修改入参。
    """
    if has_media:
        return dict(result)

    cleaned = dict(result)
    removed: list[str] = []
    for field in _SCRUB_FIELDS:
        if field not in cleaned:
            continue
        before = cleaned.get(field)
        after = scrub_list(before, field=field)
        if isinstance(before, str):
            # 标量字段（symptoms_summary）清洗后为空时置空串，
            # 保持类型稳定——下游按 str 读它。
            cleaned[field] = after[0] if after else ""
        else:
            cleaned[field] = after
        # 记录被删掉的条目，便于 Trace/日志里如实体现"这里拦了东西"
        if isinstance(before, list):
            for item in before:
                if isinstance(item, str) and item.strip() and item.strip() not in after:
                    removed.append(item.strip())

    if removed:
        # 只在 Trace/日志里可见，不进入任何模型的提示词、也不落库展示字段。
        cleaned["_b4_scrubbed"] = removed
    return cleaned


# ---------------------------------------------------------------------------
# finalize 自由文本里的同类幻觉（2026-10-02 全量回归发现的漏网，样本 11313）
# ---------------------------------------------------------------------------
#
# 实测：11313 皮肤科 `uncertainties=[]`、`suggested_info=[]` **都是干净的**，
# 但用户可见的第五节出现 `需要上传图片帮助分析一下！`。
#
# ⇒ 幻觉不在专科字段，而在 **finalize 节点自己生成的自由文本**。
# 上一轮的守卫只插在 `specialty_analysis` 出口，**覆盖不到 finalize**。
#
# 这里把同一套判据套到 finalize 的五个自由文本字段上。仍然**只在无图时生效**：
# 真收到图片时"看不清"是合法观察。
#
# ⚠ 按字段豁免：`care_advice` / `suggested_exams` 是医嘱字段，
#   「拍片」在那里指 X 线检查（实测 4288），必须放行。见 `_MEDICAL_ORDER_FIELDS`。

#: finalize 产出的、会直接呈现给用户的自由文本字段。
_FINAL_TEXT_FIELDS: tuple[str, ...] = (
    "concerns",
    "missing_info",
    "suggested_exams",
    "analysis_direction",
    "care_advice",
    "risk_notice",
    "symptom_summary",
)


def scrub_final_text_fields(
    sections: Mapping[str, Any],
    *,
    has_media: bool = False,
) -> dict[str, Any]:
    """清洗 finalize 产出的自由文本字段（11313 漏网的根除）。

    入参是 `graph/answer.py::render_sections()` 的产物（或它的 dict 形状）。
    本轮**有**图片/报告时原样返回。

    返回新 dict，不修改入参。被删条目记入 `_e1_scrubbed`，只在 Trace/日志可见。
    """
    if has_media:
        return dict(sections)

    cleaned = dict(sections)
    removed: list[str] = []
    for field in _FINAL_TEXT_FIELDS:
        if field not in cleaned:
            continue
        before = cleaned.get(field)
        if isinstance(before, str):
            after = scrub_text(before, field=field)
            cleaned[field] = after or ""
            if before.strip() and not after:
                removed.append(before.strip())
        elif isinstance(before, list):
            after = scrub_list(before, field=field)
            cleaned[field] = after
            for item in before:
                if isinstance(item, str) and item.strip() and item.strip() not in after:
                    removed.append(item.strip())
        # 其他类型（如 specialty_analysis 的 list[dict]）不动

    if removed:
        cleaned["_e1_scrubbed"] = removed
    return cleaned


# ---------------------------------------------------------------------------
# 追问问题里的「索图」幻觉（2026-10-02 全量回归发现）
# ---------------------------------------------------------------------------
#
# 全量 20 例回归实测：**18 例命中图像词里有 12 例根本不是幻觉**，而是三类不同的东西：
#
#   ① 10 例：追问阶段代码层拼的尾句「您可以直接用文字回答，也可以补充照片或检查报告。」
#      —— `nodes.py::_render_followup_reply` 写死的，与模型无关。
#      这句话是**邀请**不是**索要**（"可以"不是"需要"），措辞本身合理。
#   ②  3 例：急诊模板「出现意识模糊或呼吸困难」——「模糊」是症状词，正确用法。
#   ③  2 例：完整链路里模型真的编了「需要上传图片帮助分析」（11313）
#             与误把「拍片」当检查的「一般需要拍片、核磁共振等明确诊断」（4288）。
#
# 另有 1 例（13635）追问问题里模型写「有没有图片可以看看」。
#
# ⇒ 真正需要代码层拦的只有「问题文本里的索图」。急诊模板与代码尾句不动。

#: 追问问题里出现这些即视为「在向用户索要图片」。
_ASK_FOR_IMAGE: tuple[str, ...] = (
    "图片",
    "照片",
    "影像",
    "图像",
    "拍个照",
    "拍张",
    "上传",
    "发个",
    "重新拍",
    "补充照片",
)

#: 出现这些词说明「图片」只是句子里顺带一提（例如「报告或图片」），不算索要。
_ASK_NEGATIVE: tuple[str, ...] = ()


def is_ask_for_image_question(text: str) -> bool:
    """这个追问问句是否在向用户索要图片。

    纯函数。只用在**追问问题**上——不要用在急诊模板或代码拼的尾句上，
    那两处「模糊」「照片」都是合法用法（见本模块顶部说明）。
    """
    if not text:
        return False
    return any(w in text for w in _ASK_FOR_IMAGE)


def scrub_followup_questions(questions: Sequence[str]) -> tuple[list[str], list[str]]:
    """过滤追问问题里的索图条目。

    返回 `(保留的问题, 被删的问题)`。

    全删时**不返回空列表给调用方自己处理**——若一个问题都不剩，
    追问就没有意义了，调用方应当据此结束追问而不是发一条空消息。
    这个判断留给调用方（`nodes.py::followup`），因为它还知道 `missing_fields`。
    """
    kept: list[str] = []
    dropped: list[str] = []
    for q in questions or []:
        text = str(q or "").strip()
        if not text:
            continue
        if is_ask_for_image_question(text):
            dropped.append(text)
        elif text not in kept:
            kept.append(text)
    return kept, dropped


# ---------------------------------------------------------------------------
# 跨科窜入：只标记，不删改（2026-10-02，用户裁决②）
# ---------------------------------------------------------------------------
#
# 历史观测：第八段「风险提示」曾写出「眼科」，而该例是**骨科**主诉。
# 现有防线 `agent._filter_suggested_exams()` 只作用于 `suggested_exams`（第六节），
# `risk_notice` / `care_advice` **完全不设防**。
#
# ⚠ 但**本轮 20 例未复现**该现象 ⇒ 没有真实发生率数据。
# 生硬切词会破坏正常转诊话术（例如「如症状加重请到眼科急诊」本身是正确的分诊建议，
# 因为眼科本来就可能是转诊目标）。故第一版**只标记不删改**，与 B2 的
# `needs_review` 同族思路：先观测一版，拿到发生率再决定是否升级为删除。

#: 科室中文名 → 标准 key。用于判断"提到了哪个科"。
_SPECIALTY_NAMES: dict[str, str] = {
    "皮肤科": "dermatology",
    "骨科": "orthopedics",
    "眼科": "ent_eye",
    "耳鼻喉科": "ent_eye",
    "耳鼻咽喉科": "ent_eye",
    "五官科": "ent_eye",
}


def find_cross_specialty_mentions(
    text: str,
    allowed_keys: Sequence[str],
) -> list[str]:
    """找出文本里提到、但**不在本轮实际调用专科**里的科室名。

    纯函数、只读。返回命中的科室中文名列表（保序去重）。

    ⚠ 调用方**默认只应标记**，不要据此删改正文 —— 见本模块说明。
    """
    if not text:
        return []
    allowed = {str(k) for k in allowed_keys or []}
    hits: list[str] = []
    for name, key in _SPECIALTY_NAMES.items():
        if name in text and key not in allowed and name not in hits:
            hits.append(name)
    return hits


def mark_cross_specialty(
    sections: Mapping[str, Any],
    *,
    allowed_keys: Sequence[str],
) -> dict[str, Any]:
    """扫描 finalize 的自由文本字段，**只记录**跨科提及，不改动任何内容。

    返回**新的 dict**，内容与入参逐字段相同，仅在发现跨科时附加
    `_e1_cross_specialty`（`{字段名: [科室名, ...]}`）。
    调用方据此写 Trace 与日志。
    """
    found: dict[str, list[str]] = {}
    for field in ("risk_notice", "care_advice", "analysis_direction"):
        value = sections.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        hits = find_cross_specialty_mentions(value, allowed_keys)
        if hits:
            found[field] = hits

    out = dict(sections)
    if found:
        out["_e1_cross_specialty"] = found
    return out


# ---------------------------------------------------------------------------
# 兜底融合的**字段职责去重**（2026-10-02 端到端实测，样本 9091）
# ---------------------------------------------------------------------------
#
# 实测形态：融合模型成功返回后，`analysis_direction` 是一整段**汇总文本**，
# 里面带着「[皮肤科]建议补充信息：…」这样从专科结果搬过来的前缀；而
# `concerns` / `missing_info` 又是各自独立的自由文本。finalize 的兜底分支
# 把它们原样抄进「二、四、五、七」四节，同一句话在 628 字正文里出现三遍。
#
# 这不是提示词能管的：三处内容**分属不同字段**，模型每一步都"照做了"，
# 是**字段职责重叠**。所以在这里做确定性去重——按节优先级保留：
#
#     二（分析方向）> 四（关注的问题）> 五（补充信息）> 七（就医建议）
#
# 第七节**不参与去重**：它是用户最关心的"要不要去医院"，宁可重复也不留空。
_DIRECTION_PRIORITY: tuple[str, ...] = ("analysis_direction", "concerns", "missing_info")


def _normalize_for_dedup(text: str) -> str:
    """去重比较用的归一化：压掉空白与标点差异。

    只用于**比较**，不改变落库/展示的原文——保留原始标点，用户看到的更自然。
    """
    return re.sub(r"[\s，。、；：,.;:！？!?—\-]+", "", text or "")


def dedup_direction_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    """按节优先级去掉跨字段重复的条目。

    入参是 `{"analysis_direction": str|list, "concerns": [...], "missing_info": [...]}`。
    返回同名字段的新 dict；未提供的字段原样带回。

    规则（保守，宁可少删不误删）：
      1. 只做**整条相等**或**整条被已保留内容包含**的删除；
      2. `analysis_direction` 是标量，只参与"已保留"集合，本身永不被删；
      3. 短条目（归一化后 < 6 字）不参与包含判定，避免「建议就医」这种
         通用短语把后面的具体建议全吃掉。
    """
    kept: list[str] = []
    out: dict[str, Any] = dict(fields)

    for name in _DIRECTION_PRIORITY:
        if name not in fields:
            continue
        value = fields.get(name)
        is_scalar = isinstance(value, str)

        if is_scalar:
            text = str(value or "").strip()
            if text:
                kept.append(_normalize_for_dedup(text))
            continue

        if not isinstance(value, Iterable) or isinstance(value, Mapping):
            continue

        survivors: list[str] = []
        for item in value:
            text = str(item or "").strip()
            if not text:
                continue
            norm = _normalize_for_dedup(text)
            if norm and len(norm) >= 6 and any(norm in k or k in norm for k in kept if k):
                continue  # 已在更高优先级的段落里出现过
            survivors.append(text)
            if norm:
                kept.append(norm)
        out[name] = survivors

    return out
