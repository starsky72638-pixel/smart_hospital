"""装配层 D-2 / D-3 / D-4 / D-5 / D-6 / D-7 的回归测试（2026-10-03）。

**输入全部取自真实落库值**（`_probe_d2_db.py` 直查 07:00:14 那条
`analysis_results`），不是我构造的简化值 —— 上一轮的教训：用简化值复算会
恰好绕过出问题的分支，于是"复算通过"给出错误的安全感。

| 编号 | 现象 | 根因层 |
|---|---|---|
| D-2 | 检查项被灌进「五、建议补充的信息」，**第六节整节消失**（编号四→五→七） | 融合模型字段串味 + `render_sections` 唯独第六节没有兜底 |
| D-3 | 同一份答复里两份「风险提示」互相矛盾 | 与 D-4 同源（模型自造的小标题） |
| D-4 | 契约外的 `###`/`####` 标题被写进字段值 | 模型把自造小标题写进 `care_advice` |
| D-5 | 填表说明被当内容抄（`需要补充的信息（例如症状的时长）`） | 提示词示例被照抄 |
| D-6 | 第一节正文带裸 `#`（前端渲染成一级标题） | 同上 |
| D-7 | 第二节退化成一个词 `- 湿疹` | 模型输出退化 |
"""

from __future__ import annotations

from app.graph.answer import (
    _SECTION_TITLES,
    _clean_list_values,
    _clean_text,
    _drop_misplaced_exams,
    _is_placeholder_text,
    _strip_structural_headings,
    _strip_topic_tags,
    _with_direction_lead,
    render_markdown,
    render_sections,
)
from app.schemas.agent_io import FinalAnswer, FusionResult


def _headings(markdown: str) -> list[str]:
    """markdown 里所有三级标题（**含编号**），按出现顺序。"""
    return [line[4:].strip() for line in markdown.split("\n") if line.startswith("### ")]


def _heading_present(markdown: str, name: str) -> bool:
    """该节标题是否存在（**忽略编号**）。

    编号由 `render_markdown` 按实际段序动态分配，空段省略会让后续编号前移，
    写死编号的断言会随之脆断，而用例真正要保证的是「这一节在 / 不在」。
    """
    return any(head.endswith(name) for head in _headings(markdown))


def _heading_count(markdown: str, name: str) -> int:
    """该节标题出现次数（**忽略编号**）。"""
    return sum(1 for head in _headings(markdown) if head.endswith(name))

# ---------------------------------------------------------------------------
# 真实落库值（07:00:14 · aca7177c4a0c4264ac8ca718778582b7），逐字不改
# ---------------------------------------------------------------------------
RAW_SYMPTOM_SUMMARY = "# 大腿内侧发红瘙痒，持续一两个月了"
RAW_ANALYSIS_DIRECTION = "- 湿疹"
RAW_CONCERNS = ["需要补充的信息（例如症状的时长）"]
RAW_CARE_ADVICE = (
    "### 医院科室及看医生的紧急程度：\n"
    "- 可先到医院就诊评估，必要时进一步明确诊断。 \n"
    "\n"
    "#### 风险提示:\n"
    "如果出现严重化脓、破溃，请立即就医。"
)
REAL_SPECIALTY_SECTIONS = [
    {
        "exams": ["耳镜检查法", "外诊检"],
        "summary": "大腿内侧发红、瘙痒，持续一两个月了",
        "specialty": "ent_eye",
        "directions": ["湿疹"],
        "specialty_name": "五官科",
    }
]


def _real_fused(**overrides) -> FusionResult:
    payload = {
        "symptom_summary": RAW_SYMPTOM_SUMMARY,
        "analysis_direction": RAW_ANALYSIS_DIRECTION,
        "specialty_sections": REAL_SPECIALTY_SECTIONS,
        "concerns": RAW_CONCERNS,
        "missing_info": ["耳镜检查法、外诊检"],   # ← 被灌进来的检查项
        "suggested_exams": [],                     # ← 真正的检查字段是空的
        "care_advice": "尽快去当地医院皮肤科门诊就诊",
        "risk_notice": "无需立即就医，可继续观察。",
        "risk_level": 1,
    }
    payload.update(overrides)
    return FusionResult(**payload)


def _real_answer(**overrides) -> FinalAnswer:
    payload = {
        "symptom_summary": RAW_SYMPTOM_SUMMARY,
        "analysis_direction": RAW_ANALYSIS_DIRECTION,
        "concerns": RAW_CONCERNS,
        "missing_info": [],
        "suggested_exams": [],
        "care_advice": RAW_CARE_ADVICE,
        "risk_notice": "",
    }
    payload.update(overrides)
    return FinalAnswer(**payload)


# ---------------------------------------------------------------------------
# D-4 / D-6：契约外的 Markdown 结构
# ---------------------------------------------------------------------------


def test_d6_bare_hash_is_stripped():
    assert _strip_structural_headings("# 大腿内侧发红瘙痒") == "大腿内侧发红瘙痒"


def test_d4_bare_title_line_is_dropped_whole():
    """整行只是节标题回声 ⇒ 整行丢掉（`#### 风险提示:` 不留残影）。"""
    assert _strip_structural_headings("#### 风险提示:") == ""
    assert _strip_structural_headings("### 一、症状总结") == ""


# ---------------------------------------------------------------------------
# 话题标签补漏（端到端复测新发现，2026-10-03 v3 那次）
# ---------------------------------------------------------------------------


def test_topic_tag_long_inner_text_is_stripped():
    """内侧超过 28 字的长标签也要剥（首版上限太紧，真实链路漏了两例）。"""
    raw = (
        "#请问你目前的这个症状是什么时候开始发生的呢，最近有没有什么诱因或者"
        "接触物的情况导致这方面的变化。#"
    )
    out = _strip_topic_tags(raw)
    assert out.startswith("请问你目前") and out.endswith("变化。")
    assert "#" not in out


def test_topic_tag_inner_leading_space_is_stripped():
    """`#` 后紧跟空格也要剥（首版首字符断言 `[^\\s#]` 直接失配）。"""
    out = _strip_topic_tags("# 局 部 搔 抓 的 症状表现情况发生多长时间？ #")
    assert "#" not in out
    assert out.startswith("局") and out.endswith("？")


def test_topic_tag_still_ignores_headings_and_unpaired_hash():
    """放宽上限不能把 Markdown 标题或不成对的 `#` 吃掉。"""
    assert _strip_topic_tags("### 一、症状总结") == "### 一、症状总结"
    assert _strip_topic_tags("血压 #1 和 #2 都偏高") == "血压 #1 和 #2 都偏高"


def test_d4_non_contract_heading_keeps_text_loses_marker():
    """契约外的小标题：去掉 `###`、保留文字（读得出是什么，但不再是标题）。"""
    assert (
        _strip_structural_headings("### 医院科室及看医生的紧急程度：")
        == "医院科室及看医生的紧急程度："
    )


def test_structural_headings_is_idempotent():
    once = _strip_structural_headings(RAW_CARE_ADVICE)
    assert once == _strip_structural_headings(once)


def test_normal_sentence_with_hash_is_untouched():
    """正常句子（行中 `#`）不被误伤 —— 不加「裸标题正则」的历史教训。"""
    value = "血压 #1 偏高，建议复查。"
    assert _strip_structural_headings(value) == value
    assert _strip_structural_headings("如果出现呼吸困难请立即就医。") == "如果出现呼吸困难请立即就医。"


def test_d6_text_field_cleaned():
    out = _clean_text(RAW_SYMPTOM_SUMMARY, _SECTION_TITLES["symptom_summary"])
    assert out == "大腿内侧发红瘙痒，持续一两个月了"


def test_d4_care_advice_cleaned():
    out = _clean_text(RAW_CARE_ADVICE, _SECTION_TITLES["care_advice"])
    assert "###" not in out and "####" not in out
    assert "风险提示:" not in out          # 第二个「风险提示」小标题已消失
    assert "请立即就医" in out             # 但医学内容一个字没丢


# ---------------------------------------------------------------------------
# D-5：填表说明被当内容抄
# ---------------------------------------------------------------------------


def test_d5_form_instruction_is_placeholder():
    assert _is_placeholder_text("需要补充的信息（例如症状的时长）")
    assert _is_placeholder_text("需要补充的信息（例如症状持续时间、既往用药）")


def test_d5_bare_example_paren_is_placeholder():
    """变体：模型只抄了括号里的例子，连标题都没有（端到端实测值）。"""
    assert _is_placeholder_text("（例如持续时间、既往用药）")
    assert _is_placeholder_text("(比如症状出现的时长)")


def test_d5_real_medical_content_with_example_paren_is_kept():
    """`建议查血常规（例如白细胞计数）` 是合法医嘱 ⇒ 不能误删。"""
    assert not _is_placeholder_text("建议查血常规（例如白细胞计数）")
    assert not _is_placeholder_text("完善甲功（如 TSH）")


def test_d5_concerns_list_drops_instruction():
    assert _clean_list_values(RAW_CONCERNS, _SECTION_TITLES["concerns"]) == []


# ---------------------------------------------------------------------------
# D-2：检查项与「建议补充的信息」分离 + 第六节兜底
# ---------------------------------------------------------------------------


def test_d2_multi_exam_item_is_dropped():
    assert _drop_misplaced_exams(["耳镜检查法、外诊检"], ["耳镜检查法", "外诊检"]) == []


def test_d2_exam_with_noise_suffix_is_dropped():
    pool = ["皮肤镜检查", "mathic试验"]
    assert _drop_misplaced_exams(
        ["皮肤镜检查", "mathic试验", "mathic实验结果"], pool
    ) == []


def test_d2_real_missing_info_is_kept():
    """真内容一个都不能少：只要拆开后有一段不是检查项，整条保留。"""
    kept = _drop_misplaced_exams(
        ["症状持续时间及既往用药", "既往用药情况"], ["皮肤镜检查"]
    )
    assert kept == ["症状持续时间及既往用药", "既往用药情况"]


def test_d2_empty_exam_pool_is_noop():
    assert _drop_misplaced_exams(["既往用药"], []) == ["既往用药"]


def test_d2_sections_六_present_and_五_clean():
    sections = render_sections(
        _real_answer(), _real_fused(), risk_level=1, specialty_names={"ent_eye": "五官科"}
    )
    assert sections["missing_info"] == []
    assert sections["suggested_exams"] == ["耳镜检查法", "外诊检"]
    markdown = render_markdown(sections, risk_label="建议关注")
    assert _heading_present(markdown, "建议检查")


def test_d2_no_break_in_numbering():
    """编号不跳号：空段省略后，剩下的节按实际顺序**连续**编号。

    D-2 的原始症状是「四→五→七」中间缺「六」，用户以为系统漏了内容。
    修法不是把编号钉死（那只是让缺失更隐蔽），而是让编号跟随实际段序。
    """
    sections = render_sections(
        _real_answer(), _real_fused(), risk_level=1, specialty_names={"ent_eye": "五官科"}
    )
    markdown = render_markdown(sections, risk_label="建议关注")
    heads = _headings(markdown)

    # 第四、五节本例为空（正常省略），所以它们不应出现
    assert not _heading_present(markdown, "可能需要进一步关注的问题")
    assert not _heading_present(markdown, "建议补充的信息")

    # 编号必须连续无断档
    ordinals = [head.split("、", 1)[0] for head in heads]
    assert ordinals == ["一", "二", "三", "四", "五", "六"][: len(heads)], (
        f"编号跳号：{heads}"
    )
    # 就医建议仍在，且是紧随其后的下一号（不再从「五」跳到「七」）
    assert _heading_present(markdown, "就医建议")


# ---------------------------------------------------------------------------
# D-3：只剩一份「风险提示」
# ---------------------------------------------------------------------------


def test_d3_only_one_risk_notice_heading():
    sections = render_sections(
        _real_answer(), _real_fused(), risk_level=1, specialty_names={"ent_eye": "五官科"}
    )
    markdown = render_markdown(sections, risk_label="建议关注")
    assert _heading_count(markdown, "风险提示") == 1
    # 第七节里那份契约外的裸标题（无编号）必须已消失
    assert "### 风险提示" not in markdown


def test_d3_risk_notice_never_vanishes():
    """模型与融合层给的都是「主诉复述 + 追问」时，第八节必须仍在（走 risk_advice）。

    真实端到端值取自 `_probe_d_e2e.out.txt` 那次的落库 `fused.risk_notice`。
    """
    garbage = (
        "- 大腿外阴部的这个症状表现，需要考虑是局部皮肤组织出现红色斑疹伴有瘙痒的"
        "症状发生多长时间？\n- 请问你目前的具体情况是什么时候开始发生的呢,"
        "最近有没有什么诱因或者接触物的情况导致这方面的变化。"
    )
    sections = render_sections(
        _real_answer(risk_notice=""),
        _real_fused(risk_notice=garbage),
        risk_level=1,
        specialty_names={"ent_eye": "五官科"},
    )
    assert sections["risk_notice"] == "建议观察变化，必要时进行普通医疗咨询。"
    markdown = render_markdown(sections, risk_label="建议关注")
    assert _heading_present(markdown, "风险提示")


def test_d3_risk_notice_keeps_real_content_over_fallback():
    """真有风险提示内容时不能被兜底覆盖掉。"""
    sections = render_sections(
        _real_answer(risk_notice="如果出现呼吸困难，请立即就医。"),
        _real_fused(),
        risk_level=1,
        specialty_names={"ent_eye": "五官科"},
    )
    assert "请立即就医" in sections["risk_notice"]


# ---------------------------------------------------------------------------
# D-7：第二节退化成一个词
# ---------------------------------------------------------------------------


def test_d7_degenerate_direction_gets_lead():
    sections = [{"specialty": "dermatology", "specialty_name": "皮肤科"}]
    out = _with_direction_lead("- 湿疹", sections)
    assert out.startswith("综合皮肤科的意见")
    assert out.endswith("湿疹")


def test_d7_normal_sentence_is_untouched():
    value = "综合皮肤科的意见，初步分析方向如下。"
    assert _with_direction_lead(value, [{"specialty_name": "皮肤科"}]) == value


def test_d7_long_phrase_without_punct_is_untouched():
    value = "考虑接触性皮炎可能性大建议皮肤科面诊"
    assert _with_direction_lead(value, [{"specialty_name": "皮肤科"}]) == value


def test_d7_empty_stays_empty():
    assert _with_direction_lead("", [{"specialty_name": "皮肤科"}]) == ""


def test_d7_no_sections_returns_cleaned_text():
    """没有专科块 ⇒ 拿不到引导语，只把列表符号去掉，绝不编方向。"""
    assert _with_direction_lead("- 湿疹", []) == "湿疹"


# ---------------------------------------------------------------------------
# 整体：真实脏值进、干净正文出（一条端到端断言收口）
# ---------------------------------------------------------------------------


def test_end_to_end_real_payload_is_clean():
    sections = render_sections(
        _real_answer(), _real_fused(), risk_level=1, specialty_names={"ent_eye": "五官科"}
    )
    markdown = render_markdown(sections, risk_label="建议关注")

    # 契约内的节名只有这几种（**不列编号**：编号由 render_markdown 动态分配）
    contract_names = {
        "症状总结", "初步分析方向", "相关专科分析",
        "可能需要进一步关注的问题", "建议补充的信息", "建议检查",
        "就医建议", "风险提示",
    }
    for line in markdown.split("\n"):
        if line.startswith("### ") or line.startswith("#### "):
            head = line.lstrip("#").strip()
            # 三级标题可能带「一、」编号前缀，剥掉后再比节名
            name = head.split("、", 1)[1] if "、" in head else head
            assert name in contract_names or name in (
                "五官科", "本次未能提供的专科意见"
            ), head

    # 编号必须连续（不跳号）
    ordinals = [h.split("、", 1)[0] for h in _headings(markdown)]
    assert ordinals == ["一", "二", "三", "四", "五", "六"][: len(ordinals)], (
        f"编号跳号：{_headings(markdown)}"
    )

    # 脏值逐项确认已清
    assert "#" not in sections["symptom_summary"]
    assert "###" not in sections["care_advice"]
    assert "例如" not in "".join(sections["concerns"])
    assert sections["missing_info"] == []
