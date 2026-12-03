"""九段式「四/六节整节复读」与「用户话题标签残留」（2026-10-03 端到端实测）。

现象（原文见会话目录 `_probe_degraded_flag.out.txt`，输入为
`#大腿内侧皮肤发红瘙痒#持续一两个月了`）：

  ① 「四、可能需要进一步关注的问题」与「六、建议检查」**逐字相同**：

       - 需要排除其他疾病（如糖尿病）导致的异常情况。
       - 大腿外阴部皮炎，需要补充信息：症状持续时间、既往用药。

  ② 「一、症状总结」「七、就医建议」里印着用户输入带来的话题标签
     `#大腿内侧皮肤发红瘙痒#` —— 那是客户端的检索语法，不是句子的一部分。

根因：finalize 是**模型节点**，它把 `concerns` 与 `suggested_exams` 填成了同一串，
并把 `user_text` 原话整段搬进正文。提示词层已补四/六段的分工说明
（`prompts/main_agent/final_answer.md` 1.0.3），代码这里补两道确定性兜底：

  · `_dedupe_cross_section()` —— 六节去掉与四节逐字相同的条目
  · `_strip_topic_tags()`     —— 剥掉成对的 `#…#`，保留标签内的文字

下面用例的输入逐字取自那次真实请求。
"""

from __future__ import annotations

from app.graph.answer import (
    _dedupe_cross_section,
    _strip_topic_tags,
    render_markdown,
    render_sections,
)
from app.schemas.agent_io import FinalAnswer


def _real_answer(**overrides) -> FinalAnswer:
    """12016 同族病例（大腿内侧发红）那次 finalize 的原始输出。"""
    base = {
        "symptom_summary": "#大腿内侧皮肤发红瘙痒#持续一两个月了",
        "analysis_direction": "- 大腿外阴部皮炎- 需要排除其他疾病（如糖尿病）导致的异常情况。",
        "concerns": [
            "需要排除其他疾病（如糖尿病）导致的异常情况。",
            "大腿外阴部皮炎，需要补充信息：症状持续时间、既往用药。",
        ],
        "missing_info": ["大腿内侧皮肤发红瘙痒", "需注意观察是否有其它不适"],
        # ⚠ 与 `concerns` 逐字相同 —— 这就是要被兜底掉的那份复读
        "suggested_exams": [
            "需要排除其他疾病（如糖尿病）导致的异常情况。",
            "大腿外阴部皮炎，需要补充信息：症状持续时间、既往用药。",
        ],
        "care_advice": "#大腿内侧皮肤发红瘙痒#持续一两个月了，建议到医院就诊评估",
        "risk_notice": "无需立即就医，可继续观察。",
    }
    base.update(overrides)
    return FinalAnswer(**base)


def _block(md: str, start: str, end: str) -> str:
    """截取 `start` 所在**行之后**、`end` 所在行之前的正文（找不到返回空串）。

    `start` / `end` 可以是标题的**任意片段**，无需写全整句。

    ⚠ 结尾按 `end` 所在**整行行首**截断，不是找到关键字就断：否则会把
    `### 二、` 这样的下一节标题残留进本节的正文里。

    ⚠ 调用方请传**节名片段**（如 `"可能需要进一步关注的问题"`）而不是光秃秃的
    `"### 四、"`：小节编号由 `render_markdown` 按实际段序动态分配，
    空段一省略后续编号就前移，按编号定位会取错块。
    """
    index = md.find(start)
    if index < 0:
        return ""
    begin = md.find("\n", index)
    if begin < 0:
        return ""
    stop = md.find(end, begin)
    if stop > 0:
        line_start = md.rfind("\n", begin, stop)
        stop = line_start if line_start > begin else stop
    return md[begin : stop if stop > 0 else len(md)]


#: 各节标题的**稳定片段**（含节名，与编号无关），供定位用。
_H_SYMPTOM = "症状总结"
_H_DIRECTION = "初步分析方向"
_H_SPECIALTY = "相关专科分析"
_H_CONCERNS = "可能需要进一步关注的问题"
_H_MISSING = "建议补充的信息"
_H_EXAMS = "建议检查"
_H_CARE = "就医建议"
_H_RISK = "风险提示"


def _section_span(md: str, name: str, next_name: str) -> str:
    """按**节名**截取某一节的正文（与编号无关）。

    小节编号会随空段省略而前移，按编号定位会取错节；按节名定位才稳。
    结尾按 `next_name` 所在**整行行首**截断，避免把下一节标题带进来。
    """
    return _block(md, name, next_name)


class TestTopicTag:
    """`#话题#` 剥离：去噪不去义。"""

    def test_paired_tag_keeps_inner_text(self):
        assert (
            _strip_topic_tags("#大腿内侧皮肤发红瘙痒#持续一两个月了")
            == "大腿内侧皮肤发红瘙痒持续一两个月了"
        )

    def test_single_char_tag(self):
        assert _strip_topic_tags("#痒#") == "痒"

    def test_markdown_heading_is_untouched(self):
        """`### 一、症状总结` 里的 `#` 是渲染标记，不是话题标签。"""
        assert _strip_topic_tags("### 一、症状总结") == "### 一、症状总结"

    def test_unpaired_hash_is_untouched(self):
        """孤立 `#` 不成对：`#1 和 #2` 不能被吃掉。"""
        assert _strip_topic_tags("血压 #1 和 #2 都偏高") == "血压 #1 和 #2 都偏高"

    def test_plain_text_is_untouched(self):
        assert _strip_topic_tags("无标签文本") == "无标签文本"

    def test_tag_inside_longer_sentence(self):
        assert _strip_topic_tags("见 #3 节") == "见 #3 节"


class TestCrossSectionDedupe:
    """第四/六节跨节去重：只删整条完全相同的。"""

    def test_fully_identical_lists_are_emptied(self):
        repeated = ["需要排除糖尿病", "需要补充既往用药"]
        assert _dedupe_cross_section(repeated, list(repeated)) == []

    def test_only_overlapping_items_are_removed(self):
        assert _dedupe_cross_section(
            ["需排除糖尿病"], ["需排除糖尿病", "皮肤镜检查"]
        ) == ["皮肤镜检查"]

    def test_disjoint_lists_are_kept(self):
        assert _dedupe_cross_section(["需排除糖尿病"], ["皮肤镜检查"]) == ["皮肤镜检查"]

    def test_trailing_punctuation_does_not_defeat_matching(self):
        assert _dedupe_cross_section(["需排除糖尿病。"], ["需排除糖尿病"]) == []

    def test_empty_concerns_keeps_everything(self):
        assert _dedupe_cross_section([], ["皮肤镜检查"]) == ["皮肤镜检查"]

    def test_empty_exams_stays_empty(self):
        assert _dedupe_cross_section(["需排除糖尿病"], []) == []


class TestSectionsAreNotEchoes:
    """端到端：`render_sections()` 产出的四/六节必须相互独立。"""

    def test_fully_repeated_exams_are_dropped(self):
        sections = render_sections(_real_answer(), None, risk_level=1)
        assert sections["concerns"] == [
            "需要排除其他疾病（如糖尿病）导致的异常情况。",
            "大腿外阴部皮炎，需要补充信息：症状持续时间、既往用药。",
        ]
        # 四条全部与四节相同 ⇒ 六节清空（宁可空，不要复读）
        assert sections["suggested_exams"] == []

    def test_distinct_exam_survives_dedupe(self):
        answer = _real_answer(
            suggested_exams=[
                "需要排除其他疾病（如糖尿病）导致的异常情况。",
                "皮肤镜检查",
            ]
        )
        sections = render_sections(answer, None, risk_level=1)
        assert sections["suggested_exams"] == ["皮肤镜检查"]

    def test_markdown_does_not_render_echo_section(self):
        sections = render_sections(_real_answer(), None, risk_level=1)
        markdown = render_markdown(sections, risk_label="建议关注")
        fourth = _section_span(markdown, _H_CONCERNS, _H_MISSING)
        sixth = _section_span(markdown, _H_EXAMS, _H_CARE)
        assert fourth.strip()
        assert not sixth.strip(), f"六节仍在复读四节：{sixth!r}"

    def test_markdown_keeps_distinct_sixth_section(self):
        answer = _real_answer(
            suggested_exams=["需要排除其他疾病（如糖尿病）导致的异常情况。", "真菌镜检"]
        )
        sections = render_sections(answer, None, risk_level=1)
        markdown = render_markdown(sections, risk_label="建议关注")
        fourth = _section_span(markdown, _H_CONCERNS, _H_MISSING)
        sixth = _section_span(markdown, _H_EXAMS, _H_CARE)
        assert "真菌镜检" in sixth
        assert fourth.strip() != sixth.strip()


class TestTopicTagNeverReachesMarkdown:
    """话题标签不得出现在最终正文里，但标签内的文字必须留下。"""

    def test_first_and_seventh_sections_are_cleaned(self):
        sections = render_sections(_real_answer(), None, risk_level=1)
        markdown = render_markdown(sections, risk_label="建议关注")

        assert "#大腿内侧" not in markdown
        assert "大腿内侧皮肤发红瘙痒" in markdown

        first = _block(markdown, _H_SYMPTOM, _H_DIRECTION)
        assert first.strip() == "大腿内侧皮肤发红瘙痒持续一两个月了"

        seventh = _section_span(markdown, _H_CARE, _H_RISK)
        assert seventh.strip() == "大腿内侧皮肤发红瘙痒持续一两个月了，建议到医院就诊评估"
