"""finalize 渲染层的格式修复（2026-09-30 真实问诊，会话 9033a254…）。

现象：用户拿到的回答里**标题重复两遍**、「一、二、」编号错乱、第七节「就医建议」整段消失。

根因两条，都在代码侧兜住（不改任何提示词——`final_answer.md` 的 1.0.1 已证明
「改示例文字」会回归，见该文件 frontmatter）：

  ① `prompts/main_agent/final_answer.md` 的输出 JSON 示例里，**示例值就是节标题
     本身**（`"symptom_summary": "一、症状总结"`）。7B 把示例当成值的写法模板，
     产出「一、症状总结：<正文>」；而 `render_markdown` 已经写死了
     `### 一、症状总结`，于是标题印两遍。
  ② finalize 模型两轮都把 `care_advice` 留空 → 第七节被整段省略，
     而用户问的正是「需不需要去医院」。`nodes.finalize` 的兜底只在模型
     **调用失败**时生效，模型「成功但字段为空」这一种没人管。

下面用例的输入逐字取自当时真实落库的 `analysis_results.sections`。
"""

from __future__ import annotations

from app.graph.answer import (
    _clean_list_items,
    _strip_title_prefix,
    render_markdown,
    render_sections,
    risk_advice,
)
from app.schemas.agent_io import FinalAnswer, FusionResult


def _heading_present(markdown: str, name: str) -> bool:
    """markdown 里是否存在该节标题（**忽略编号**）。

    编号由 `render_markdown` 按实际输出段序动态分配——空段一省略，
    后面的编号就整体前移。断言写死「### 七、就医建议」会随空段变化而脆断，
    而用例真正要保证的是「这一节在 / 不在」，与它是第几号无关。
    """
    return any(
        line.startswith("### ") and line[4:].strip().endswith(name)
        for line in markdown.split("\n")
    )


def _heading_count(markdown: str, name: str) -> int:
    """该节标题在 markdown 里出现的次数（**忽略编号**）。"""
    return sum(
        1
        for line in markdown.split("\n")
        if line.startswith("### ") and line[4:].strip().endswith(name)
    )


def _real_answer(**overrides) -> FinalAnswer:
    """第二轮真实问诊（11:43，被误派到皮肤科那次）的 finalize 原始输出。"""
    base = {
        "symptom_summary": "一，症状总结：嗓子干痒持续三天。",
        "analysis_direction": "- 咽喉炎可能性大",
        "concerns": ["一、咽喉炎可能性大；二、“其他症状”需上传图片进一步分析"],
        "missing_info": [
            "建议补充的信息：需要提供皮肤科就诊情况检查结果及治疗经过。"
            "请拍摄清晰的局部照片以便我们更准确地判断，谢谢！"
        ],
        "suggested_exams": ["真菌镜检"],
        "care_advice": "",
        "risk_notice": "八，风险提示：目前没有发现明确的危险信号。",
    }
    base.update(overrides)
    return FinalAnswer(**base)


class TestStripTitlePrefix:
    """剥掉被照抄进正文的节标题前缀。"""

    def test_real_symptom_summary(self):
        # 第一轮 11:41 的真实值
        assert (
            _strip_title_prefix("一，症状总结：咽喉部不适持续3天。", "一、症状总结")
            == "咽喉部不适持续3天。"
        )

    def test_real_analysis_direction(self):
        # 第一轮 11:41：编号与分隔符都用了半角
        assert (
            _strip_title_prefix(
                "二,初步分析方向:需要关注是否有炎症。", "二、初步分析方向"
            )
            == "需要关注是否有炎症。"
        )

    def test_real_risk_notice(self):
        assert (
            _strip_title_prefix(
                "八，风险提示：目前没有发现明确的危险信号。", "八、风险提示"
            )
            == "目前没有发现明确的危险信号。"
        )

    def test_real_missing_info(self):
        assert (
            _strip_title_prefix(
                "建议补充的信息：需要提供皮肤科就诊情况",
                "五、建议补充的信息",
            )
            == "需要提供皮肤科就诊情况"
        )

    def test_value_is_only_the_title_becomes_empty(self):
        """值是标题本身（模型没写正文）→ 空串，整段省略，而不是印一个空标题。"""
        assert _strip_title_prefix("一、症状总结", "一、症状总结") == ""

    def test_plain_text_untouched(self):
        assert (
            _strip_title_prefix("咽喉部不适持续3天。", "一、症状总结")
            == "咽喉部不适持续3天。"
        )

    def test_inner_number_not_stripped(self):
        """正文中间出现的编号不动，避免误伤正常内容。"""
        text = "症状持续3天，参考一、二项建议。"
        assert _strip_title_prefix(text, "一、症状总结") == text


class TestCleanListItems:
    """列表项：拆开被串成一条的编号要点、剥掉编号与列表符号。"""

    def test_real_concerns_split(self):
        # 第二轮 11:43 的真实值：两个要点连同编号塞进了一个列表项
        assert _clean_list_items(
            ["一、咽喉炎可能性大；二、“其他症状”需上传图片进一步分析"]
        ) == ["咽喉炎可能性大", "“其他症状”需上传图片进一步分析"]

    def test_real_first_round_double_dash(self):
        # 第一轮 11:41：模型自己写了列表符号，渲染器还会再加一个
        assert _clean_list_items(["- - 需关注是否有炎症"]) == ["需关注是否有炎症"]

    def test_plain_items_untouched(self):
        assert _clean_list_items(["耳鼻咽喉CT检查、血常规等。"]) == [
            "耳鼻咽喉CT检查、血常规等。"
        ]

    def test_blank_items_dropped(self):
        assert _clean_list_items(["", "   ", "-  ", "真实内容"]) == ["真实内容"]

    def test_single_item_without_number_kept(self):
        assert _clean_list_items(["需关注是否有炎症"]) == ["需关注是否有炎症"]


class TestRenderSectionsFallback:
    """第七节兜底：模型留空时用风险等级口径补上，模型给了就尊重模型。"""

    def test_empty_care_advice_falls_back_to_risk_advice(self):
        for level in (0, 1, 2, 3, 4):
            sections = render_sections(_real_answer(care_advice=""), None, risk_level=level)
            assert sections["care_advice"] == risk_advice(level)

    def test_model_care_advice_kept_when_present(self):
        sections = render_sections(
            _real_answer(care_advice="建议及时就医，到五官科就诊。"),
            None,
            risk_level=1,
        )
        assert sections["care_advice"] == "建议及时就医，到五官科就诊。"

    def test_model_care_advice_with_title_prefix_cleaned(self):
        sections = render_sections(
            _real_answer(care_advice="七、就医建议：建议到五官科就诊。"),
            None,
            risk_level=1,
        )
        assert sections["care_advice"] == "建议到五官科就诊。"

    def test_sections_text_fields_are_cleaned(self):
        """落库的 `sections` 也要干净——前端可能直接按结构字段渲染。"""
        sections = render_sections(_real_answer(), None, risk_level=0)
        assert sections["symptom_summary"] == "嗓子干痒持续三天。"
        assert sections["risk_notice"] == "目前没有发现明确的危险信号。"
        assert sections["concerns"] == [
            "咽喉炎可能性大",
            "“其他症状”需上传图片进一步分析",
        ]
        assert sections["missing_info"] == [
            "需要提供皮肤科就诊情况检查结果及治疗经过。"
            "请拍摄清晰的局部照片以便我们更准确地判断，谢谢！"
        ]


class TestRenderMarkdownFormat:
    """端到端渲染：不许出现重复标题，第七节必须在。"""

    def _markdown(self, **overrides) -> str:
        answer = _real_answer(**overrides)
        sections = render_sections(answer, None, risk_level=0)
        return render_markdown(sections, risk_label="一般咨询")

    def test_no_duplicated_section_title(self):
        md = self._markdown()
        for bad in ("一，症状总结", "八，风险提示", "二,初步分析方向"):
            assert bad not in md, f"节标题被照抄进正文：{bad}"

    def test_no_numbered_prefix_inside_list_item(self):
        md = self._markdown()
        assert "- 一、咽喉炎可能性大；二、" not in md
        assert "- 咽喉炎可能性大" in md

    def test_care_advice_section_present(self):
        md = self._markdown()
        # 断言「节名」而非「编号+节名」：编号由 render_markdown 按实际段序
        # 动态分配，前面的空段一省略就会位移，写死编号会让测试变脆。
        assert _heading_present(md, "就医建议")

    def test_each_title_appears_exactly_once(self):
        md = self._markdown()
        for name in (
            "症状总结",
            "初步分析方向",
            "可能需要进一步关注的问题",
            "建议补充的信息",
            "建议检查",
            "就医建议",
            "风险提示",
        ):
            assert _heading_count(md, name) == 1, (
                f"{name} 出现 {_heading_count(md, name)} 次"
            )


class TestE2eLeaks20260930Evening:
    """端到端（2026-09-30 晚，走真实 8000）暴露的三处同类残留。

    输入逐字取自 `_e2e_regression_check.py` 那一轮真实返回的 `reply`。
    三处都属于同一类：小模型把**本节标题**或**提示词示例文字**当内容输出。
    """

    def test_number_without_separator(self):
        """`二初步分析方向:需要关注呼吸道感染。` —— 编号后**没有**分隔符。

        旧正则要求编号后必须跟「、,，.．」，因此整串没剥掉，用户看到标题重复。
        """
        assert (
            _strip_title_prefix("二初步分析方向:需要关注呼吸道感染。", "二、初步分析方向")
            == "需要关注呼吸道感染。"
        )

    def test_bare_title_without_number(self):
        """只有标题、没有编号的形态。"""
        assert _strip_title_prefix("症状总结：咽喉部不适。", "一、症状总结") == "咽喉部不适。"

    def test_alias_title_is_stripped(self):
        """模型的异写标题也要剥：「需要补充的信息」是本节标题的异写。"""
        assert (
            _strip_title_prefix("需要补充的信息：血常规", "五、建议补充的信息") == "血常规"
        )

    def test_transient_term_not_damaged(self):
        """「一过性眩晕」以单字编号开头，但标题不紧跟其后 ⇒ 不许剥（防误伤）。"""
        assert _strip_title_prefix("一过性眩晕两天", "二、初步分析方向") == "一过性眩晕两天"

    def test_placeholder_exams_dropped(self):
        """第六节不许出现 prompt 示例文字「各专科去重后的合集」。"""
        sections = render_sections(
            _real_answer(suggested_exams=["检查方向：各专科去重后的合集"]),
            None,
            risk_level=0,
        )
        assert sections["suggested_exams"] == []
        assert "各专科去重后的合集" not in render_markdown(sections)

    def test_bare_title_item_dropped(self):
        """第五节不许只剩一行标题。"""
        sections = render_sections(
            _real_answer(missing_info=["需要补充的信息"]), None, risk_level=0
        )
        assert sections["missing_info"] == []

    def test_legit_items_survive(self):
        """反向：正常内容一律不许动。"""
        sections = render_sections(
            _real_answer(
                analysis_direction="咽喉炎可能性大",
                suggested_exams=["耳镜检查", "血常规"],
                missing_info=["病程变化情况"],
                concerns=["是否需要抗生素"],
            ),
            None,
            risk_level=0,
        )
        assert sections["analysis_direction"] == "咽喉炎可能性大"
        assert sections["suggested_exams"] == ["耳镜检查", "血常规"]
        assert sections["missing_info"] == ["病程变化情况"]
        assert sections["concerns"] == ["是否需要抗生素"]


class TestTitleEchoGenericForm:
    """「短标签 + 冒号」的通用形态（2026-09-30 端到端第二次实测）。

    模型把第七节写成 `七，就诊科室：耳鼻喉科。…` —— 标题异写穷举不完，
    所以加了一条受限的通用规则，这里正反两面都钉住。
    """

    def test_department_label_stripped(self):
        assert (
            _strip_title_prefix(
                "七，就诊科室：耳鼻喉科。需要关注的是嗓子干痒。", "七、就医建议"
            )
            == "耳鼻喉科。需要关注的是嗓子干痒。"
        )

    def test_negated_label_kept(self):
        """标签以否定词开头 ⇒ 一律不剥（剥了语义就反了）。"""
        assert (
            _strip_title_prefix("不建议：自行使用抗生素", "七、就医建议")
            == "不建议：自行使用抗生素"
        )

    def test_non_section_label_kept(self):
        """标签里没有节语义词 ⇒ 不剥。"""
        assert (
            _strip_title_prefix("注意：如出现发热请及时就医", "八、风险提示")
            == "注意：如出现发热请及时就医"
        )

    def test_long_phrase_kept(self):
        """超过 10 字的开头短语不算标签。"""
        text = "喉咙不适持续三天需要考虑的情况：是否合并感染"
        assert _strip_title_prefix(text, "二、初步分析方向") == text


# ---------------------------------------------------------------------------
# P2-E2：列表畸形项清洗（结构化标点残片）
# ---------------------------------------------------------------------------
# 病灶：7B 偶尔把 JSON 数组的**语法标点**吐进字符串值 ——
# `["皮肤瘙痒],", "皮疹"]` 渲染出来是 `- 皮肤瘙痒],`，用户直接看到乱码。


class TestE2ListJunkStripping:
    def test_trailing_bracket_comma_removed(self):
        from app.graph.answer import _clean_list_items

        assert _clean_list_items(["皮肤瘙痒],", "皮疹"]) == ["皮肤瘙痒", "皮疹"]

    def test_lone_bracket_removed(self):
        from app.graph.answer import _clean_list_items

        assert _clean_list_items(["建议检查方向]"]) == ["建议检查方向"]

    def test_trailing_semicolon_comma_removed(self):
        from app.graph.answer import _clean_list_items

        assert _clean_list_items(["红肿、疼痛；, "]) == ["红肿、疼痛"]

    def test_pure_junk_item_dropped(self):
        """整个条目就是一对空方括号 ⇒ 丢弃（不该渲染成 `- []`）。"""
        from app.graph.answer import _clean_list_items

        assert _clean_list_items(["[]", "正常条目"]) == ["正常条目"]

    def test_inner_punctuation_preserved(self):
        """★ 红线：**中间**的顿号/逗号绝不能被剥掉。"""
        from app.graph.answer import _clean_list_items

        assert _clean_list_items(["红肿、疼痛，伴发热"]) == ["红肿、疼痛，伴发热"]

    def test_normal_items_untouched(self):
        from app.graph.answer import _clean_list_items

        items = ["皮疹持续三天", "伴有明显瘙痒", "无发热"]
        assert _clean_list_items(items) == items

    def test_square_bracket_leading_removed(self):
        from app.graph.answer import _clean_list_items

        assert _clean_list_items(["[皮肤瘙痒"]) == ["皮肤瘙痒"]

    def test_corner_bracket_wrapped_removed(self):
        from app.graph.answer import _clean_list_items

        assert _clean_list_items(["【皮肤瘙痒】"]) == ["皮肤瘙痒"]

    def test_idempotent(self):
        from app.graph.answer import _clean_list_items

        once = _clean_list_items(["皮肤瘙痒],", "[]"])
        twice = _clean_list_items(once)
        assert once == twice == ["皮肤瘙痒"]

    def test_standalone_helper_directly(self):
        from app.graph.answer import _strip_list_junk

        assert _strip_list_junk("皮肤瘙痒],") == "皮肤瘙痒"
        assert _strip_list_junk("[]") == ""
        assert _strip_list_junk("红肿、疼痛") == "红肿、疼痛"
        assert _strip_list_junk("") == ""


# ---------------------------------------------------------------------------
# P2-E3：正文方括号标题清洗
# ---------------------------------------------------------------------------
# 病灶：模型把「小节标题」连同方括号写进正文，
# 渲染后用户看到 `皮疹持续三天。[八、风险提示] 如出现呼吸困难…`。


class TestE3BracketTitleStripping:
    def test_bracket_title_alone_dropped(self):
        from app.graph.answer import _clean_text

        assert _clean_text("[八、风险提示]", "八、风险提示") == ""

    def test_bracket_title_with_colon_prefix(self):
        from app.graph.answer import _clean_text

        got = _clean_text("[八、风险提示]：请尽快就医。", "八、风险提示")
        assert got == "请尽快就医。"

    def test_inline_bracket_title_removed_mid_text(self):
        from app.graph.answer import _strip_bracket_titles

        got = _strip_bracket_titles("皮疹持续三天。[八、风险提示] 如出现呼吸困难请立即就医。")
        assert got == "皮疹持续三天。如出现呼吸困难请立即就医。"

    def test_corner_bracket_variant(self):
        from app.graph.answer import _strip_bracket_titles

        assert _strip_bracket_titles("【六、建议检查】血常规") == "血常规"

    def test_plain_title_handled_by_prefix_helper(self):
        """职责边界：**无方括号**的裸标题前缀归 `_strip_title_prefix` 管。

        `_strip_bracket_titles` 只负责「方括号包裹」的标题；两者分工不重叠、
        且对行首方括号标题幂等（互相不冲突）。这里断言的是**分工正确**。
        """
        from app.graph.answer import _strip_bracket_titles, _strip_title_prefix

        # 方括号版本 → 由 E3 负责
        assert _strip_bracket_titles("[症状总结]：皮肤瘙痒三天") == "皮肤瘙痒三天"
        # 裸版本 → E3 **不动**，交给前缀剥除器
        assert _strip_bracket_titles("症状总结：皮肤瘙痒三天") == "症状总结：皮肤瘙痒三天"
        assert _strip_title_prefix("症状总结：皮肤瘙痒三天", "一、症状总结") == "皮肤瘙痒三天"

    def test_bracket_then_prefix_is_idempotent(self):
        """先剥方括号、再剥前缀，两轮结果稳定（接线顺序不会互相破坏）。"""
        from app.graph.answer import _clean_text

        got = _clean_text("[一、症状总结]：嗓子干痒持续三天。", "一、症状总结")
        assert got == "嗓子干痒持续三天。"

    def test_alias_bracket_title_removed(self):
        """异写（「风险警示」是「八、风险提示」的别名）也要剥。"""
        from app.graph.answer import _strip_bracket_titles

        assert _strip_bracket_titles("[风险警示] 请立即就医。") == "请立即就医。"

    # ---- 红线：正常方括号必须零误伤 ----

    def test_numeric_citation_untouched(self):
        from app.graph.answer import _strip_bracket_titles

        s = "正文正常。[1] 参考文献格式不应被动。"
        assert _strip_bracket_titles(s) == s

    def test_figure_ref_untouched(self):
        from app.graph.answer import _strip_bracket_titles

        assert _strip_bracket_titles("【图1】不应被动") == "【图1】不应被动"

    def test_arbitrary_bracket_untouched(self):
        from app.graph.answer import _strip_bracket_titles

        for s in ("[见下表]", "[2026-10-02]", "【注意】请遵医嘱", "[备注]"):
            assert _strip_bracket_titles(s) == s, s

    def test_empty_input(self):
        from app.graph.answer import _strip_bracket_titles

        assert _strip_bracket_titles("") == ""
        assert _strip_bracket_titles(None) is None

    def test_idempotent(self):
        from app.graph.answer import _strip_bracket_titles

        once = _strip_bracket_titles("皮疹三天。[八、风险提示] 请立即就医。")
        assert _strip_bracket_titles(once) == once

    def test_list_values_also_cleaned(self):
        """E3 在**列表字段**路径同样生效（不能只修文本字段）。"""
        from app.graph.answer import _clean_list_values

        got = _clean_list_values(["皮肤瘙痒", "[八、风险提示] 请立即就医"], "八、风险提示")
        assert got == ["皮肤瘙痒", "请立即就医"]


# ---------------------------------------------------------------------------
# P2-E2/E3 交互：**执行顺序**回归（真实踩坑，必须锁住）
# ---------------------------------------------------------------------------
# E2（剥两端残片）会把 `[八、风险提示]` 的**左方括号**当残片剥掉，
# 之后 E3 的方括号正则再也匹配不上，标题反而并进正文 ——
# 实测产出 `皮疹持续三天。八、风险提示如出现呼吸困难请立即就医。`。
# 故契约是：**E3 必须先于 E2**。


class TestE2E3Ordering:
    def test_bracket_title_survives_junk_stripping(self):
        """★ 核心回归：方括号标题不能被 E2 抢先破坏。"""
        from app.graph.answer import _clean_text

        got = _clean_text(
            "皮疹持续三天。[八、风险提示] 如出现呼吸困难请立即就医。", "八、风险提示"
        )
        assert got == "皮疹持续三天。如出现呼吸困难请立即就医。"
        assert "风险提示" not in got  # 标题回声必须消失

    def test_bracket_title_in_list_field_also_survives(self):
        """列表路径同样必须 E3 先于 E2。"""
        from app.graph.answer import _clean_list_values

        got = _clean_list_values(["[八、风险提示] 请尽快就医。"], "八、风险提示")
        assert got == ["请尽快就医。"]

    def test_mixed_junk_and_bracket_both_handled(self):
        """一条里同时有残片与方括号标题：两者都要清掉。"""
        from app.graph.answer import _clean_text

        got = _clean_text("[八、风险提示] 请尽快就医。],", "八、风险提示")
        assert got == "请尽快就医。"

    def test_render_sections_end_to_end_clean(self):
        """端到端：脏 FinalAnswer 过 render_sections 后无标题回声、无残片。"""
        import json

        from app.graph.answer import render_sections

        a = FinalAnswer(
            symptom_summary="[一、症状总结]：皮疹三天。[八、风险提示] 如出现呼吸困难请立即就医。",
            analysis_direction="湿疹可能大],",
            concerns=["皮肤瘙痒],", "[]", "[八、风险提示] 请尽快就医。"],
            missing_info=["【五、建议补充的信息】有无接触新化妆品"],
            suggested_exams=["【六、建议检查】血常规"],
            care_advice="[七、就医建议]：建议皮肤科门诊。",
            risk_notice="[八、风险提示] 如症状加重请立即就医。",
        )
        sec = render_sections(a, None, risk_level=1)

        # ⚠ 只对**业务值**断言，不对 json.dumps 后的字符串扫字符 ——
        # JSON 自身的 `], `（数组分隔符）会被误判成脏数据（写错过一次）。
        joined = " ".join(
            v if isinstance(v, str) else " ".join(v)
            for k, v in sec.items()
            if k in ("symptom_summary", "analysis_direction", "concerns",
                     "missing_info", "suggested_exams", "care_advice", "risk_notice")
        )
        # 方括号标题与标题回声一律不得残留
        for bad in ("[八、", "【六、", "[一、", "[七、", "【五、", "风险提示", "症状总结"):
            assert bad not in joined, f"残留 {bad!r}：{joined}"
        # 结构化残片不得残留
        assert "], " not in joined and "[]" not in joined and "]," not in joined
        # 关键字段逐项核对
        assert sec["symptom_summary"] == "皮疹三天。如出现呼吸困难请立即就医。"
        assert sec["analysis_direction"] == "湿疹可能大"
        assert sec["concerns"] == ["皮肤瘙痒", "请尽快就医。"]
        assert sec["missing_info"] == ["有无接触新化妆品"]
        assert sec["suggested_exams"] == ["血常规"]
