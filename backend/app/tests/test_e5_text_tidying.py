"""九段式「正文收口」（E5，2026-10-03）。

三处缺陷同一类：**内容已经算对了，最后一道渲染/收口没做干净**，
用户在正文里逐字看得见。输入逐字取自 `_probe_section_dedupe_v2.out.txt`
（12016 同族病例，输入 `#大腿内侧皮肤发红瘙痒#持续一两个月了`）。

  ① 「五、建议补充的信息」**整节消失** ⇒ 正文编号从「四、」跳到「六、」。
     根因：`render_sections` 给第二/七/八节都加了 `fused.*` 兜底，
     **唯独漏了第五节** —— 与那三节完全同因（finalize 是另一个模型节点，
     自己重新生成字段，实测写空）。是「三节有兜底、一节没兜底」的不一致，
     不是新判断。

  ② 第八节 `…请立即就医！；目前信息还不足以判断…` —— `！` 本身已是句末标点，
     后面再跟 `；` 是病句。
     ★★ **归因已更正**（10-03 当晚端到端复测后推翻首版判断）：首版写「这不是
     清洗层拼出来的、是模型直接写的」，**错了** —— 那个"复算确认"只喂了**单句**
     输入，恰好绕过了出问题的分支。真实值是**多小句**（含空行），走的是拼接路径：
     `_risk_notice_sentences` 当时**只把 `。` 当句末标点**，于是
     `…请立即就医！；`（以 `；` 收尾）被判成「没有句末标点」⇒ 拼接时又补一个
     `；`，**清洗层自己拼出 `！；`**。
     ⇒ 治因：让 `！`/`？` 与 `。` 同权（`_END_PUNCT`）；收口：出口再过一次
       `_tidy_punctuation`。两道都做了，本文件末尾的用例同时锁死治因与不误伤。
     ⇒ 方法论教训：**复算必须用真实值，不能用自己的简化值** —— 简化输入可能
       精确绕过缺陷分支，于是"复算通过"反而给出错误的安全感。

  ③ 第二节 `   - 过敏导致的湿疹或丘疱疮等。` —— 与另两项本是**并列**，
     多带了三个空格被 Markdown 渲染成上一项的**子项**，语义被排版改掉了。

⚠ 关于「按实际段序连续编号」——2026-10-03 试过并撤销，**2026-10-04 重新采纳**。

撤销时的理由是「小节编号是跨层契约（`frontend/js/result.js`、`schemas/result.py`、
`agents/main_agent/agent.py` 都写死了同一套），只改后端会让问诊页与结果页
印出不同编号」。**该理由经查证为误判**：
  - `schemas/result.py` 的编号只在字段 `description` 里，不参与渲染；
  - `agents/main_agent/agent.py` 那两行是 `_PLACEHOLDER_EXAMS`（防 7B 抄模板的
    黑名单），与编号连续性无关；
  - 真正印编号的**只有** `render_markdown` —— 问诊页直接渲染它的 markdown。
所以原先"保持错位编号"换来的不是"两页一致"，而只是"两页都跳号"。

现在编号由 `render_markdown` 唯一生成、按实际段序连续递增；
结果页消费同一份带号标题 ⇒ 两层同源，必然一致且都不跳号。
文件末尾的用例锁死这个新不变量。
"""

from __future__ import annotations

from app.graph.answer import (
    _SECTION_TITLES,
    _clean_risk_notice,
    _clean_text,
    _flatten_list_indent,
    _tidy_punctuation,
    render_markdown,
    render_sections,
)
from app.schemas.agent_io import FinalAnswer, FusionResult


def _headings(markdown: str) -> list[str]:
    """markdown 里所有三级标题（**含编号**），按出现顺序。"""
    return [line[4:].strip() for line in markdown.split("\n") if line.startswith("### ")]


def _heading_present(markdown: str, name: str) -> bool:
    """该节标题是否存在（**忽略编号**）。

    编号由 `render_markdown` 按实际段序动态分配，空段一省略后续编号就前移，
    写死编号会让断言随空段变化而脆断。
    """
    return any(head.endswith(name) for head in _headings(markdown))

#: 第八节真实脏值（`！` 与 `；` 连排）。
REAL_RISK_NOTICE = (
    "如果出现严重化脓、破溃渗出，请立即就医！；"
    "目前信息还不足以判断具体病因，建议到医院就诊评估。"
)

#: 第二节真实脏值（第三项多了三个空格的假嵌套）。
REAL_DIRECTION = (
    "- 持续性肢皮炎\n"
    "- 真菌感染引起的皮肤病（如股癣）\n"
    "   - 过敏导致的湿疹或丘疱疮等。"
)


class TestPunctuationTidying:
    """E5-②：句末标点后不带分隔符。"""

    def test_real_dirty_value(self):
        assert _tidy_punctuation(REAL_RISK_NOTICE) == (
            "如果出现严重化脓、破溃渗出，请立即就医！"
            "目前信息还不足以判断具体病因，建议到医院就诊评估。"
        )

    def test_mid_sentence_comma_is_kept(self):
        """句中顿号是内容，不是残留标点。"""
        assert _tidy_punctuation("红肿、疼痛") == "红肿、疼痛"

    def test_normal_sentence_untouched(self):
        assert (
            _tidy_punctuation("目前没有发现明确的危险信号。")
            == "目前没有发现明确的危险信号。"
        )

    def test_applied_by_clean_text(self):
        cleaned = _clean_text(REAL_RISK_NOTICE, "八、风险提示")
        assert "！；" not in cleaned
        assert cleaned.endswith("建议到医院就诊评估。")

    def test_repeated_same_mark_is_collapsed(self):
        assert _tidy_punctuation("请立即就医！！") == "请立即就医！"

    def test_different_marks_are_kept(self):
        """`？！` 是中文的强调连用，合并会改掉语气。"""
        assert _tidy_punctuation("怎么会？！") == "怎么会？！"


class TestListIndentFlattening:
    """E5-③：文本字段里的列表项不再假装嵌套。"""

    def test_real_dirty_value_is_flattened(self):
        assert _clean_text(REAL_DIRECTION, "二、初步分析方向") == (
            "- 持续性肢皮炎\n"
            "- 真菌感染引起的皮肤病（如股癣）\n"
            "- 过敏导致的湿疹或丘疱疮等。"
        )

    def test_inline_hyphen_untouched(self):
        """`血压 90-140` 里的 `-` 在行内，不是列表符号。"""
        assert _flatten_list_indent("血压 90-140") == "血压 90-140"

    def test_unindented_line_untouched(self):
        assert _flatten_list_indent("- 单层列表") == "- 单层列表"

    def test_markdown_heading_untouched(self):
        assert _flatten_list_indent("### 一、症状总结") == "### 一、症状总结"


class TestFifthSectionFallback:
    """E5-①：第五节的 `fused` 兜底（补上被漏掉的那一节）。"""

    @staticmethod
    def _answer(**overrides) -> FinalAnswer:
        base = {
            "symptom_summary": "大腿内侧皮肤发红瘙痒持续一两个月了",
            "analysis_direction": "- 持续性肢皮炎",
            "concerns": ["持续的红斑、脱屑或起泡等现象"],
            "missing_info": [],
            "suggested_exams": ["真菌镜检"],
            "care_advice": "建议观察变化。",
            "risk_notice": "如出现化脓、破溃渗出请立即就医。",
        }
        base.update(overrides)
        return FinalAnswer(**base)

    def test_empty_model_field_borrows_from_fusion(self):
        fused = FusionResult(missing_info=["症状持续时间", "既往用药情况"])
        sections = render_sections(self._answer(), fused, risk_level=1)
        assert sections["missing_info"] == ["症状持续时间", "既往用药情况"]

    def test_model_value_wins_when_present(self):
        """兜底只在为空时生效，不能覆盖模型自己写的内容。"""
        fused = FusionResult(missing_info=["症状持续时间"])
        sections = render_sections(
            self._answer(missing_info=["病程变化情况"]), fused, risk_level=1
        )
        assert sections["missing_info"] == ["病程变化情况"]

    def test_no_fusion_means_no_invention(self):
        """两侧都拿不到值就保持为空 —— 不编一条出来。"""
        sections = render_sections(self._answer(), None, risk_level=1)
        assert sections["missing_info"] == []

    def test_fallback_value_goes_through_same_cleaning(self):
        """兜底值也必须过同一条清洗链（`risk_notice` 兜底那条教训）。"""
        fused = FusionResult(missing_info=["需要补充的信息"])
        sections = render_sections(self._answer(), fused, risk_level=1)
        assert sections["missing_info"] == []

    def test_fallback_value_strips_section_title(self):
        fused = FusionResult(missing_info=["【五、建议补充的信息】有无接触新化妆品"])
        sections = render_sections(self._answer(), fused, risk_level=1)
        assert sections["missing_info"] == ["有无接触新化妆品"]

    def test_markdown_renders_the_fifth_section(self):
        fused = FusionResult(missing_info=["症状持续时间"])
        markdown = render_markdown(
            render_sections(self._answer(), fused, risk_level=1), risk_label="建议关注"
        )
        assert _heading_present(markdown, "建议补充的信息")
        assert "- 症状持续时间" in markdown


class TestSpecialtyBlockIsTidiedToo:
    """第三节「相关专科分析」也必须走收口。

    这一节是**原样搬运**专科话术，此前完全绕过清洗链 —— 与第五节漏掉 `fused`
    兜底是同一类"某条路径没接上"的不一致。
    """

    def test_specialty_block_text_is_tidied(self):
        sections = {
            "specialty_analysis": [
                {
                    "specialty_name": "皮肤科",
                    "summary": "考虑股癣！；建议面诊确认。",
                    "directions": ["   - 股癣"],
                    "exams": ["真菌镜检！！", "皮肤镜检查"],
                }
            ]
        }
        markdown = render_markdown(sections)
        assert "！；" not in markdown
        assert "！！" not in markdown
        assert "- 股癣" in markdown          # 假缩进被压平
        assert "   - 股癣" not in markdown


class TestSectionNumbersAreACrossLayerContract:
    """锁死**真正**要保证的不变量：编号连续，且两层同源。

    背景（2026-10-03 → 2026-10-04 修正）
    ----------------------------------
    原先这里锁的是「各节必须始终使用**契约编号**，不随前面有几段为空而位移」，
    理由是「编号写死在结果页 `result.js`、契约 `schemas/result.py`、标题剥离表
    `agent.py`，只改后端会让两个页面印出不同编号」。

    **那个理由经查证是误判**：
      - `schemas/result.py` 的编号只在字段 `description` 里，不参与渲染；
      - `agent.py:1297` 那两行是 `_PLACEHOLDER_EXAMS`（防 7B 抄模板的黑名单），
        与编号连续性无关；
      - 真正会印编号的**只有** `render_markdown`——问诊页直接渲染它的 markdown。

    所以原先"保持错位编号"换来的并不是"两页一致"，而只是"两页都跳号"。
    现在改为：编号由 `render_markdown` **唯一生成**、按实际段序连续递增；
    结果页改为消费同一份带号标题（`frontend/js/result.js` 读 `sections` 时
    由后端把带号标题一并给出）。两层同源 ⇒ 必然一致，且都不跳号。

    ⇒ 本类锁死的不变量更新为：**空段省略后编号连续、不跳号**。
    """

    @staticmethod
    def _answer_without_fifth() -> FinalAnswer:
        return FinalAnswer(
            symptom_summary="大腿内侧发红瘙痒",
            analysis_direction="- 持续性肢皮炎",
            concerns=["持续的红斑脱屑"],
            missing_info=[],
            suggested_exams=["真菌镜检"],
            care_advice="建议观察变化。",
            risk_notice="如出现化脓请立即就医。",
        )

    def test_empty_section_is_omitted_but_numbering_stays_continuous(self):
        markdown = render_markdown(
            render_sections(self._answer_without_fifth(), None, risk_level=1),
            risk_label="建议关注",
        )
        # 空段仍被省略（既定设计不变）
        assert not _heading_present(markdown, "建议补充的信息")
        # 但编号不跳号：剩下的节按实际顺序**连续**编号
        # （本用例无专科数据 ⇒ 第三节也空 ⇒ 后续同样前移）
        assert _headings(markdown) == [
            "一、症状总结",
            "二、初步分析方向",
            "三、可能需要进一步关注的问题",
            "四、建议检查",
            "五、就医建议",
            "六、风险提示",
        ]

    def test_numbering_matches_render_order_not_fixed_contract(self):
        """九段全满时，编号必须与九段式的规范顺序逐一对齐。

        这是"连续编号"不会破坏语义的护栏：只有在**中间有空段**时后续编号
        才前移；全满时编号必须回到规范位置。
        """
        markdown = render_markdown(
            render_sections(
                FinalAnswer(
                    symptom_summary="大腿内侧发红瘙痒",
                    analysis_direction="- 持续性肢皮炎",
                    concerns=["持续的红斑脱屑"],
                    missing_info=["有无接触新化妆品"],
                    suggested_exams=["真菌镜检"],
                    care_advice="建议观察变化。",
                    risk_notice="如出现化脓请立即就医。",
                ),
                FusionResult(
                    specialty_sections=[
                        {
                            "specialty": "ent_eye",
                            "summary": "大腿内侧发红、瘙痒，持续一两个月了",
                            "directions": ["湿疹"],
                        }
                    ]
                ),
                risk_level=1,
                specialty_names={"ent_eye": "五官科"},
            ),
            risk_label="建议关注",
        )
        assert _headings(markdown) == [
            "一、症状总结",
            "二、初步分析方向",
            "三、相关专科分析",
            "四、可能需要进一步关注的问题",
            "五、建议补充的信息",
            "六、建议检查",
            "七、就医建议",
            "八、风险提示",
        ]


class TestRiskNoticeJoiningDoesNotCreateBadPunctuation:
    """E5-② **治因**回归（2026-10-03 晚，端到端复测后补）。

    首版只做了出口归一（`_tidy_punctuation`），治标不治本：`_clean_text` 里
    先归一，`_clean_risk_notice` 的拼接**随后又把 `；` 补了回去** —— 端到端
    第八节照旧印 `！；`（`_probe_e5_single.out.txt`），落库的
    `analysis_results.sections.risk_notice` 里也是脏的
    （取证：`_probe_missing_info_db.py`）。

    根因：`_risk_notice_sentences` **只把 `。` 当句末标点**，于是以 `！`/`？`
    收尾的小句被判成「缺句末标点」，拼接时补出分隔符。

    ⚠ 本类刻意使用**真实落库值**（多小句 + 空行）。首版归因出错的原因正是
    复算时喂了单句值 —— 单句恰好绕过拼接分支，于是"复算通过"给出**错误的
    安全感**。回归用例必须覆盖真实形态。
    """

    #: 真实落库值（`analysis_results.sections.risk_notice`，逐字取自数据库）。
    REAL_MULTI_SENTENCE = (
        "如果出现严重化脓、破溃渗出，请立即就医！；"
        "\n\n"
        "目前信息还不足以判断具体病因，建议到医院就诊评估。"
    )

    #: 期望结果：`！；` 归一为 `！`，空行被拼句消化掉。
    EXPECTED = (
        "如果出现严重化脓、破溃渗出，请立即就医！"
        "目前信息还不足以判断具体病因，建议到医院就诊评估。"
    )

    @staticmethod
    def _clean(raw: str) -> str:
        return _clean_risk_notice(_clean_text(raw, _SECTION_TITLES["risk_notice"]))

    def test_real_multi_sentence_value(self):
        out = self._clean(self.REAL_MULTI_SENTENCE)
        assert "！；" not in out
        assert out == self.EXPECTED

    def test_joining_is_idempotent(self):
        """`_clean_risk_notice` 会被渲染层重复调用，必须幂等。"""
        once = self._clean(self.REAL_MULTI_SENTENCE)
        assert self._clean(once) == once

    def test_no_false_positive_on_legit_semicolon(self):
        """分号前**不是**句末标点时不得删（正常断句不能被误伤）。"""
        raw = "请尽快就医；如出现呼吸困难请立即急诊。"
        assert self._clean(raw) == raw

    def test_question_mark_counts_as_sentence_end(self):
        """`？` 与 `。` 同权：上一句是问句时不得再补分号。"""
        out = self._clean("出现这种情况要紧吗？\n\n建议尽快到医院就诊评估。")
        assert "？；" not in out
        assert out == "出现这种情况要紧吗？建议尽快到医院就诊评估。"

    def test_colon_case_still_gets_separator(self):
        """原设计目的仍然成立：冒号被当分隔符丢掉后，交界处仍要补 `；`。"""
        assert self._clean("请尽快就医：\n\n如出现呼吸困难请立即急诊。") == (
            "请尽快就医；如出现呼吸困难请立即急诊。"
        )

    def test_render_sections_output_is_clean(self):
        """落库字段（`sections['risk_notice']`）也必须是干净的。"""
        sections = render_sections(
            FinalAnswer(risk_notice=self.REAL_MULTI_SENTENCE), None, risk_level=1
        )
        assert "！；" not in sections["risk_notice"]
        assert sections["risk_notice"] == self.EXPECTED
