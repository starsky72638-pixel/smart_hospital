"""前端思考链展开区的内容（`graph/stage_digest.py` + `StageEvent.digest`）。

这批用例守两条线：

1. **不编造**：拿不到真实字段值就必须少输出，绝不允许出现占位符、
   示例文案或「（略）」——那正是前端版的「示例值照抄」。
2. **不越界**：摘要里不能出现模型的内部推理（第 46 节）。
   风险节点的 `rationale` 是这条线的具体试金石：它只喂下游模型，
   从未面向用户，所以**不该**出现在摘要里。
"""

from __future__ import annotations

import pytest

from app.graph import stage_digest as D
from app.schemas.agent_io import SpecialistResult
from app.schemas.result import StageEvent
from app.schemas.symptom import SymptomProfile


class TestSymptomDigest:
    def test_renders_real_fields(self) -> None:
        profile = SymptomProfile(
            body_part="右眼",
            symptoms=["发红", "瘙痒"],
            duration="三天",
            accompanying=["分泌物增多"],
        )
        text = D.symptom_digest(profile)
        assert "发病部位：右眼" in text
        assert "主要症状：发红、瘙痒" in text
        assert "持续时间：三天" in text
        assert "伴随症状：分泌物增多" in text

    def test_empty_profile_yields_empty_digest(self) -> None:
        """什么都没抽到时**整步无展开区**，不留空壳。"""
        assert D.symptom_digest(SymptomProfile()) == ""

    def test_absent_field_is_omitted_not_placeholdered(self) -> None:
        text = D.symptom_digest(SymptomProfile(body_part="左膝"))
        assert "发病部位：左膝" in text
        # 没有「持续时间：」「主要症状：」这类空标签行
        assert "持续时间" not in text
        assert "主要症状" not in text

    def test_accepts_plain_dict(self) -> None:
        """节点有时拿到的是 `model_dump()` 后的 dict，两条路都要通。"""
        text = D.symptom_digest({"body_part": "后颈", "symptoms": ["瘙痒"]})
        assert "发病部位：后颈" in text

    def test_no_info_value_does_not_take_a_line(self) -> None:
        """实测（2026-10-03）：模型会给 `time_pattern` 直接填「无」。"""
        text = D.symptom_digest(
            SymptomProfile(body_part="眼睛", time_pattern="无", trend="不详")
        )
        assert "发病部位：眼睛" in text
        assert "时间特点" not in text
        assert "变化趋势" not in text

    def test_filtering_is_limited_to_descriptive_fields(self) -> None:
        """「无」在风险侧是**结论**，不能被同一套过滤掉。"""
        risk = D.risk_digest(
            final_level=0, model_level=0, rule_level=0, rule_signals=[]
        )
        assert "规则层命中信号：无" in risk


class TestMediaDigest:
    def test_labels_images_and_reports_separately(self) -> None:
        text = D.media_digest(
            [
                {"kind": "image", "observation": "结膜轻度充血", "quality": "清晰"},
                {"kind": "report", "observation": "血常规未见明显异常"},
            ]
        )
        assert "图 1：结膜轻度充血（清晰度：清晰）" in text
        assert "报告 1：血常规未见明显异常" in text

    def test_falls_back_to_summary_when_no_per_item_observation(self) -> None:
        text = D.media_digest([], summary="本次上传的图片未能完成分析。")
        assert "观察小结：本次上传的图片未能完成分析。" in text

    def test_no_content_at_all_yields_empty(self) -> None:
        assert D.media_digest([], "") == ""


class TestRiskDigest:
    def test_shows_level_label_and_both_sides(self) -> None:
        text = D.risk_digest(
            final_level=3,
            model_level=3,
            rule_level=3,
            rule_signals=["呼吸困难"],
            model_signals=["呼吸困难"],
        )
        assert "风险等级：Level 3（需要尽快就医）" in text
        assert "规则层命中信号：呼吸困难" in text
        assert "模型初筛 Level 3 / 规则层 Level 3" in text

    def test_no_rule_signal_says_none_instead_of_omitting(self) -> None:
        """「规则层一条都没命中」是**结论**，必须显式说出来，不能留空行。"""
        text = D.risk_digest(
            final_level=0,
            model_level=0,
            rule_level=0,
            rule_signals=[],
            model_signals=[],
        )
        assert "规则层命中信号：无" in text

    def test_model_only_signal_is_not_reported_as_a_rule_hit(self) -> None:
        """实测回归（2026-10-03）：Level 0 却有模型自提的信号。

        以前把两侧合成一行写成「命中危险信号：视力突然改变」，读起来像
        「规则层命中了却没升等级」。分开列之后陈述才自洽：
        规则层无命中，是模型自己提了一条。
        """
        text = D.risk_digest(
            final_level=0,
            model_level=0,
            rule_level=0,
            rule_signals=[],
            model_signals=["视力突然改变"],
        )
        assert "规则层命中信号：无" in text
        assert "模型提示信号：视力突然改变" in text
        assert "命中危险信号" not in text

    def test_degraded_path_does_not_claim_a_model_level(self) -> None:
        """模型侧没跑成时只报规则层，不给一个模型根本没给出的等级。"""
        text = D.risk_digest(
            final_level=2, rule_level=2, rule_signals=["意识异常"]
        )
        assert "风险等级：Level 2" in text
        assert "两侧判级" not in text
        assert "模型提示信号" not in text

    def test_never_leaks_free_text_rationale(self) -> None:
        """第 46 节：`rationale` 是喂下游模型的判断依据，不进面向用户的摘要。"""
        sentinel = "因为患者提到夜间加重所以我认为"
        text = D.risk_digest(
            final_level=1, model_level=1, rule_level=0, rule_signals=[]
        )
        assert sentinel not in text
        # 摘要里出现的必须是结构化标签，不是自由段落
        for line in text.splitlines():
            assert "：" in line


class TestDispatchDigest:
    def test_maps_agent_key_back_to_chinese_name(self) -> None:
        """派发用的是 Agent key，界面要显示中文专科名。"""
        text = D.dispatch_digest(
            ["ent_eye", "dermatology"], {"ent_eye": "眼部症状为主"}, ""
        )
        assert "已推荐专科：五官科、皮肤科" in text
        assert "五官科 分诊依据：眼部症状为主" in text
        assert "ent_eye" not in text

    def test_unmatched_reason_surfaced_when_nothing_selected(self) -> None:
        text = D.dispatch_digest([], {}, "症状过于笼统，无法定位专科。")
        assert "未匹配原因：症状过于笼统，无法定位专科。" in text

    def test_nothing_at_all_yields_empty(self) -> None:
        assert D.dispatch_digest([], {}, "") == ""


class TestSpecialtyDigest:
    def test_renders_directions_and_exams(self) -> None:
        result = SpecialistResult(
            specialty="ent_eye",
            specialty_name="五官科",
            symptoms_summary="右眼红痒伴分泌物增多",
            possible_directions=["过敏性结膜炎", "细菌性结膜炎"],
            suggested_exams=["裂隙灯检查"],
            status="ok",
        )
        text = D.specialty_digest(result)
        assert "症状归纳：右眼红痒伴分泌物增多" in text
        assert "可能性方向：过敏性结膜炎、细菌性结膜炎" in text
        assert "建议检查：裂隙灯检查" in text

    def test_empty_result_yields_empty(self) -> None:
        assert D.specialty_digest(SpecialistResult(specialty="ent_eye")) == ""


class TestSpecialtyDigestMustReadScrubbedData:
    """回归：摘要必须读**清洗后**的专科结果（2026-10-03 实测踩到过）。

    无附件时 `media_hallucination_guard` 会把「图片不清晰，无法看清边界」
    从 `uncertainties` 里摘掉。若摘要仍读原始结果，这句会重新出现在前端
    ——本轮没有图，界面却写着「看不清图」，与答复正文自相矛盾。
    """

    RAW = {
        "specialty": "dermatology",
        "specialty_name": "皮肤科",
        "status": "ok",
        "urgency": 0,
        "symptoms_summary": "眼周红斑伴瘙痒",
        "possible_directions": ["剥脱性皮炎"],
        "uncertainties": ["图片不清晰，无法看清边界。需要医生面诊才能明确诊断"],
        "suggested_exams": ["皮肤镜检查"],
    }

    def test_scrubbed_uncertainty_never_reaches_the_digest(self) -> None:
        from app.graph.media_hallucination_guard import scrub_specialist_result

        cleaned = scrub_specialist_result(self.RAW, has_media=False)
        text = D.specialty_digest(cleaned)
        assert "图片不清晰" not in text
        # 真实结论仍在，说明不是「整段被砍掉」而是精确摘除
        assert "可能性方向：剥脱性皮炎" in text

    def test_unscrubbed_would_leak(self) -> None:
        """对照：直接拿原始结果确实会漏出去——这就是当初的 bug。"""
        assert "图片不清晰" in D.specialty_digest(self.RAW)

    def test_with_media_the_observation_is_kept(self) -> None:
        """有附件时「看不清」是合法观察，不能被摘掉。"""
        from app.graph.media_hallucination_guard import scrub_specialist_result

        cleaned = scrub_specialist_result(self.RAW, has_media=True)
        assert "图片不清晰" in D.specialty_digest(cleaned)


class TestPlaceholderLeakGuard:
    """回归（2026-10-03 真实链路）：模型照抄提示词示例值时的兜底。

    摘要必须复用 `answer.is_placeholder_text` 的**同一口径**，否则会出现
    「最终答复干净、前端界面还印着示例文案」。以下每个用例都对着一处
    现役提示词里的示例原文（注释标了行号）。
    """

    def test_specialty_direction_placeholder_is_dropped(self) -> None:
        """`prompts/specialist/ent_eye.md:81` → `["可能涉及的疾病方向"]`。"""
        result = SpecialistResult(
            specialty="ent_eye",
            symptoms_summary="两只眼睛四周红痒",
            possible_directions=["可能涉及的方向"],
            status="ok",
        )
        text = D.specialty_digest(result)
        assert "可能性方向" not in text
        # 真实字段仍在 —— 说明是精确过滤，不是整段被砍
        assert "症状归纳：两只眼睛四周红痒" in text

    def test_fusion_prompt_example_is_dropped(self) -> None:
        """`prompts/main_agent/fusion.md:101` → `["该专科给出的可能方向"]`。"""
        result = SpecialistResult(
            specialty="dermatology",
            possible_directions=["该专科给出的可能方向", "剥脱性皮炎"],
            suggested_exams=["该专科建议的检查", "皮肤镜检查"],
            status="ok",
        )
        text = D.specialty_digest(result)
        assert "可能性方向：剥脱性皮炎" in text
        assert "建议检查：皮肤镜检查" in text

    def test_symptom_list_placeholder_is_dropped(self) -> None:
        text = D.symptom_digest(
            {
                "body_part": "右眼",
                "symptoms": ["待补充"],
                "accompanying": ["分泌物增多"],
            }
        )
        assert "主要症状" not in text
        assert "伴随症状：分泌物增多" in text

    def test_media_observation_placeholder_is_dropped(self) -> None:
        assert D.media_digest([{"kind": "image", "observation": "（未识别）"}]) == ""

    def test_dispatch_reason_placeholder_is_dropped(self) -> None:
        """`fusion.md` 的 `概括用户主诉` 类任务描述同样不许出现在分诊依据里。"""
        text = D.dispatch_digest(["dermatology"], {"dermatology": "概括用户主诉"}, "")
        assert "已推荐专科：皮肤科" in text
        assert "分诊依据" not in text

    def test_model_signal_schema_tail_is_dropped(self) -> None:
        """`prompts/main_agent/risk_review.md:41` 的示例尾句。"""
        text = D.risk_digest(
            final_level=0,
            model_level=0,
            rule_level=0,
            rule_signals=[],
            model_signals=["复核后确认的危险信号，没有则空数组"],
        )
        assert "模型提示信号：无" in text
        assert "没有则空数组" not in text

    def test_rule_signals_are_never_placeholder_filtered(self) -> None:
        """规则层信号是**代码常量**，被过滤成「无」就是一句假话。"""
        text = D.risk_digest(
            final_level=3, model_level=3, rule_level=3, rule_signals=["呼吸困难"]
        )
        assert "规则层命中信号：呼吸困难" in text


class TestFusionDigestExcludesConflicts:
    """`FusionResult.conflicts` 只喂下游模型，不是面向用户的交付物。

    证据：`answer.render_sections()` 的返回键里没有 conflicts；唯一的消费点
    是 `agents/main_agent/agent.py:1203` 的 `_fusion_block()`（拼给
    risk_review / final_answer 节点当上下文）。故它与 `RiskAssessment.rationale`
    同理，**不能**出现在前端摘要里（模块头部第 1 条）。
    """

    def test_signature_has_no_conflicts_parameter(self) -> None:
        import inspect

        assert "conflicts" not in inspect.signature(D.fusion_digest).parameters

    def test_no_conflict_label_ever_rendered(self) -> None:
        text = D.fusion_digest(sections=["皮肤科", "五官科"], risk_level=0)
        assert "分歧" not in text
        assert "纳入专科：皮肤科、五官科" in text
        assert "融合后等级：Level 0" in text


class TestLimits:
    def test_long_value_is_clipped(self) -> None:
        text = D.symptom_digest({"body_part": "部" * 400})
        assert "…" in text
        assert len(text) < 400

    def test_long_list_is_capped_with_count(self) -> None:
        text = D.symptom_digest({"symptoms": [f"症状{i}" for i in range(9)]})
        assert "等 9 项" in text
        assert "症状8" not in text

    def test_total_digest_is_bounded(self) -> None:
        text = D.symptom_digest(
            {
                "body_part": "部" * 200,
                "symptoms": ["状" * 100] * 5,
                "duration": "久" * 200,
                "severity": "重" * 200,
                "trend": "升" * 200,
            }
        )
        assert len(text) <= D.MAX_DIGEST_CHARS


class TestStageEventContract:
    def test_digest_defaults_to_empty(self) -> None:
        """新增字段必须向后兼容：老调用方不传也是合法事件。"""
        event = StageEvent(stage="finalize", label="正在整理结果")
        assert event.digest == ""
        assert event.status == "running"

    def test_digest_round_trips_through_model_dump(self) -> None:
        """SSE 推的就是 `model_dump()` 的结果，字段必须真的落在里面。"""
        payload = StageEvent(
            stage="symptom_extraction",
            label="正在整理症状信息",
            status="done",
            digest="发病部位：右眼",
        ).model_dump()
        assert payload["digest"] == "发病部位：右眼"
        assert set(payload) >= {"stage", "label", "status", "detail", "digest"}


class TestNeverPlaceholders:
    """整模块的底线：任何输入都不产生占位符/示例文案。"""

    BANNED = ("示例", "xxxx", "（略）", "TODO", "占位", "尚未获取到有效症状信息")

    @pytest.mark.parametrize(
        "text",
        [
            D.symptom_digest(SymptomProfile()),
            D.symptom_digest(SymptomProfile(body_part="右眼")),
            D.media_digest([], ""),
            D.risk_digest(final_level=0),
            D.followup_digest([], []),
            D.dispatch_digest([], {}, ""),
            D.fusion_digest(sections=[], unavailable=[], risk_level=None),
        ],
    )
    def test_no_banned_tokens(self, text: str) -> None:
        for token in self.BANNED:
            assert token not in text
