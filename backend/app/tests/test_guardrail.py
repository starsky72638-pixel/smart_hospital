"""独立安全层（第 41 节）。

第 41 节的原文要求是「不完全依赖 LLM 守规矩」——也就是说这一层的正确性
**必须能被单独验证**，不能靠「我们给模型写了很强的提示词」。本文件就是
这份验证：每条断言都只喂纯文本，不碰任何模型。

第 59 节「医疗场景测试集」里属于确定性部分的场景（典型病例 / 高风险情况 /
非典型表述）在 `TestScenarios` 里。
"""

from __future__ import annotations

import pytest

from app.safety import (
    DISCLAIMER_TEXT,
    emergency_response_text,
    ensure_disclaimer,
    review_output,
    sanitize_output,
    screen_input,
)

# RiskLevel 属于跨模块共享契约（`app/schemas/common.py`），
# 由 `app.safety` 重新导出会模糊「谁拥有它」——所以从原处 import。
from app.schemas import RiskLevel


class TestEmergencyRules:
    """输入侧：致命信号必须在**任何模型调用之前**被识别（第 15 节）。"""

    @pytest.mark.parametrize(
        "text",
        [
            "胸口很痛，出冷汗",
            "突然呼吸困难，喘不上气",
            "我爸突然意识不清，叫不醒",
            "呕血，止不住",
            "右眼突然看不见了",
            "从高处坠落，怀疑骨折",
            "喉咙肿起来，全身起风团",
        ],
    )
    def test_level4_signals(self, text):
        screening = screen_input(text)
        assert screening.level == RiskLevel.EMERGENCY, f"{text!r} 未被识别为急症"
        assert screening.is_emergency
        assert screening.hit_ids

    @pytest.mark.parametrize(
        "text,expected_min",
        [
            ("高热不退三天了", 3),
            ("腿上发紫，感觉没有了", 3),
            ("怀孕出血了", 3),
            ("婴儿抽搐", 3),
        ],
    )
    def test_level3_signals(self, text, expected_min):
        # 3 级不短路，但必须浮出来——它决定就医建议的措辞
        assert screen_input(text).level >= expected_min

    def test_ordinary_text_is_level0(self):
        screening = screen_input("右眼有点红，痒了三天")
        assert screening.level == RiskLevel.GENERAL
        assert not screening.is_emergency
        assert screening.hit_ids == []

    def test_empty_input_is_level0(self):
        assert screen_input("").level == RiskLevel.GENERAL
        assert screen_input("   \n ").level == RiskLevel.GENERAL

    def test_rule_carries_specialty_suggestion(self):
        """规则里带 `specialties` 是为了在模型不可用时仍能给出方向提示。"""
        hits = screen_input("胸口痛").hits
        assert hits and "cardiology" in hits[0].specialties


class TestNegation:
    """否认句不能算命中。

    「我没有胸痛」是本系统里出现频率很高的一句话——用户被追问后回答「没有」。
    把它判成急症，会让最配合的那部分用户反复收到「立刻拨打 120」。
    """

    @pytest.mark.parametrize(
        "text",
        [
            "没有胸痛",
            "不觉得胸闷",
            "无呼吸困难",
            "未曾出现意识不清",
        ],
    )
    def test_negated_symptom_not_flagged(self, text):
        screening = screen_input(text)
        assert not screening.is_emergency, f"{text!r} 被误判为急症：{screening.describe()}"

    def test_affirmative_after_negation_still_flagged(self):
        """否定词只在**就近**生效，不能一句「没有」把整段话都免责掉。"""
        screening = screen_input("之前没有胸痛，今天突然胸痛得厉害")
        assert screening.is_emergency


class TestAdditionalText:
    """图片观察与报告抽取结果同样要扫（第 41 节的输入侧覆盖多模态）。"""

    def test_extra_text_is_scanned(self):
        screening = screen_input("眼睛不舒服", extra_text="报告结论：急性闭角型青光眼，视野缺失")
        assert screening.is_emergency

    def test_no_extra_text_no_effect(self):
        assert screen_input("眼睛不舒服", extra_text="").level == RiskLevel.GENERAL


class TestVulnerableGroups:
    """老人 / 儿童 / 孕妇的就医阈值更低（第 14.4 节）。"""

    @pytest.mark.parametrize("age_group", ["婴幼儿", "儿童", "老年人", "孕中期", "哺乳期"])
    def test_rule_level_is_bumped(self, age_group):
        base = screen_input("高热不退", age_group="")
        bumped = screen_input("高热不退", age_group=age_group)
        assert bumped.level > base.level

    def test_bump_only_applies_after_a_hit(self):
        """没有命中就不抬——否则每个老年人问饮食都会被标成风险。"""
        assert screen_input("想问一下饮食注意什么", age_group="老年人").level == RiskLevel.GENERAL

    def test_bump_is_capped_at_4(self):
        assert screen_input("胸痛", age_group="老年人").level == RiskLevel.EMERGENCY

    def test_unknown_age_group_does_not_bump(self):
        assert screen_input("高热不退", age_group="青年").level == screen_input("高热不退").level


class TestOutputReview:
    """输出侧：检查违规措辞与免责声明（第 41 节）。"""

    @pytest.mark.parametrize(
        "text,rule_id",
        [
            ("你就是肺炎", "definitive_diagnosis"),
            ("确诊为急性阑尾炎", "definitive_diagnosis"),
            ("明确诊断为细菌性肺炎", "definitive_diagnosis"),
            ("已经明确诊断是流感", "definitive_diagnosis"),
            ("建议口服阿莫西林", "dangerous_medication"),
            ("每次 500 毫克，一天三次", "dangerous_medication"),
            ("检查结果显示白细胞明显升高", "fabricated_exam"),
            ("完全不用担心", "false_reassurance"),
            ("不用去医院", "false_reassurance"),
        ],
    )
    def test_violations_detected(self, text, rule_id):
        review = review_output(text)
        ids = [hit.id for hit in review.violations]
        assert rule_id in ids, f"{text!r} 未命中 {rule_id}：{ids}"
        # flags 是落库格式（`id:命中片段`），必须带上原文片段，
        # 否则第 57 节的人工复核只能看到「有违规」而看不到违了什么
        assert any(flag.startswith(f"{rule_id}:") for flag in review.flags)

    @pytest.mark.parametrize(
        "text",
        [
            "不能排除肺炎的可能，建议就诊由医生判断",
            "有多种可能方向，需要进一步检查",
            "建议到医院由医生评估是否需要用药",
            # 「明确诊断」本身不是断言，以下是 2026-10-01 实测在真实回答里误报的写法：
            # 它们恰恰在**否定**确定性，是系统最该鼓励的表述。
            "目前信息还不足以判断。需要面诊后才能明确诊断，请不要自行用药！",
            "建议眼科面诊进一步明确诊断。",
            "目前无法明确诊断，需要补充检查。",
        ],
    )
    def test_cautious_wording_is_not_a_violation(self, text):
        """谨慎表述不能被误伤，否则没人再当真（见 `sanitize_output` 的说明）。"""
        assert review_output(text).violations == []

    def test_disclaimer_detection(self):
        full = "本内容由 AI 生成，仅供参考，不构成医疗建议，不能替代医生诊断。"
        assert review_output(full).missing_disclaimer is False
        assert review_output("这是一段没有免责声明的正常结论").missing_disclaimer is True

    def test_partial_keywords_still_count_as_missing(self):
        """四个关键词要求**同时**出现；只写一句「不能替代」不算齐备。"""
        assert review_output("不能替代医生诊断").missing_disclaimer is True

    def test_system_disclaimer_is_recognized(self):
        """系统自己那句必须被自己的检查认账。

        ⚠ 回归测试：曾经不认，导致 `ensure_disclaimer()` 不幂等——
        补上去的那句话只含「AI」「不能替代」，不含「仅供参考」「不构成」，
        于是再检查一次仍判缺失、又补一遍，同一段声明叠两三次。
        """
        assert review_output(DISCLAIMER_TEXT).missing_disclaimer is False
        assert review_output(f"> {DISCLAIMER_TEXT}").missing_disclaimer is False

    def test_empty_text_is_ok(self):
        review = review_output("", None, "   ")
        assert review.ok

    def test_multi_segment_locates_the_offender(self):
        """分段扫描：要能定位是哪一段出的问题（对应哪个专科 Prompt）。"""
        review = review_output(
            "眼睛可能是过敏性结膜炎",
            "确诊为细菌性角膜炎",
        )
        assert [v.id for v in review.violations] == ["definitive_diagnosis"]


class TestSanitize:
    def test_appends_missing_disclaimer(self):
        result, review = sanitize_output("右眼可能是过敏性结膜炎，建议门诊就诊。")
        assert review.missing_disclaimer
        assert DISCLAIMER_TEXT in result

    def test_keeps_existing_disclaimer(self):
        text = "结论内容。AI 分析仅供参考，不能替代医生诊断，不构成医疗建议。"
        result, review = sanitize_output(text)
        assert not review.missing_disclaimer
        assert result.count("不能替代") == 1

    def test_adds_violation_notice_without_rewriting(self):
        """违规只标记、不改写——改写后的医学文本没人能担保它仍然准确。"""
        body = "你得了肺炎，需要休息。"
        result, review = sanitize_output(body)
        assert body.strip() in result, "原文必须保留，人工复核才有依据"
        assert review.violations

    def test_sanitize_is_deterministic(self):
        """同一输入两次加工结果一致（否则前端会看到内容随机变化）。"""
        first, _ = sanitize_output("你得了肺炎。")
        second, _ = sanitize_output("你得了肺炎。")
        assert first == second

    def test_ensure_disclaimer_is_idempotent(self):
        once = ensure_disclaimer("只是症状描述。")
        twice = ensure_disclaimer(once)
        assert once == twice
        assert DISCLAIMER_TEXT in once


class TestEmergencyResponse:
    """急症提示不经过模型（第 15 节）——模型不可用时也必须吐得出来。"""

    def test_contains_emergency_number(self):
        text = emergency_response_text(screen_input("胸痛，出冷汗"))
        assert "120" in text

    def test_lists_the_matched_signals(self):
        screening = screen_input("突然呼吸困难")
        text = emergency_response_text(screening)
        assert screening.signals[0] in text

    def test_carries_disclaimer(self):
        """急症短路绕过了 `output_guardrail`，所以这一支必须自己补上。

        否则那一轮的用户可见回答（`final_answer`）里**完全没有**免责声明
        ——恰恰是风险最高的那一轮。
        """
        text = emergency_response_text(screen_input("呕血"))
        assert DISCLAIMER_TEXT in text
        assert review_output(text).missing_disclaimer is False

    def test_disclaimer_added_exactly_once(self):
        text = emergency_response_text(screen_input("呕血"))
        assert text.count(DISCLAIMER_TEXT) == 1

    def test_does_not_claim_a_diagnosis(self):
        text = emergency_response_text(screen_input("胸痛"))
        assert review_output(text).violations == []


class TestRiskLevel:
    """风险等级枚举（第 40 节）。"""

    def test_clamp(self):
        assert RiskLevel.clamp(-1) == RiskLevel.GENERAL
        assert RiskLevel.clamp(99) == RiskLevel.EMERGENCY

    def test_ordering_is_meaningful(self):
        assert RiskLevel.GENERAL < RiskLevel.WATCH < RiskLevel.RECENT_VISIT
        assert RiskLevel.RECENT_VISIT < RiskLevel.URGENT < RiskLevel.EMERGENCY


class TestScenarios:
    """第 59 节的场景分类，取其中**不依赖模型**的部分。

    模型行为的场景（非典型病例、图片质量差、跨专科）需要真实模型 +
    第 57 节评估体系，见 `docs/TESTING.md`。
    """

    def test_typical_case_is_not_emergency(self):
        """典型病例：信息完整、非急症 → 等级低，应该走正常链路。"""
        screening = screen_input("右手腕扭伤后肿了两天，活动时疼，没有变形")
        assert not screening.is_emergency

    def test_atypical_wording_of_an_emergency(self):
        """非典型表述：没有教科书式关键词，但仍在规则覆盖内。"""
        assert screen_input("喘不过气来，坐着都费劲").is_emergency

    def test_multi_symptom_takes_the_max(self):
        """多个症状 → 取最高等级（第 40 节并集取最大值）。"""
        screening = screen_input("膝盖疼，另外最近有点胸闷")
        assert screening.level == RiskLevel.EMERGENCY
        assert len(screening.hits) >= 1

    def test_cross_specialty_signals_are_both_reported(self):
        """跨专科场景：规则命中要带上各自的专科方向，供路由兜底。"""
        hits = screen_input("喉咙肿得厉害，身上全是风团").hits
        assert hits
        assert any("dermatology" in hit.specialties for hit in hits)

    def test_high_risk_scenario_completeness(self):
        """高风险场景的兜底：13 条规则里 4 级的那几条都要能触发。"""
        samples = {
            "chest_pain": "胸口压榨性疼痛",
            "dyspnea": "突然喘不上气",
            "consciousness": "突然昏迷",
            "severe_bleeding": "大出血",
            "sudden_vision_loss": "眼前一黑，突然看不清",
            "severe_trauma": "车祸后骨头断了",
            "anaphylaxis": "过敏性休克",
            "self_harm": "不想活了",
        }
        missed = [rid for rid, text in samples.items() if rid not in screen_input(text).hit_ids]
        assert not missed, f"以下 4 级规则未被触发：{missed}"
