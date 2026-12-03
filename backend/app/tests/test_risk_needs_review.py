"""契约层一致性标记 `needs_review`（2026-10-01 P0-B2）。

由来：8170（慢性夜间右侧腰肾区痛）模型判 4 级，而规则层 `rule_level=0`；
并且该结论在「提示词 1.0.0 / 1.1.0 × JSON 字段序 A / B」**四种组合下全部为 4**
⇒ 提示词层与 schema 顺序层都不是它的解，属模型对该输入的稳定判断偏差。

处置原则（用户裁决）：**只标记，不改判级**。第 41 节要求模型层与规则层两路
独立判断，按规则层强行降级会改写失败语义、带来漏诊侧风险。

⚠ 这些用例必须**跑到节点级**（不能只单测 helper）：最容易出的错是
「标记被下游覆盖」——`risk_screening → emergency_response` 这条路径会再调一次
`merged_with_rule()`，标记若不在那里透传，落到最终状态里就没了。
"""

from __future__ import annotations

import pytest

from app.graph.nodes import _unmatched_emergency_signals
from app.models.gateway import ModelGateway, _schema_payload
from app.schemas import RiskAssessment, RiskLevel

#: 与 8170 同类：慢性病程、无急症关键词，规则层 13 条一条都不命中
NO_RULE_HIT_TEXT = (
    "晚上睡觉到半夜右边肾部痛，去年11月份开始，像扭到腰一样痛，"
    "起来过一段时间也不觉得痛，前几年有腰椎盘突出，腰椎3-5节增生"
)
#: 规则层 3 级（limb_neurovascular），不会在 input_guardrail 短路
RULE_LEVEL3_TEXT = "小腿发紫冰凉，使不上劲，已经三天了"


def _override_risk(monkeypatch, assessment: RiskAssessment) -> list[str]:
    """只替换 `risk_analysis` 的返回，其余任务走原实现（mock 提供商）。"""
    original = ModelGateway.acomplete_model
    seen: list[str] = []

    async def _selective(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        if kwargs.get("task") == "risk_analysis":
            seen.append("risk_analysis")
            return assessment.model_copy(deep=True)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(ModelGateway, "acomplete_model", _selective)
    return seen


def _emergency(signals: list[str], level: int = 4) -> RiskAssessment:
    return RiskAssessment(
        level=level,
        is_emergency=level >= RiskLevel.EMERGENCY,
        needs_immediate_care=level >= RiskLevel.URGENT,
        signals=signals,
        rationale="模型给出的判断依据",
    )


class TestUnmatchedHelper:
    """纯函数边界：`signals` 能否对上已知危险类别。"""

    @pytest.mark.parametrize(
        "signals",
        [[], [""], ["  "], ["长期腰部疼痛"], ["晚上睡觉后半夜右边肾脏部痛"]],
    )
    def test_no_known_category_matches(self, signals):
        assert _unmatched_emergency_signals(signals) is True

    @pytest.mark.parametrize(
        "signals",
        [["咯血"], ["呼吸困难"], ["突然看不清"], ["抽搐"], ["大出血"]],
    )
    def test_known_category_matches(self, signals):
        assert _unmatched_emergency_signals(signals) is False


class TestContractReviewFlag:
    async def test_emergency_without_any_evidence_is_flagged(
        self, graph, make_state, monkeypatch
    ):
        """8170 型：模型判 4 级、规则层与 signals 都印证不了 → 标记待复核，等级不动。"""
        seen = _override_risk(monkeypatch, _emergency(["长期腰部疼痛"]))
        final = await graph.ainvoke(make_state(user_text=NO_RULE_HIT_TEXT))

        assert seen == ["risk_analysis"], "风险模型必须真的被调用，否则测的是短路逻辑"
        assert int(final["risk"]["level"]) == int(RiskLevel.EMERGENCY), (
            "契约层标记不允许改变判级"
        )
        assert final["risk"]["needs_review"] is True, (
            "缺少印证却打了 4 级，必须被标记待复核（否则会静默短路全部专科分析）"
        )
        assert final["finished"] is True

    async def test_emergency_supported_by_rule_layer_is_not_flagged(
        self, graph, make_state, monkeypatch
    ):
        """规则层已命中危险类别时，即使模型也说 4 级，也不该标记。"""
        seen = _override_risk(monkeypatch, _emergency(["肢体发凉发紫"]))
        final = await graph.ainvoke(make_state(user_text=RULE_LEVEL3_TEXT))

        assert seen == ["risk_analysis"]
        # ⚠ 不能断言 rule_risk_level == 3：走到 emergency_response 时它会被
        #   连同合并后的等级一起写回 4（见 nodes.py::emergency_response 的说明）。
        #   要证明"规则层确实参与了"，看的是 rule_hits / rule_signals。
        assert int(final["rule_risk_level"]) >= int(RiskLevel.URGENT)
        assert final["risk"]["rule_hits"], "规则层应当留下命中记录"
        assert int(final["risk"]["level"]) >= int(RiskLevel.EMERGENCY)
        assert final["risk"]["needs_review"] is False

    async def test_emergency_with_matching_signal_is_not_flagged(
        self, graph, make_state, monkeypatch
    ):
        """规则层没命中，但模型自称的信号确实属于已知危险类别 → 不标记。"""
        seen = _override_risk(monkeypatch, _emergency(["咯血"]))
        final = await graph.ainvoke(make_state(user_text=NO_RULE_HIT_TEXT))

        assert seen == ["risk_analysis"]
        assert final["risk"]["needs_review"] is False

    async def test_low_level_is_never_flagged(self, graph, make_state, monkeypatch):
        _override_risk(monkeypatch, _emergency(["长期腰部疼痛"], level=1))
        final = await graph.ainvoke(make_state(user_text=NO_RULE_HIT_TEXT))
        assert final["risk"]["needs_review"] is False


class TestSchemaContractUnchanged:
    """本改动**不得**改变模型面契约，否则 1.1.0 的复现基线全部失效。"""

    def test_grammar_properties_are_unchanged(self):
        props = _schema_payload(RiskAssessment)["properties"]
        assert list(props) == [
            "level",
            "is_emergency",
            "needs_immediate_care",
            "signals",
            "rationale",
        ], "框架字段必须被 grammar 剔除；property 顺序也不能变（grammar 会强制顺序）"

    def test_needs_review_is_a_framework_field(self):
        assert "needs_review" in RiskAssessment._framework_fields
        assert "needs_review" not in _schema_payload(RiskAssessment)["properties"], (
            "标记位不能下发给模型——那会给模型面契约多加一个 required 布尔位"
        )
        assert "needs_review" not in _schema_payload(RiskAssessment)["required"]

    def test_merged_with_rule_propagates_the_flag(self):
        flagged = RiskAssessment(level=4, signals=["长期腰痛"], needs_review=True)
        merged = flagged.merged_with_rule(RiskLevel.EMERGENCY, ["呼吸困难"])
        assert merged.needs_review is True, (
            "emergency_response 会再合并一次；丢了标记，risk_screening 打的标就白打了"
        )

    def test_default_is_false(self):
        assert RiskAssessment().needs_review is False
