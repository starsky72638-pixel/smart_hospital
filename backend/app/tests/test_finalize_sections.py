"""P1-b：finalize 第四/五/六节的代码层确定性装配。

被测对象是 `MainAgent.finalize` 里的一段覆盖逻辑（第 39 节）：

  模型返回 `FinalAnswer` 后，用融合层 `FusionResult` 的同名字段覆盖
  `concerns` / `missing_info` / `suggested_exams` 三个结构化列表字段，
  把「已知事实」从 finalize 的二次 LLM 生成手里收回代码。

这样做的三个动机：
  ① 这三段在融合层已经确定性产出，finalize 再生成一遍 = 重复 + 不一致；
  ② finalize 二次生成**绕过了 P1-a 的 suggested_exams 过滤**（跨科/占位回来）；
  ③ 把事实字段交给模型自由发挥，重蹈幻觉。

空值策略（严格代码事实原则）：
  fused 有值 → 用 fused；fused 为空 → 保持为空；**不回退模型生成结果**。

本测试通过 monkeypatch `MainAgent._complete` 返回一个「模型生成的 FinalAnswer」，
再断言 finalize 用 fused 覆盖了四/五/六节，而一/二/七/八节仍来自模型。
"""

from __future__ import annotations

from app.agents.main_agent.agent import MainAgent, build_main_agent
from app.schemas.agent_io import FinalAnswer, FusionResult


def _fusion(**overrides) -> FusionResult:
    """构造一个融合结果，四/五/六节给确定值，便于断言覆盖。"""
    base = {
        "symptom_summary": "融合层症状总结",
        "analysis_direction": "融合层分析方向",
        "concerns": ["融合层关注点A", "融合层关注点B"],
        "missing_info": ["融合层补充信息X"],
        "suggested_exams": ["裂隙灯检查", "眼底检查"],
        "care_advice": "融合层就医建议",
        "risk_notice": "融合层风险提示",
        "risk_level": 1,
    }
    base.update(overrides)
    return FusionResult(**base)


def _model_answer(**overrides) -> FinalAnswer:
    """模拟 finalize 模型「本会生成」的回答（四/五/六节是模型自由发挥）。"""
    base = {
        "symptom_summary": "模型症状总结",
        "analysis_direction": "模型分析方向",
        "concerns": ["模型关注点-幻觉"],
        "missing_info": ["模型补充信息-幻觉"],
        "suggested_exams": ["皮肤镜检查（跨科幻觉）"],
        "care_advice": "模型就医建议",
        "risk_notice": "模型风险提示",
    }
    base.update(overrides)
    return FinalAnswer(**base)


class TestFinalizeOverridesSections:
    """finalize 必须用 fused 覆盖四/五/六节。"""

    async def test_sections_equal_fused(self, monkeypatch):
        fused = _fusion()

        async def _fake_complete(self, *_a, **_k):  # noqa: ANN001, ANN002, ANN202
            return _model_answer()

        monkeypatch.setattr(MainAgent, "_complete", _fake_complete)
        agent = build_main_agent()
        answer = await agent.finalize(user_text="x", fused=fused)

        # 四/五/六节 = fused（覆盖成功）
        assert answer.concerns == ["融合层关注点A", "融合层关注点B"]
        assert answer.missing_info == ["融合层补充信息X"]
        assert answer.suggested_exams == ["裂隙灯检查", "眼底检查"]

    async def test_one_two_seven_eight_still_from_model(self, monkeypatch):
        """一/二/七/八节仍是自由文本，必须保持模型生成、不被覆盖。"""
        fused = _fusion()

        async def _fake_complete(self, *_a, **_k):  # noqa: ANN001, ANN002, ANN202
            return _model_answer()

        monkeypatch.setattr(MainAgent, "_complete", _fake_complete)
        agent = build_main_agent()
        answer = await agent.finalize(user_text="x", fused=fused)

        assert answer.symptom_summary == "模型症状总结"
        assert answer.analysis_direction == "模型分析方向"
        assert answer.care_advice == "模型就医建议"
        assert answer.risk_notice == "模型风险提示"


class TestEmptyFusedDoesNotFallback:
    """fused 为空时，四/五/六节保持为空，绝不回退模型生成内容。"""

    async def test_empty_sections_stay_empty(self, monkeypatch):
        fused = _fusion(concerns=[], missing_info=[], suggested_exams=[])

        async def _fake_complete(self, *_a, **_k):  # noqa: ANN001, ANN002, ANN202
            # 模型「本会」给出幻觉内容，但必须被空覆盖
            return _model_answer()

        monkeypatch.setattr(MainAgent, "_complete", _fake_complete)
        agent = build_main_agent()
        answer = await agent.finalize(user_text="x", fused=fused)

        assert answer.concerns == []
        assert answer.missing_info == []
        assert answer.suggested_exams == []

    async def test_none_fused_keeps_model(self, monkeypatch):
        """fused 为 None（融合层完全没产物）时，不做覆盖，模型结果原样保留。

        这是降级语义：finalize 不该因为 fused 缺失而把四/五/六节清空。
        """

        async def _fake_complete(self, *_a, **_k):  # noqa: ANN001, ANN002, ANN202
            return _model_answer()

        monkeypatch.setattr(MainAgent, "_complete", _fake_complete)
        agent = build_main_agent()
        answer = await agent.finalize(user_text="x", fused=None)

        assert answer.concerns == ["模型关注点-幻觉"]
        assert answer.suggested_exams == ["皮肤镜检查（跨科幻觉）"]


class TestP1aFilterFeedsIntoFinal:
    """P1-a 过滤后的 suggested_exams 必须原样进入 finalize 的最终展示字段。"""

    async def test_filtered_exams_flow_through(self, monkeypatch):
        # 模拟：融合层经过 P1-a 过滤后，suggested_exams 已剔除了跨科项
        filtered_exams = ["裂隙灯检查"]  # 皮肤镜检查已被 P1-a 剔除
        fused = _fusion(suggested_exams=filtered_exams)

        async def _fake_complete(self, *_a, **_k):  # noqa: ANN001, ANN002, ANN202
            # 模型二次生成时又「变出」跨科项，必须被 filtered_exams 覆盖掉
            return _model_answer(suggested_exams=["皮肤镜检查", "裂隙灯检查"])

        monkeypatch.setattr(MainAgent, "_complete", _fake_complete)
        agent = build_main_agent()
        answer = await agent.finalize(user_text="x", fused=fused)

        assert answer.suggested_exams == ["裂隙灯检查"]
        assert "皮肤镜检查" not in answer.suggested_exams
