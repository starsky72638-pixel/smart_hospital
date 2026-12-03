"""降级必须在用户可见的响应里体现。

事故背景（2026-10-03）：复核演示截图时发现，正文其实是兜底拼接
（「本次未能完成各专科意见的综合整理」），但 `ChatResponse` 里**没有任何
字段**说明这一轮降级了。看图与做演示的人无从分辨「系统正常工作」与「系统
降级」，于是把兜底产物当成了模型水平，据此判断「这套系统不行」。

修法只做搬运：降级点原本就用 `span.set_output({"degraded": True, ...})`
记进了 trace（`graph/nodes.py` 共 8 处），现在把它列进响应 —— 不新增第二处
降级判断，避免出现两个口径。
"""

from __future__ import annotations

from app.observability.trace import TraceCollector
from app.services.agent_service import TurnOutcome
from app.services.conversation_service import ConversationService


def _outcome(*degraded_stages: str) -> TurnOutcome:
    trace = TraceCollector(trace_id="t-degraded")
    for stage in degraded_stages:
        trace.record(
            stage=stage,
            node="node",
            status="ok",
            payload_out={"degraded": True, "error": "boom"},
        )
    return TurnOutcome(
        state={}, trace=trace, trace_id="t-degraded", session_id="s-1"
    )


class TestDegradedIsVisibleInResponse:
    """`ConversationService._to_response` 把 trace 上的降级标记搬进契约。"""

    def test_healthy_run_is_not_flagged(self):
        resp = ConversationService()._to_response(_outcome())
        assert resp.degraded is False
        assert resp.degraded_stages == []
        assert resp.degraded_stage_labels == []

    def test_degraded_run_is_flagged(self):
        resp = ConversationService()._to_response(_outcome("result_fusion"))
        assert resp.degraded is True
        assert resp.degraded_stages == ["result_fusion"]

    def test_labels_are_chinese_and_parallel_to_keys(self):
        resp = ConversationService()._to_response(_outcome("result_fusion"))
        # 中文名保证接口自解释；英文 key 不裸露在展示字段里
        assert resp.degraded_stage_labels == ["正在综合各专科意见"]
        assert "result_fusion" not in resp.degraded_stage_labels
        assert len(resp.degraded_stage_labels) == len(resp.degraded_stages)

    def test_every_degraded_stage_is_listed(self):
        resp = ConversationService()._to_response(
            _outcome("result_fusion", "risk_screening")
        )
        assert resp.degraded_stages == ["result_fusion", "risk_screening"]
        assert len(resp.degraded_stage_labels) == 2

    def test_plain_payload_does_not_trigger_flag(self):
        """只有 `payload_out["degraded"]` 为真才算 —— 别把普通 payload 当降级。"""
        trace = TraceCollector(trace_id="t")
        trace.record(
            stage="result_fusion",
            node="n",
            status="ok",
            payload_out={"sections": ["dermatology"]},
        )
        outcome = TurnOutcome(state={}, trace=trace, trace_id="t", session_id="s")
        resp = ConversationService()._to_response(outcome)
        assert resp.degraded is False
        assert resp.degraded_stages == []
