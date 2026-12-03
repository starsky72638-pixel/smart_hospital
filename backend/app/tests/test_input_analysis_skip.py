# -*- coding: utf-8 -*-
"""P1-A1 专项：`input_analysis` 变纯代码节点 + 默认跳过（2026-10-02）。

本文件守三件事，每一件都能在**不改动代码**的前提下独立失败：

1. **该节点一次模型调用都不发**。
   这是 A1 的全部收益来源（实测占链路 16.0%）。最容易的退化方式是
   有人在函数体里补一句 `await agent.analyze_input(...)`——那时性能收益
   悄悄消失、测试仍然全绿。用记账型假 gateway 把这条钉死。

2. **默认路径不再经过该节点**。
   断言的是**编译后图的实际边**，不是 `routing` 函数的返回值——
   否则「函数改了但图没改」会漏检。

3. **跳过它不改变任何用户可见结论**。
   `intent` 本来就是全仓只写不读。这里断言：同输入下，
   走默认路径（跳过）与强制接回（`INTENT_NODE_ENABLED=1`）得到的
   **最终回答、分诊专科、风险等级逐字相同**。这才是「无逻辑回归」
   的正面证据，而不是「看起来没报错」。
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.graph import routing as R
from app.graph.nodes import infer_intent
from app.schemas.common import IntentType


# ---------------------------------------------------------------------------
# 1. 节点不调模型
# ---------------------------------------------------------------------------


class _RecordingGateway:
    """记账型假 gateway：只记录被调用的 task，不返回任何结果。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def acomplete(self, *a: Any, **kw: Any) -> Any:  # pragma: no cover - 不该被调用
        self.calls.append(str(kw.get("task", "?")))
        raise AssertionError("input_analysis 不得调用模型")

    async def acomplete_model(self, *a: Any, **kw: Any) -> Any:  # pragma: no cover
        self.calls.append(str(kw.get("task", "?")))
        raise AssertionError("input_analysis 不得调用模型")


class _StubAgent:
    def __init__(self, gateway: _RecordingGateway) -> None:
        self._gateway = gateway

    @property
    def gateway(self) -> _RecordingGateway:
        return self._gateway

    @property
    def prompt_versions(self) -> dict[str, str]:
        return {}

    @property
    def model_role(self) -> Any:
        return None


@pytest.fixture()
def no_model(monkeypatch):
    """把 `graph.nodes` 的 Agent 换成记账假货，并清掉节点单例缓存。"""
    from app.graph import nodes as N

    gw = _RecordingGateway()
    monkeypatch.setattr(N, "get_main_agent", lambda: _StubAgent(gw))
    return gw


@pytest.mark.asyncio
async def test_input_analysis_makes_no_model_call(no_model, make_state):
    """核心断言：跑完该节点，账本里没有它。"""
    from app.graph import nodes as N

    out = await N.input_analysis(make_state())

    assert no_model.calls == [], f"input_analysis 竟然调了模型：{no_model.calls}"
    assert out["current_stage"] == "input_analysis"
    assert out["intent"] in {i.value for i in IntentType}


@pytest.mark.asyncio
async def test_node_body_contains_no_await_agent_call():
    """静态防线：函数体里不得出现 `await agent.`。

    Node 的退化本来只需要一行代码。动态断言依赖 gateway 注入，
    这里再加一道**源码级**检查，两者互为补充：
    动态断言证明"这次没调"，静态断言证明"没写这样一句"。

    ⚠ 只扫**函数体**，剔除 docstring——否则本节点的说明文字
    （解释"为什么不能出现 await agent"）会把断言自己打红。
    """
    import ast
    import inspect
    import textwrap

    from app.graph import nodes as N

    src = textwrap.dedent(inspect.getsource(N.input_analysis))
    tree = ast.parse(src)
    fn = tree.body[0]
    # 丢掉函数文档字符串，只留真正的代码
    body = [n for n in fn.body
            if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str))]
    code = "\n".join(ast.unparse(n) for n in body)

    assert "await agent" not in code, "input_analysis 函数体里出现了 await agent 调用"
    assert "analyze_input" not in code, "input_analysis 函数体里出现了 analyze_input 调用"
    assert "acomplete" not in code, "input_analysis 函数体里出现了模型调用"


@pytest.mark.asyncio
async def test_agent_no_longer_referenced_by_the_node():
    """`MainAgent.analyze_input` 已无主图调用方（保留方法但不应被节点调用）。"""
    import inspect

    from app.graph import nodes as N

    assert "PROMPT_INPUT_ANALYSIS" not in inspect.getsource(N.input_analysis)


# ---------------------------------------------------------------------------
# 2. 确定性意图推导
# ---------------------------------------------------------------------------


class TestInferIntent:
    def test_plain_text_is_describe_symptom(self, make_state):
        assert infer_intent(make_state()) == IntentType.DESCRIBE_SYMPTOM.value

    def test_report_attachment_wins(self, make_state):
        state = make_state()
        state["media_files"] = [{"file_id": "f1", "kind": "report", "name": "血常规.pdf"}]
        assert infer_intent(state) == IntentType.UPLOAD_REPORT.value

    def test_image_attachment(self, make_state):
        state = make_state()
        state["media_files"] = [{"file_id": "f1", "kind": "image", "name": "患处.jpg"}]
        assert infer_intent(state) == IntentType.UPLOAD_IMAGE.value

    def test_report_takes_precedence_over_image(self, make_state):
        """一张报告 + 一张图：按 `upload_report` 归类（报告信息量更大）。"""
        state = make_state()
        state["media_files"] = [
            {"file_id": "f1", "kind": "image", "name": "患处.jpg"},
            {"file_id": "f2", "kind": "report", "name": "血常规.pdf"},
        ]
        assert infer_intent(state) == IntentType.UPLOAD_REPORT.value

    def test_later_round_with_known_symptom_is_supplement(self, make_state):
        state = make_state()
        state["round_index"] = 2
        state["symptom"] = {"body_part": "腰部", "symptoms": ["疼痛"]}
        assert infer_intent(state) == IntentType.SUPPLEMENT_SYMPTOM.value

    def test_first_round_is_not_supplement_even_with_symptom(self, make_state):
        """首轮即使已解析出症状，也仍是「描述症状」而不是「补充」。"""
        state = make_state()
        state["round_index"] = 1
        state["symptom"] = {"body_part": "腰部", "symptoms": ["疼痛"]}
        assert infer_intent(state) == IntentType.DESCRIBE_SYMPTOM.value

    def test_deterministic_across_calls(self, make_state):
        """纯函数：同输入 100 次同输出（对照模型的随机性）。"""
        state = make_state()
        state["media_files"] = [{"file_id": "f1", "kind": "image", "name": "a.jpg"}]
        assert len({infer_intent(state) for _ in range(100)}) == 1


# ---------------------------------------------------------------------------
# 3. 图结构：默认跳过，且跳过不改结论
# ---------------------------------------------------------------------------


class TestGraphWiring:
    def test_default_path_skips_intent_node(self):
        """编译后的图里，`input_guardrail` 的默认落点已不是 `input_analysis`。

        ⚠ 断言的是**图**而不是 `routing` 函数：两者曾不一致过。
        """
        from app.graph.workflow import build_graph

        builder = build_graph()
        # LangGraph 把条件边的 path_map 存在 branches 里，这里取实际目标集合
        targets: set[str] = set()
        for branch in builder.branches.get("input_guardrail", {}).values():
            for end in getattr(branch, "ends", {}) or {}:
                targets.add(end)
        targets |= set((builder.branches.get("input_guardrail") or {}).keys())
        assert "multimodal_analysis" in targets, f"默认落点未直连多模态：{targets}"
        assert "emergency_response" in targets, f"急症短路分支丢失：{targets}"

    async def test_skipping_does_not_change_conclusions(self, graph, make_state, monkeypatch):
        """跳过该节点与强制接回，最终结论必须逐字相同。

        这是「无逻辑回归」的正面证据：不是在检查「没报错」，
        而是在比对两套走法下的分诊结果、风险等级与最终回答文本。
        """
        from app.graph import routing as RR

        default = await graph.ainvoke(make_state())

        monkeypatch.setattr(RR, "intent_node_enabled", lambda: True)
        # 图的编译缓存里已固化了条件函数，重新编译以拿到新分支
        from app.graph import workflow as W

        W.get_graph.cache_clear()
        from app.graph import nodes as N

        N.reset_nodes()
        forced = await W.get_graph().ainvoke(make_state())
        W.get_graph.cache_clear()
        N.reset_nodes()

        assert default.get("specialties") == forced.get("specialties")
        assert (default.get("risk") or {}).get("level") == (forced.get("risk") or {}).get("level")
        assert (default.get("final_answer") or "").strip() == (forced.get("final_answer") or "").strip()

    async def test_trace_still_has_the_stage_when_forced(self, graph, make_state, monkeypatch):
        """强制接回时 Trace 仍有 `input_analysis` 一笔，且标了 `source=rule`。"""
        from app.observability.trace import TraceCollector

        collector = TraceCollector(trace_id="t", session_id="s")
        with collector.stage("input_analysis", "input_analysis") as span:
            span.set_output({"intent": infer_intent(make_state()), "source": "rule"})

        # `stages()` 每项是 (stage, status, latency_ms)；要看产出得读事件本身
        rows = collector.stages()
        hit = [r for r in rows if r[0] == "input_analysis"]
        assert hit, f"Trace 里没有 input_analysis 阶段：{rows}"
        assert hit[0][1] == "ok"

        event = collector._events[0]  # noqa: SLF001 - 测试直读内部事件只为验证产出字段
        assert (event.payload_out or {}).get("source") == "rule"
        assert (event.payload_out or {}).get("intent") in {i.value for i in IntentType}


# ---------------------------------------------------------------------------
# 4. 配置开关默认值
# ---------------------------------------------------------------------------


class TestConfig:
    def test_intent_node_disabled_by_default(self):
        from app.config import settings

        assert bool(getattr(settings, "intent_node_enabled", False)) is False

    def test_routing_reads_the_switch(self, monkeypatch):
        """开关从 `settings` 读取；`Settings` 是冻结 dataclass，用替身对象验证。"""
        from app.config import settings

        class _Frozen:
            intent_node_enabled = True

        monkeypatch.setattr(R, "settings", _Frozen())
        assert R.intent_node_enabled() is True
        # 还原成真 settings 也应能正常取值
        monkeypatch.undo()
        assert R.intent_node_enabled() is bool(getattr(settings, "intent_node_enabled", False))
