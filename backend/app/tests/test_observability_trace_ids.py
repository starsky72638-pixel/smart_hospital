"""P0 护栏：日志关联 ID 必须真的绑定（trace_id / session_id）。

背景（2026-09-28 实测发现的既有缺口）
------------------------------------
`logging_config.LOG_FORMAT` 里一直有 `%(trace_id)s` 与 `%(session_id)s` 两列，
但**这两个 contextvar 从未被 set 过**——全仓只有 `request_id_var` 在 FastAPI
中间件里被赋值。于是 app.log 里这两列恒为 `-`，P0 新增的模型调用账本
（`logs/model_calls.jsonl`）也无法与节点日志按同一次问诊对齐。

修复方式是让 `trace_context` / `bind_trace` 在建立时一并绑定这两个 contextvar。
这里断言的是**实际读到的值**，并且钉住「退出后必须还原」——否则一次问诊的 ID
会泄漏给同一任务里的后续请求，把日志串成错误的链。
"""

from __future__ import annotations

from app.logging_config import session_id_var, trace_id_var
from app.observability.trace import TraceCollector, bind_trace, current_trace, trace_context


def test_trace_context_binds_log_ids():
    assert trace_id_var.get() == "-"
    assert session_id_var.get() == "-"

    with trace_context("t-123", "s-456") as collector:
        assert trace_id_var.get() == "t-123"
        assert session_id_var.get() == "s-456"
        assert current_trace() is collector

    # 退出后必须还原：否则下一个请求的日志会挂上上一个问诊的 ID
    assert trace_id_var.get() == "-"
    assert session_id_var.get() == "-"


def test_bind_trace_binds_log_ids_from_collector():
    collector = TraceCollector("t-abc", "s-def")
    with bind_trace(collector):
        assert trace_id_var.get() == "t-abc"
        assert session_id_var.get() == "s-def"
    assert trace_id_var.get() == "-"
    assert session_id_var.get() == "-"


def test_empty_ids_do_not_overwrite_default():
    """空串不绑定：空白列比 `-` 更难看出「没绑上」。"""
    with trace_context("", ""):
        assert trace_id_var.get() == "-"
        assert session_id_var.get() == "-"


def test_nested_contexts_restore_in_order():
    """嵌套时内层退出要还原到外层的 ID，而不是还原成默认值。"""
    with trace_context("outer", "s-outer"):
        with trace_context("inner", "s-inner"):
            assert trace_id_var.get() == "inner"
        assert trace_id_var.get() == "outer"
        assert session_id_var.get() == "s-outer"
    assert trace_id_var.get() == "-"
