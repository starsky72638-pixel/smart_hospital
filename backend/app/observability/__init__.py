"""可观测性层入口（对应完善程序文档第 55、56 节）。

目前只有 Trace。将来加指标（第 57 节评估体系）时也放这一层——
它们和 Trace 一样，是「给运维与审计看的数据」，与业务逻辑无关。
"""

from __future__ import annotations

from app.observability.trace import (
    TraceCollector,
    TraceEvent,
    bind_trace,
    current_trace,
    trace_context,
)

__all__ = [
    "TraceCollector",
    "TraceEvent",
    "bind_trace",
    "current_trace",
    "trace_context",
]
