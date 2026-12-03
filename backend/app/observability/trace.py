"""调用链追踪（对应完善程序文档第 55、56 节）。

职责边界：**在内存里收集一次问诊的节点级记录**，不写数据库。
落库由 Service 层在一个事务里统一完成（`db/repository.add_traces`）。

第 55 节要求「Trace 记录每次调用的输入输出、模型、Prompt 版本、耗时」，
第 56 节要求这些记录能串成完整调用链供排查。本模块提供这两件事：
可观测的 `TraceEvent`，以及把它们串起来的 `TraceCollector`。

为什么不放在 State 里
--------------------
最直觉的做法是往 `MedicalState` 加一个 `trace_events: Annotated[list, add]`。
不这么做的原因有两个：

1. **State 会被 checkpointer 序列化。** `langgraph dev` 每个超步都会存一次状态，
   把节点输入输出塞进去，等于把整轮问诊的正文重复存 N 遍。一次问诊的
   Trace payload 轻易上 KB，而 State 是每步都要过一遍的。
2. **并行节点写同一个 key 需要 reducer**，而 reducer 的合并顺序不确定，
   最后 `seq` 还得重新排。内存收集器天然有确定的追加顺序。

ContextVar 与并行节点
--------------------
收集器实例放在 `ContextVar` 里。这里有个容易踩的坑：`asyncio.gather` 创建子任务时
会**复制**当前上下文，所以子任务里 `var.set(...)` 不会传回父任务。

本模块的做法是 `set()` 只做一次（由 `trace_context` 在建立时完成），
之后所有节点都是**调用收集器的方法**（`collector.record(...)`）往里追加。
对象是共享的，追加对所有任务可见——这正是并行专科节点能各自留下 Trace
又不丢记录的原因。任何情况下都不要让节点去 `set()` 另一个收集器。
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping

from app.logging_config import get_logger, session_id_var, trace_id_var

logger = get_logger(__name__)

#: 单条 Trace 里字符串字段的截断长度。
#: Trace 是给排查用的，不是给存档用的——一段 3 万字的模型原文对定位问题
#: 没有帮助，只会把 traces 表和日志一起撑大。想看全文有 messages 表。
_MAX_TEXT = 1200

#: 列表字段最多保留多少项。
_MAX_ITEMS = 40


@dataclass
class TraceEvent:
    """一个节点的执行记录（第 55 节）。"""

    stage: str
    """阶段 key（`NodeStage`），也是前端状态展示的粒度。"""

    node: str
    """产生该记录的节点名。"""

    status: str = "ok"
    """ok / skipped / error。"""

    payload_in: dict[str, Any] = field(default_factory=dict)
    payload_out: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    prompt_id: str = ""
    prompt_version: str = ""
    latency_ms: int = 0
    error: str | None = None

    def to_record(self, *, trace_id: str, session_id: str, seq: int) -> dict[str, Any]:
        """转成 `add_traces()` 需要的字典。"""
        return {
            "trace_id": trace_id,
            "session_id": session_id,
            "seq": seq,
            "stage": self.stage,
            "node": self.node,
            "status": self.status,
            "payload_in": _shrink(self.payload_in),
            "payload_out": _shrink(self.payload_out),
            "model": self.model,
            "prompt_id": self.prompt_id,
            "prompt_version": self.prompt_version,
            "latency_ms": self.latency_ms,
            "error": self.error,
        }

    def describe(self) -> str:
        """一行日志摘要。"""
        parts = [f"{self.node}", f"状态={self.status}"]
        if self.latency_ms:
            parts.append(f"耗时={self.latency_ms}ms")
        if self.prompt_version:
            parts.append(f"prompt={self.prompt_id}@{self.prompt_version}")
        if self.error:
            parts.append(f"错误={self.error}")
        return " | ".join(parts)


class TraceCollector:
    """一次问诊的全部 Trace 记录。

    线程/任务安全性：只用 `list.append`，在 CPython 里是原子的。
    `asyncio` 单线程模型下更没有问题——并行节点之间不会交错执行 Python 字节码。
    """

    def __init__(
        self,
        trace_id: str = "",
        session_id: str = "",
        *,
        enabled: bool = True,
        max_events: int = 200,
    ) -> None:
        self.trace_id = trace_id
        self.session_id = session_id
        self.enabled = enabled
        self._max_events = max_events
        self._events: list[TraceEvent] = []
        self._dropped = 0

    # ---- 写入 ----

    def record(
        self,
        *,
        stage: str,
        node: str,
        status: str = "ok",
        payload_in: Mapping[str, Any] | None = None,
        payload_out: Mapping[str, Any] | None = None,
        model: str = "",
        prompt_id: str = "",
        prompt_version: str = "",
        latency_ms: int = 0,
        error: str | None = None,
    ) -> TraceEvent:
        """追加一条记录。

        超过 `max_events` 后只计数不追加（第 55 节的 Trace 是用来排查问题的，
        一次问诊堆到几百条说明有节点在循环，那本身就是要查的问题）。
        """
        event = TraceEvent(
            stage=stage,
            node=node,
            status=status,
            payload_in=dict(payload_in or {}),
            payload_out=dict(payload_out or {}),
            model=model,
            prompt_id=prompt_id,
            prompt_version=prompt_version,
            latency_ms=int(latency_ms),
            error=error,
        )
        if not self.enabled:
            return event

        if len(self._events) >= self._max_events:
            self._dropped += 1
            return event

        self._events.append(event)
        logger.debug("Trace | %s | %s", stage, event.describe())
        return event

    @contextmanager
    def stage(
        self,
        stage: str,
        node: str,
        *,
        payload_in: Mapping[str, Any] | None = None,
    ) -> Iterator["_StageSpan"]:
        """包住一个节点，自动记耗时并在异常时记录错误后再抛出。

        用法::

            with trace.stage("routing", "route", payload_in={...}) as span:
                result = await agent.route(...)
                span.set_output(result.model_dump())

        异常会被记录再重新抛出——**不吞异常**：节点失败该怎么处理是
        图结构（`graph/nodes.py`）的决定，不是 Trace 的决定。
        """
        span = _StageSpan(stage=stage, node=node, payload_in=dict(payload_in or {}))
        started = time.perf_counter()
        try:
            yield span
        except Exception as exc:
            self.record(
                stage=stage,
                node=node,
                status="error",
                payload_in=span.payload_in,
                payload_out=span.payload_out,
                model=span.model,
                prompt_id=span.prompt_id,
                prompt_version=span.prompt_version,
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
            raise
        else:
            self.record(
                stage=stage,
                node=node,
                status=span.status,
                payload_in=span.payload_in,
                payload_out=span.payload_out,
                model=span.model,
                prompt_id=span.prompt_id,
                prompt_version=span.prompt_version,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )

    # ---- 读取 ----

    @property
    def events(self) -> list[TraceEvent]:
        """已收集的记录（副本，避免调用方改到内部列表）。"""
        return list(self._events)

    @property
    def dropped(self) -> int:
        """因超过上限而未记录条数。"""
        return self._dropped

    def to_records(self) -> list[dict[str, Any]]:
        """转成可落库的字典列表，`seq` 按记录顺序递增。

        `seq` 在这里生成而不是在收集时生成：并行节点的完成顺序由图决定，
        按**记录顺序**编号才能保证落库后能按 seq 还原出实际发生次序。
        """
        return [
            event.to_record(
                trace_id=self.trace_id, session_id=self.session_id, seq=index
            )
            for index, event in enumerate(self._events)
        ]

    def stages(self) -> list[tuple[str, str, int]]:
        """`(stage, status, latency_ms)` 列表，供测试断言流程走向。"""
        return [(e.stage, e.status, e.latency_ms) for e in self._events]

    def summary(self) -> dict[str, Any]:
        """整体摘要，进日志与 `/api/health` 之外的人工排查。"""
        total = sum(e.latency_ms for e in self._events)
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "events": len(self._events),
            "dropped": self._dropped,
            "total_latency_ms": total,
            "errors": [e.node for e in self._events if e.status == "error"],
            "stages": [e.stage for e in self._events],
        }

    def reset(self) -> None:
        """清空记录，复用同一个收集器跑下一轮。"""
        self._events.clear()
        self._dropped = 0


class _StageSpan:
    """`TraceCollector.stage()` 的上下文对象，供节点回填产出信息。"""

    __slots__ = (
        "stage",
        "node",
        "payload_in",
        "payload_out",
        "model",
        "prompt_id",
        "prompt_version",
        "status",
        "digest",
    )

    def __init__(self, *, stage: str, node: str, payload_in: dict[str, Any]) -> None:
        self.stage = stage
        self.node = node
        self.payload_in = payload_in
        self.payload_out: dict[str, Any] = {}
        self.model = ""
        self.prompt_id = ""
        self.prompt_version = ""
        self.status = "ok"
        self.digest = ""

    def set_digest(self, text: str) -> None:
        """给前端思考链挂一段**面向用户**的过程摘要。

        ⚠ 与 `mark()` 的区别：这里放的是要展示给用户的**内容**（多行、
        可以很长），不是状态名。它**不落库**——`TraceCollector.stage()`
        的 `record()` 不带这个字段，所以不受 `traces.status` 那类列宽限制
        （对照 `mark()` 的说明）；也因此它不是审计数据，别指望在 Trace
        导出里看到它。

        内容口径见 `graph/stage_digest.py` 的模块文档：只搬已经交付给
        用户的结构化产物，不放模型的内部推理（第 46 节）。
        """
        self.digest = text or ""

    def set_output(self, payload: Mapping[str, Any] | None) -> None:
        """记录本次产出的结构化结果。"""
        if payload:
            self.payload_out = dict(payload)

    def set_prompt(self, prompt_id: str, version: str = "") -> None:
        """记录实际使用的 Prompt id 与版本（第 55 节的硬要求）。"""
        self.prompt_id = prompt_id
        self.prompt_version = version

    def set_model(self, model: str) -> None:
        self.model = model

    def mark(self, status: str) -> None:
        """标记状态，如 `skipped`（本轮跳过了该专科）。

        ⚠ **只接受短状态名**：它会覆写 `self.status`，而落库的
        `traces.status` 列是 `String(16)`（`app/db/models.py`）。
        超过 16 字符会在写入时抛
        `(1406, "Data too long for column 'status'")`，把**已经跑成功的**
        整条请求变成 500。想记"是哪段代码补的"这类自由文本，请写进
        `set_output({...})`（JSON 列，无长度限制），不要塞这里。
        """
        self.status = status


# ---------------------------------------------------------------------------
# 上下文绑定
# ---------------------------------------------------------------------------

#: 无收集器时的空实现。节点代码因此可以无条件调用 `current_trace().record(...)`，
#: 不必到处写 `if collector is not None`——单元测试里单独跑一个节点时尤其有用。
_NOOP = TraceCollector(enabled=False)

_current: ContextVar[TraceCollector] = ContextVar("smart_hospital_trace", default=_NOOP)


def current_trace() -> TraceCollector:
    """取当前上下文的收集器；没有绑定时返回不记录的空收集器。"""
    return _current.get()


def _bind_log_ids(trace_id: str, session_id: str) -> list[tuple[ContextVar[str], Any]]:
    """把 trace_id / session_id 同时绑定到**日志**的 contextvar 上（P0）。

    为什么需要这一段
    ----------------
    `logging_config` 早就把 `%(trace_id)s` / `%(session_id)s` 写进了日志格式，
    但这两个 contextvar **从未被 set 过**（2026-09-28 排查确认：全仓只有
    `request_id_var` 在中间件里被赋值）。后果是 app.log 里这两列一直打印 `-`，
    而 P0 新增的 `logs/model_calls.jsonl` 也就无法与日志行对齐——只能靠时间戳
    猜哪条日志属于哪次调用。

    这里在建立 trace 上下文时一并绑定，使「同一次问诊」的**日志行、模型调用
    账本、DB trace 记录**三方共用同一个 ID。

    只在值非空时绑定：空串会把那两列变成空白，比默认的 `-` 更难看出「没绑上」。
    """
    tokens: list[tuple[ContextVar[str], Any]] = []
    if trace_id:
        tokens.append((trace_id_var, trace_id_var.set(trace_id)))
    if session_id:
        tokens.append((session_id_var, session_id_var.set(session_id)))
    return tokens


def _reset_log_ids(tokens: list[tuple[ContextVar[str], Any]]) -> None:
    """按绑定的逆序还原日志 contextvar，避免影响同一任务里的后续请求。"""
    for var, token in reversed(tokens):
        var.reset(token)


@contextmanager
def trace_context(
    trace_id: str, session_id: str, *, enabled: bool = True
) -> Iterator[TraceCollector]:
    """在 `with` 块内绑定一个收集器。

    Service 层在调用图之前用它建立，`with` 结束后从返回值读记录去落库。
    并行节点会自动继承它（`asyncio` 复制上下文时复制的是同一个对象引用）。
    同时把 trace_id/session_id 绑到日志 contextvar 上（见 `_bind_log_ids`）。
    """
    collector = TraceCollector(trace_id, session_id, enabled=enabled)
    token = _current.set(collector)
    id_tokens = _bind_log_ids(trace_id, session_id)
    try:
        yield collector
    finally:
        _reset_log_ids(id_tokens)
        _current.reset(token)


@contextmanager
def bind_trace(collector: TraceCollector) -> Iterator[TraceCollector]:
    """绑定一个既有的收集器（测试里想复用同一个实例时用）。"""
    token = _current.set(collector)
    id_tokens = _bind_log_ids(collector.trace_id, collector.session_id)
    try:
        yield collector
    finally:
        _reset_log_ids(id_tokens)
        _current.reset(token)


# ---------------------------------------------------------------------------
# payload 裁剪
# ---------------------------------------------------------------------------


def _shrink(value: Any, depth: int = 0) -> Any:
    """递归截断过长的 Trace payload。

    保留**结构**（键还在、类型还在）而截断内容，因为排查问题时
    「这个字段有没有值」往往比「值是什么」更关键。
    """
    if depth > 4:
        return "…"

    if isinstance(value, str):
        if len(value) <= _MAX_TEXT:
            return value
        return f"{value[:_MAX_TEXT]}…（已截断，原长 {len(value)}）"

    if isinstance(value, Mapping):
        return {str(k): _shrink(v, depth + 1) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        items = list(value)
        shrunk = [_shrink(item, depth + 1) for item in items[:_MAX_ITEMS]]
        if len(items) > _MAX_ITEMS:
            shrunk.append(f"…（还有 {len(items) - _MAX_ITEMS} 项）")
        return shrunk

    # 数字、布尔、None 原样保留；其余（自定义对象）转成字符串再截断
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _shrink(str(value), depth)


__all__ = [
    "TraceCollector",
    "TraceEvent",
    "bind_trace",
    "current_trace",
    "trace_context",
]
