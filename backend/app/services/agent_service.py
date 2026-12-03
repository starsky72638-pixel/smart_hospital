"""图的执行（对应完善程序文档第 12、46、47、55 节）。

职责边界：**把「一组业务参数」变成「一次图运行 + 一份 Trace」**。
本模块是 `graph/` 与 `services/` 之间唯一的接缝——图不知道数据库存在，
本模块不知道医学判断存在。

流式的两种消费方式
------------------
第 47 节要求前端能看到「正在进行眼科分析」这类**阶段状态**。图的节点通过
`get_stream_writer()` 推送 `StageEvent`，本模块用
`astream(..., stream_mode=["custom", "values"])` 一并收上来：

    custom  节点推的阶段事件（`StageEvent`）
    values  每个超步后的完整状态，最后一个就是最终状态

用同一个 `astream` 同时取两种，而不是「先流式拿事件、再 `ainvoke` 拿结果」——
后者会把整张图**跑两遍**：两次真实模型调用、两份 Token 账单，
而且两次的结论可能不同，前端展示的过程与最终结果对不上。

非流式调用（`POST /api/chat`）走 `ainvoke`，节点里的 `get_stream_writer()`
会抛 `RuntimeError` 并被 `nodes._emit()` 吞掉——**没有订阅者不是错误**。

Trace 的绑定时机
----------------
`trace_context` 在**调用图之前**建立、在整段 `astream` 期间保持绑定。
节点通过 ContextVar 拿到收集器往里追加；`asyncio` 复制上下文时复制的是
**同一个对象引用**，所以并行的专科节点各自追加的记录不会丢
（详见 `observability/trace.py` 的模块文档）。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from app.graph.state import MedicalState, initial_state
from app.graph.workflow import get_graph
from app.logging_config import get_logger
from app.observability.trace import TraceCollector, trace_context
from app.schemas.symptom import MedicalContext
from app.services.errors import UpstreamError

logger = get_logger(__name__)


class AgentRunError(UpstreamError):
    """图运行失败（不是某个节点的降级，是整张图跑不完）。

    继承 `UpstreamError` 而不是裸 `RuntimeError`，是为了让 API 层那个
    统一的异常处理器把它映射成 503「稍后重试」，而不是 500「我们出 bug 了」。
    这两者对用户的含义完全不同：前者重试可能就好了，后者重试也没用。
    """


@dataclass
class TurnOutcome:
    """一轮图运行的结果。

    `trace` 与 `state` 一起返回，而不是让调用方自己去 `current_trace()` 取：
    `trace_context` 退出后 ContextVar 就还原了，在 `with` 块外面取到的
    是空收集器——那种错误不会报错，只会让落库的 traces 表永远是空的。
    """

    state: MedicalState
    trace: TraceCollector
    trace_id: str
    session_id: str
    elapsed_ms: int = 0
    #: 图跑失败时的错误摘要（`state` 里可能是部分结果）
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error

    # ---- 常用字段的便捷读取（避免调用方到处 `.get(...) or {}`）----

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    @property
    def finished(self) -> bool:
        return bool(self.state.get("finished"))

    @property
    def needs_followup(self) -> bool:
        return bool(self.state.get("needs_followup"))

    @property
    def risk(self) -> dict[str, Any]:
        return dict(self.state.get("risk") or {})

    @property
    def risk_level(self) -> int:
        """本轮生效的风险等级：模型结论与规则层的**较高者**。

        取最大值不是「保险起见」，而是本系统的既定口径：第 41 节要求
        安全层独立于模型，规则命中而模型没识别到时必须以规则为准。
        `routing.after_risk_screening()` 就是这么合并的，这里再兜一次，
        是为了防止将来某条**新的短路路径**忘了写回 `risk` 键——
        那种情况下状态里只有 `rule_risk_level`，只读 `risk` 会得到 0，
        而告警文案已经说「请立即就医」了。
        """
        return max(
            int(self.risk.get("level", 0) or 0),
            int(self.state.get("rule_risk_level") or 0),
        )

    @property
    def final_answer(self) -> str:
        return str(self.state.get("final_answer") or "")

    @property
    def safety_flags(self) -> list[str]:
        return list(self.state.get("safety_flags") or [])

    @property
    def completed_specialties(self) -> list[str]:
        return list(self.state.get("completed_specialties") or [])

    @property
    def specialist_results(self) -> dict[str, dict[str, Any]]:
        return dict(self.state.get("specialist_results") or {})

    def describe(self) -> str:
        """一行日志摘要。"""
        return (
            f"会话={self.session_id} | trace={self.trace_id} | "
            f"耗时={self.elapsed_ms}ms | 专科={len(self.completed_specialties)} | "
            f"风险={self.risk_level} | 完成={self.finished}"
            + (f" | 错误={self.error}" if self.error else "")
        )


@dataclass
class _StreamChunk:
    """`AgentService.stream()` 的产出。

    用 `kind` 区分的联合体，而不是「先 yield 事件、最后 yield 结果」的
    隐式约定：调用方必须显式处理 `final`，否则会漏掉结果——
    而漏掉结果的 SSE 表现为「前端转了一圈，什么都没显示」。
    """

    kind: str
    """`stage` / `final` / `error`。"""

    payload: dict[str, Any] = field(default_factory=dict)
    outcome: TurnOutcome | None = None
    message: str = ""


class AgentService:
    """跑主图。无状态，事务与落的库都不归它管。"""

    async def run(
        self,
        *,
        session_id: str,
        user_id: str,
        user_nickname: str,
        trace_id: str,
        user_text: str,
        attachment_ids: list[str] | None = None,
        media_files: list[dict[str, Any]] | None = None,
        medical_context: MedicalContext | None = None,
        round_index: int = 1,
        prior_summary: str = "",
    ) -> TurnOutcome:
        """非流式跑一轮（`POST /api/chat`）。

        Raises:
            AgentRunError: 图本身跑不完。**不吞异常**：Service 层要靠它
                决定「这一轮没有结果可以落库」，而不是把半截状态当成品存起来。
        """
        state = self._build_state(
            session_id=session_id,
            user_id=user_id,
            user_nickname=user_nickname,
            trace_id=trace_id,
            user_text=user_text,
            attachment_ids=attachment_ids,
            media_files=media_files,
            medical_context=medical_context,
            round_index=round_index,
            prior_summary=prior_summary,
        )

        started = time.perf_counter()
        with trace_context(trace_id, session_id) as collector:
            try:
                output = await get_graph().ainvoke(state)
            except Exception as exc:  # noqa: BLE001 - 统一成领域异常再抛
                elapsed = int((time.perf_counter() - started) * 1000)
                logger.exception("主图运行失败 | 会话=%s | trace=%s", session_id, trace_id)
                raise AgentRunError(f"问诊分析失败：{type(exc).__name__}: {exc}") from exc

        elapsed = int((time.perf_counter() - started) * 1000)
        outcome = TurnOutcome(
            state=output,
            trace=collector,
            trace_id=trace_id,
            session_id=session_id,
            elapsed_ms=elapsed,
        )
        logger.info("问诊完成 | %s", outcome.describe())
        return outcome

    async def stream(
        self,
        **kwargs: Any,
    ) -> AsyncIterator[_StreamChunk]:
        """流式跑一轮（`POST /api/chat/stream`，第 46/47 节）。

        依次产出：

            stage × N   节点进入/退出时的阶段状态
            final       最终结果（`outcome` 字段里是完整的 `TurnOutcome`）

        图跑失败时产出 `error` 而不是抛异常：这时 SSE 响应头已经发出去了，
        抛异常只会让连接被掐断，前端看到的是一个没有任何解释的空白。
        把错误作为最后一个事件推过去，前端才能显示「分析失败，请重试」。
        """
        state = self._build_state(**kwargs)
        session_id = str(kwargs.get("session_id", ""))
        trace_id = str(kwargs.get("trace_id", ""))

        started = time.perf_counter()
        output: dict[str, Any] = {}

        with trace_context(trace_id, session_id) as collector:
            try:
                async for mode, chunk in get_graph().astream(
                    state, stream_mode=["custom", "values"]
                ):
                    if mode == "custom":
                        if isinstance(chunk, dict):
                            yield _StreamChunk(kind="stage", payload=chunk)
                    elif mode == "values":
                        # 每个超步一份完整状态，最后一个才是最终状态；
                        # 中间的直接丢弃——它们只是同一份状态的不同阶段快照。
                        if isinstance(chunk, dict):
                            output = chunk
            except Exception as exc:  # noqa: BLE001 - 见 docstring
                elapsed = int((time.perf_counter() - started) * 1000)
                logger.exception(
                    "主图流式运行失败 | 会话=%s | trace=%s", session_id, trace_id
                )
                yield _StreamChunk(
                    kind="error",
                    message=f"分析过程中出错：{type(exc).__name__}",
                    outcome=TurnOutcome(
                        state=output,
                        trace=collector,
                        trace_id=trace_id,
                        session_id=session_id,
                        elapsed_ms=elapsed,
                        error=f"{type(exc).__name__}: {exc}",
                    ),
                )
                return

        elapsed = int((time.perf_counter() - started) * 1000)
        outcome = TurnOutcome(
            state=output,
            trace=collector,
            trace_id=trace_id,
            session_id=session_id,
            elapsed_ms=elapsed,
        )
        logger.info("问诊完成（流式）| %s", outcome.describe())
        yield _StreamChunk(kind="final", outcome=outcome)

    # ------------------------------------------------------------------

    def _build_state(
        self,
        *,
        session_id: str,
        user_id: str,
        user_nickname: str,
        trace_id: str,
        user_text: str,
        attachment_ids: list[str] | None = None,
        media_files: list[dict[str, Any]] | None = None,
        medical_context: MedicalContext | None = None,
        round_index: int = 1,
        prior_summary: str = "",
        **_ignored: Any,
    ) -> MedicalState:
        """组装图输入。

        只做转发与默认值补齐，真正的拼装规则在 `graph.state.initial_state()`
        ——那样「状态长什么样」只有一处定义，Service 层不会各自拼出
        一致性不同的状态（比如有的地方记得带 `age_group`，有的地方忘了）。
        """
        return initial_state(
            session_id=session_id,
            user_id=user_id,
            user_nickname=user_nickname,
            trace_id=trace_id,
            user_text=user_text,
            attachment_ids=list(attachment_ids or []),
            media_files=list(media_files or []),
            medical_context=medical_context,
            round_index=round_index,
            prior_summary=prior_summary,
        )


#: 无状态，共用一个实例即可。
agent_service = AgentService()

__all__ = [
    "AgentRunError",
    "AgentService",
    "TurnOutcome",
    "agent_service",
]
