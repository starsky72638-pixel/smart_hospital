"""A2：超时快速失败 + 连续超时熔断（2026-10-01）。

现场故障（生产日志实测）
------------------------
本机 RTX 4050 6GB，llama-server `-np 3`。routing/专科的提示词在劣化解码态下
跑不完 120 秒 ⇒ 客户端超时。llama-server 只打印 `cancel task` 而**不中断**在跑的
生成（上游 ggml-org/llama.cpp#11414），槽位被占满整个生成长度。

而修复前的 gateway 把超时当作普通的"可重试"错误，于是**一个节点的一次超时**
会下发 3 次请求（`MODEL_MAX_RETRIES=2`）：

    attempts = max_retries + 1 = 3  ⇒  3 × 120s = 360s，且留下 3 个僵尸槽位

`-np 3` 时这足以打满全部槽位；其后每个请求都拿不到槽位、逐个超时，
每个超时再加一个僵尸 ⇒ **自我加重的级联**。实测挂死窗口内「模型调用超时」54 条、
散落全部 8 种任务；最后直连 llama-server 发 16 token 也连续 3 次 90 秒超时。

本文件钉死两条契约
------------------
1. **超时默认不重试**：一次超时只下发 **1** 次请求（默认 `MODEL_TIMEOUT_RETRY=false`）。
2. **连续超时达阈值后熔断**：后续调用**根本不碰 provider**（断言请求数不再增长）。

刻意不断言的东西：不测进程重启（那是 `scripts/llama_watchdog.py` 的职责，
见 `test_llama_watchdog.py`），本文件只覆盖进程内客户端行为。
"""

from __future__ import annotations

import time

import pytest
from pydantic import BaseModel

from app.config import settings
from app.models import gateway as gateway_mod
from app.models.base import (
    ChatModel,
    ModelError,
    ModelReply,
    ModelRequest,
    ModelRole,
    ModelTimeoutError,
)
from app.models.circuit import TimeoutCircuitBreaker
from app.models.gateway import ModelGateway


class _Out(BaseModel):
    specialty: str


class _ScriptedProvider(ChatModel):
    """按脚本返回文本或抛异常的假 provider，并记录每次拿到的 ModelRequest。"""

    def __init__(self, responses: list, *, max_retries: int) -> None:
        self.model_name = "scripted"
        self.max_retries = max_retries
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def acomplete(self, request: ModelRequest) -> ModelReply:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError(
                "假 provider 的脚本已用尽：实际下发次数超出用例预期"
                "（这本身就说明重试次数没有被约束住）"
            )
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return ModelReply(text=item, model="scripted", role="main", latency_ms=1)

    async def aclose(self) -> None:
        return None


class _SettingsShim:
    """只暴露 gateway 超时/重试路径用到的字段（settings 是 frozen 的）。"""

    def __init__(
        self,
        *,
        timeout_retry: bool = False,
        threshold: int = 3,
        cooldown: float = 60.0,
        ladder: tuple[int, ...] = (),
    ) -> None:
        self.model_max_tokens_retry_ladder = ladder
        self.model_max_tokens = settings.model_max_tokens
        self.model_timeout_retry = timeout_retry
        self.model_timeout_circuit_threshold = threshold
        self.model_timeout_circuit_cooldown = cooldown


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _install(
    monkeypatch,
    *,
    fake: _ScriptedProvider,
    timeout_retry: bool = False,
    threshold: int = 3,
    cooldown: float = 60.0,
    clock=None,
) -> TimeoutCircuitBreaker:
    """替换 provider + settings + 熔断器单例，并保证退出后自动还原。

    必须替换熔断器：它是**模块级单例**（判据必须全局），若不在用例间重置，
    前一个用例开的路会短路后一个用例。
    """
    monkeypatch.setattr(gateway_mod, "create_provider", lambda role: fake)
    monkeypatch.setattr(
        gateway_mod,
        "settings",
        _SettingsShim(
            timeout_retry=timeout_retry, threshold=threshold, cooldown=cooldown
        ),
    )
    breaker = TimeoutCircuitBreaker(clock=clock or time.monotonic)
    monkeypatch.setattr(gateway_mod, "_timeout_circuit", breaker)
    return breaker


async def _call(task: str = "routing") -> None:
    await ModelGateway().acomplete_model(
        ModelRole.MAIN, schema=_Out, system="s", user="u", task=task
    )


# ---------------------------------------------------------------------------
# 契约 1：超时默认不重试（切断 3×120s / 3 个僵尸槽位的放大）
# ---------------------------------------------------------------------------


async def test_timeout_dispatches_exactly_one_request_by_default(monkeypatch):
    """默认配置下一次超时只下发 **1** 次请求，而不是 max_retries+1=3 次。

    这条断言直接对应「120s → 360s、僵尸槽位 1 → 3」的放大是否被切断。
    """
    fake = _ScriptedProvider(
        [ModelTimeoutError("模型调用超时（main 角色实际上限 120 秒）")],
        max_retries=2,  # 生产值：若不拦，会下发 3 次
    )
    _install(monkeypatch, fake=fake)

    with pytest.raises(ModelError):
        await _call()

    assert len(fake.requests) == 1, (
        "超时默认必须快速失败：下发次数应等于 1。"
        f"实际下发 {len(fake.requests)} 次 —— 说明重试仍然发生，"
        "单节点一次超时会再次被放大成 3×120s 并留下 3 个僵尸槽位"
    )


async def test_timeout_retry_can_be_reenabled(monkeypatch):
    """回退开关 ``MODEL_TIMEOUT_RETRY=true`` 能恢复「超时也重试」的旧行为。"""
    fake = _ScriptedProvider(
        [ModelTimeoutError("超时"), '{"specialty": "骨科"}'],
        max_retries=1,  # attempts = 2
    )
    _install(monkeypatch, fake=fake, timeout_retry=True)

    result = await ModelGateway().acomplete_model(
        ModelRole.MAIN, schema=_Out, system="s", user="u", task="t"
    )

    assert result.specialty == "骨科"
    assert len(fake.requests) == 2, "显式开启后应恢复重试"


# ---------------------------------------------------------------------------
# 契约 2：连续超时达阈值后熔断，后续调用不碰 provider
# ---------------------------------------------------------------------------


async def test_circuit_opens_at_threshold_and_stops_dispatching(monkeypatch):
    """连续 2 次超时（阈值 2）⇒ 第 3 次调用**不下发**任何请求。"""
    fake = _ScriptedProvider(
        [ModelTimeoutError("超时 #1"), ModelTimeoutError("超时 #2")],
        max_retries=2,
    )
    _install(monkeypatch, fake=fake, threshold=2)

    for _ in range(2):
        with pytest.raises(ModelError):
            await _call()
    assert len(fake.requests) == 2, "前两次各只应下发 1 次"

    # 第 3 次：熔断已开 ⇒ 短路，不产生新请求。脚本已被 pop 空，
    # 若这里仍下发，_ScriptedProvider 会抛 AssertionError，用例即失败。
    with pytest.raises(ModelTimeoutError) as excinfo:
        await _call()

    assert len(fake.requests) == 2, (
        "熔断后必须「不再制造僵尸槽位」：请求数不得增长。"
        f"实际 {len(fake.requests)} 次"
    )
    assert excinfo.value.retryable is False, (
        "熔断是本进程自己的判断，标为可重试会让上层继续重试、重新加压"
    )
    assert "熔断" in str(excinfo.value)


async def test_success_clears_consecutive_timeout_counter(monkeypatch):
    """一次成功即清零 —— 否则偶发超时会被误判成「正在持续挂死」。"""
    fake = _ScriptedProvider(
        [ModelTimeoutError("超时"), '{"specialty": "皮肤科"}'],
        max_retries=1,
    )
    breaker = _install(monkeypatch, fake=fake, timeout_retry=True, threshold=3)

    await ModelGateway().acomplete_model(
        ModelRole.MAIN, schema=_Out, system="s", user="u", task="t"
    )

    assert breaker.snapshot()["consecutive_timeouts"] == 0
    assert breaker.snapshot()["open"] is False


async def test_parse_failure_also_clears_counter(monkeypatch):
    """拿到回复但 JSON 解析失败 ⇒ 也算「服务端活着」，计数必须清零。

    判据：解析失败是模型输出问题，不是服务端可用性问题；若把它算作挂死证据，
    一次输出格式抖动就会把整个服务熔断。
    """
    fake = _ScriptedProvider(
        [ModelTimeoutError("超时"), "这不是 JSON {", "坏 {", "还是坏 {"],
        max_retries=3,
    )
    breaker = _install(monkeypatch, fake=fake, timeout_retry=True, threshold=3)

    with pytest.raises(ModelError):
        await _call()

    assert breaker.snapshot()["consecutive_timeouts"] == 0, (
        "解析失败路径必须清零：回复本身证明槽位已正常释放"
    )


async def test_cooldown_half_opens_then_one_more_timeout_reopens(monkeypatch):
    """冷却到期只放行**一次**探测；它若仍超时，立即重新熔断。

    半开语义用「计数退一格」实现：阈值 2 + 冷却 60s ⇒ 放行一次后，
    再超时一次就回到阈值、重新开路，不会一次放开一整批请求。
    """
    clock = _FakeClock()
    fake = _ScriptedProvider(
        [ModelTimeoutError(f"超时 #{i}") for i in range(1, 5)],
        max_retries=2,
    )
    _install(monkeypatch, fake=fake, threshold=2, cooldown=60.0, clock=clock)

    for _ in range(2):
        with pytest.raises(ModelError):
            await _call()
    assert len(fake.requests) == 2

    # 冷却未到 ⇒ 仍熔断
    clock.advance(30)
    with pytest.raises(ModelTimeoutError):
        await _call()
    assert len(fake.requests) == 2, "冷却期内不得放行"

    # 冷却到期 ⇒ 放行一次探测（会真的下发）
    clock.advance(31)
    with pytest.raises(ModelError):
        await _call()
    assert len(fake.requests) == 3, "冷却到期后应放行恰好一次探测"

    # 探测仍超时 ⇒ 立即重新开路，不再放行
    with pytest.raises(ModelTimeoutError):
        await _call()
    assert len(fake.requests) == 3, "探测失败后应重新熔断"


async def test_breaker_snapshot_reports_state(monkeypatch):
    """熔断器状态可观测（供 /api/health 与排障）。"""
    fake = _ScriptedProvider([ModelTimeoutError("超时")], max_retries=2)
    breaker = _install(monkeypatch, fake=fake, threshold=1)

    with pytest.raises(ModelError):
        await _call()

    snap = breaker.snapshot()
    assert snap["open"] is True
    assert snap["consecutive_timeouts"] == 1
