"""重试逐级提升 max_tokens（P0 工程修复 #2）。

目标：让「输出超长被截断」这类失败在重试时可逃逸，**但不改任何解析口径**。
契约：

  - 第 1 次请求与既有行为**完全一致**——`ModelRequest.max_tokens` 为 None
    （交给 provider 用 `settings.model_max_tokens` 兜底）；
  - 第 2 次及以后按 attempt 从 `settings.model_max_tokens_retry_ladder` 取值，
    并 clamp 到 `max(该级, settings.model_max_tokens)`；
  - 阶梯为空 ⇒ 退回旧行为（始终不传）；
  - 断言的是**实际下发给 provider / SDK 的 kwargs 值**，不是读代码。

这里用假 provider 直接观测 `ModelRequest`，再由一个假 client 观测
`OpenAICompatModel._create` 真正传给 SDK 的 kwargs，两层都钉死。
"""

from __future__ import annotations

from types import SimpleNamespace

from pydantic import BaseModel

from app.config import ModelRoleSettings, settings
from app.models import gateway as gateway_mod
from app.models.base import (
    ChatModel,
    ModelReply,
    ModelRequest,
    ModelRole,
    ModelTimeoutError,
)
from app.models.gateway import ModelGateway
from app.models.providers import OpenAICompatModel


class _Out(BaseModel):
    specialty: str


class _FakeProvider(ChatModel):
    """按脚本返回文本的假 provider，并记录每次拿到的 ModelRequest。"""

    def __init__(self, responses: list[str | BaseException], *, max_retries: int) -> None:
        self.model_name = "fake"
        self.max_retries = max_retries
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def acomplete(self, request: ModelRequest) -> ModelReply:
        self.requests.append(request)
        item = self._responses.pop(0)
        # 允许脚本项是异常实例：用于构造「超时」这类传输层失败（2026-10-01 新增，
        # 对既有用例完全向后兼容——它们传的都是 str）。
        if isinstance(item, BaseException):
            raise item
        return ModelReply(text=item, model="fake", role="main", latency_ms=1)

    async def aclose(self) -> None:
        return None


class _SettingsShim:
    """只暴露 gateway 重试路径用到的字段，便于替换 frozen 的 settings。

    A2（2026-10-01）新增三个超时熔断字段，默认值与生产一致：
    ``timeout_retry=False``（超时快速失败）、阈值 3、冷却 60s。
    需要验证「超时也会重试」的旧语义时显式传 ``timeout_retry=True``。
    """

    def __init__(
        self,
        ladder: tuple[int, ...],
        *,
        timeout_retry: bool = False,
        threshold: int = 3,
        cooldown: float = 60.0,
    ) -> None:
        self.model_max_tokens_retry_ladder = ladder
        self.model_max_tokens = settings.model_max_tokens
        self.model_timeout_retry = timeout_retry
        self.model_timeout_circuit_threshold = threshold
        self.model_timeout_circuit_cooldown = cooldown


async def test_first_request_has_no_max_tokens_second_has_ladder_level_two(monkeypatch):
    """第 1 次不传 max_tokens；第 2 次带阶梯第 2 级（clamp 到 ≥ 基础上限）。"""
    fake = _FakeProvider(
        ["这不是 JSON，解析必然失败 {", '{"specialty": "皮肤科"}'],
        max_retries=1,  # attempts = 1 + 1 = 2
    )
    monkeypatch.setattr(gateway_mod, "create_provider", lambda role: fake)

    gw = ModelGateway()
    result = await gw.acomplete_model(
        ModelRole.MAIN, schema=_Out, system="s", user="u", task="t"
    )

    assert result.specialty == "皮肤科"
    assert len(fake.requests) == 2, "一次解析失败 + 一次成功 = 2 次请求"

    # 第 1 次：与旧行为一致，不传 max_tokens。
    assert fake.requests[0].max_tokens is None

    # 第 2 次：取阶梯「第 2 级」并 clamp 到 ≥ settings.model_max_tokens。
    ladder = settings.model_max_tokens_retry_ladder
    assert ladder, "本用例假设默认阶梯非空；若被置空应改用其它断言"
    expected = max(ladder[1], settings.model_max_tokens)
    assert fake.requests[1].max_tokens == expected


async def test_ladder_disabled_falls_back_to_no_max_tokens(monkeypatch):
    """阶梯为空 ⇒ 全部请求都不带 max_tokens（官方回退开关的语义）。"""
    fake = _FakeProvider(
        ["坏 JSON {", '{"specialty": "眼科"}'],
        max_retries=1,
    )
    monkeypatch.setattr(gateway_mod, "create_provider", lambda role: fake)
    # 用 shim 替换 gateway 模块里的 settings（frozen dataclass 不能直接改字段）。
    monkeypatch.setattr(gateway_mod, "settings", _SettingsShim(()))

    gw = ModelGateway()
    result = await gw.acomplete_model(
        ModelRole.MAIN, schema=_Out, system="s", user="u", task="t"
    )

    assert result.specialty == "眼科"
    assert all(r.max_tokens is None for r in fake.requests)


class _FakeCompletions:
    """记录传给 SDK 的 kwargs，并返回一个最小可用的响应对象。"""

    def __init__(self) -> None:
        self.kwargs: dict | None = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        message = SimpleNamespace(content="{}")
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice], usage=None)


async def test_provider_maps_request_max_tokens_into_sdk_kwargs():
    """provider 层：`request.max_tokens` 必须落到 SDK 的 `max_tokens` kwarg。

    Ollama 的 OpenAI 兼容端点把 `max_tokens` 映射为 `num_predict`，因此这里断言
    我们确实下发了 `max_tokens`（而不是被 qwen 分支吞掉）。
    """
    role_settings = ModelRoleSettings(
        name="ollama-role",
        model="qwen2.5vl:3b",
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        timeout=5.0,
        temperature=0.0,
        max_retries=2,
    )
    provider = OpenAICompatModel(ModelRole.MAIN, role_settings)
    orig_client = provider._client  # noqa: SLF001
    fake = _FakeCompletions()
    # 绕过真实网络：直接替换底层 client。
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))  # noqa: SLF001
    try:
        # 带显式 max_tokens → 原样透传。
        await provider.acomplete(ModelRequest(system="s", user="u", max_tokens=2048))
        assert fake.kwargs is not None
        assert fake.kwargs["max_tokens"] == 2048

        # 不传 → 回落到 settings.model_max_tokens（默认 1024）。
        await provider.acomplete(ModelRequest(system="s", user="u"))
        assert fake.kwargs["max_tokens"] == settings.model_max_tokens
    finally:
        await orig_client.close()


# ---------------------------------------------------------------------------
# 超时**不参与**阶梯抬升（2026-10-01，现场故障驱动）
# ---------------------------------------------------------------------------
# 现场：本机 RTX 4050 6GB，llama.cpp build 11191，-np 3 + 缓存开。
# routing 提示词 4120 字（含 RAG 证据）在劣化态（decode 1.95 tok/s）跑不完
# 120 秒 ⇒ 客户端取消。llama-server 只打印 `cancel task` 而**不中断**在跑的
# 生成（ggml-org/llama.cpp#11414），槽位被占住直到自然结束；实测其后连续
# 8 个请求全部没被 launch（零 `launch_slot_` 行），逐个超时 ⇒ 用户看到
# 「完全卡住」10 分 43 秒。抬升后的 2048/3072 上限会把这段占用拉得更长。


async def test_timeout_does_not_escalate_ladder(monkeypatch):
    """超时 ⇒ 第 2 次重试沿用默认上限（**不**取阶梯值）。

    前提：这里显式打开 ``timeout_retry=True`` 才走得到「重试」分支。
    A2 之后生产默认是**超时快速失败**（见 test_model_timeout_circuit.py），
    本用例保留的是「若开启重试，则绝不抬升阶梯」这条不变式。
    """
    fake = _FakeProvider(
        [ModelTimeoutError("模型调用超时（main 角色实际上限 120 秒）"),
         '{"specialty": "骨科"}'],
        max_retries=1,  # attempts = 2
    )
    monkeypatch.setattr(gateway_mod, "create_provider", lambda role: fake)
    monkeypatch.setattr(
        gateway_mod,
        "settings",
        _SettingsShim(settings.model_max_tokens_retry_ladder, timeout_retry=True),
    )
    gateway_mod.reset_timeout_circuit()

    gw = ModelGateway()
    result = await gw.acomplete_model(
        ModelRole.MAIN, schema=_Out, system="s", user="u", task="t"
    )

    assert result.specialty == "骨科", "超时后仍应重试（retryable 语义不变）"
    assert len(fake.requests) == 2
    assert fake.requests[0].max_tokens is None
    assert fake.requests[1].max_tokens is None, (
        "超时后抬升 max_tokens 是反向优化：慢解码上预算越大越跑不完，"
        "还会拉长服务端槽位占用"
    )


async def test_parse_failure_still_escalates_ladder(monkeypatch):
    """对照：解析失败（非超时）**仍**按阶梯抬升 —— 既有语义不许被改掉。"""
    fake = _FakeProvider(
        ["这不是 JSON，解析必然失败 {", '{"specialty": "眼科"}'],
        max_retries=1,
    )
    monkeypatch.setattr(gateway_mod, "create_provider", lambda role: fake)

    gw = ModelGateway()
    result = await gw.acomplete_model(
        ModelRole.MAIN, schema=_Out, system="s", user="u", task="t"
    )

    assert result.specialty == "眼科"
    ladder = settings.model_max_tokens_retry_ladder
    assert ladder, "本用例假设默认阶梯非空"
    assert fake.requests[1].max_tokens == max(ladder[1], settings.model_max_tokens)
