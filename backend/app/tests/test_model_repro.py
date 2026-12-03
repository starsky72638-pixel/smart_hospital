"""P0 可复现性护栏：账本字段、指纹纯函数、默认零变更。

为什么这些断言必须存在
----------------------
P0 的产物是「判定两次跑是否同一条件」的凭证。凭证本身一旦悄悄失真
（例如默认配置下多下发了 seed、账本漏记 attempt），后续所有质量结论都会
建立在假前提上，而且**不会报错**——这是最难发现的一类回归。
因此这里断言的是：

  1. 指纹是纯函数：同输入同指纹、差一个字符即不同指纹、与语言环境无关；
  2. 默认配置（seed/cache_prompt 均为 None）下 `sampling_extras` **返回空字典**
     —— 即下发给模型的请求体与 P0 之前逐字节一致；
  3. 云端供应商不下发本地扩展参数（避免被 400 拒）；
  4. commit `attempt` 会被 gateway 注入 metadata，账本据此区分首跑与重试；
  5. 账本一行一条合法 JSON，且带 trace_id；
  6. 账本开关关闭时**不写任何行**（可回滚）。

断言对象是**实际下发的参数值**与**实际写出的日志行**，不是读代码自证。
"""

from __future__ import annotations

import json
import logging

import pytest
from pydantic import BaseModel

from app.config import GRAMMAR_PROVIDERS, settings
from app.logging_config import LEDGER_LOGGER_NAME
from app.models import repro
from app.models.base import ChatModel, ModelReply, ModelRequest, ModelRole
from app.models.gateway import ModelGateway
from app.models.repro import (
    log_model_call,
    sampling_extras,
    schema_fingerprint,
    text_fingerprint,
)


class _Out(BaseModel):
    specialty: str


class _FakeProvider(ChatModel):
    """按脚本返回文本的假 provider，并记录每次拿到的 ModelRequest。"""

    def __init__(self, responses: list[str], *, max_retries: int = 1) -> None:
        self.model_name = "fake"
        self.max_retries = max_retries
        self._responses = list(responses)
        self.requests: list[ModelRequest] = []

    async def acomplete(self, request: ModelRequest) -> ModelReply:
        self.requests.append(request)
        text = self._responses.pop(0)
        return ModelReply(text=text, model="fake", role="main", latency_ms=1)


class _Capture(logging.Handler):
    """把账本行收集到列表里，绕开 propagate=False 的影响。"""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@pytest.fixture()
def ledger_lines():
    """挂一个 capture handler 到账本 logger 上，用完摘掉。"""
    handler = _Capture()
    ledger = logging.getLogger(LEDGER_LOGGER_NAME)
    ledger.addHandler(handler)
    ledger.setLevel(logging.INFO)
    try:
        yield handler.lines
    finally:
        ledger.removeHandler(handler)


# ---------------------------------------------------------------------------
# 1. 指纹：纯函数
# ---------------------------------------------------------------------------


class TestFingerprint:
    def test_same_text_same_fingerprint(self):
        assert text_fingerprint("眼底图像判读") == text_fingerprint("眼底图像判读")

    def test_one_char_diff_changes_fingerprint(self):
        assert text_fingerprint("左眼充血") != text_fingerprint("右眼充血")

    def test_fingerprint_length_is_16_hex(self):
        fp = text_fingerprint("x")
        assert len(fp) == 16
        assert all(c in "0123456789abcdef" for c in fp)

    def test_schema_fingerprint_ignores_key_order(self):
        a = {"type": "object", "properties": {"x": {"type": "string"}}}
        b = {"properties": {"x": {"type": "string"}}, "type": "object"}
        assert schema_fingerprint(a) == schema_fingerprint(b)

    def test_schema_fingerprint_empty_for_none(self):
        assert schema_fingerprint(None) == ""


# ---------------------------------------------------------------------------
# 2/3. 采样扩展参数：默认不下发、只对本地端点下发
# ---------------------------------------------------------------------------


class TestSamplingExtras:
    def test_defaults_send_nothing(self):
        """seed/cache_prompt 均为 None ⇒ 空字典（请求体与 P0 前一致）。"""
        assert sampling_extras("llamacpp", seed=None, cache_prompt=None) == {}

    def test_seed_sent_when_configured_for_local_provider(self):
        assert sampling_extras("llamacpp", seed=42, cache_prompt=None) == {"seed": 42}
        assert sampling_extras("ollama", seed=42, cache_prompt=None) == {"seed": 42}

    def test_cache_prompt_sent_as_bool(self):
        assert sampling_extras("llamacpp", seed=None, cache_prompt=False) == {
            "cache_prompt": False
        }

    def test_cloud_provider_gets_nothing(self):
        """云端兼容模式不保证接受未知字段，一律不下发（避免 400）。"""
        assert sampling_extras("qwen", seed=42, cache_prompt=False) == {}

    def test_providers_override_is_honoured(self):
        """判定规则可被显式注入，单测不依赖全局配置。"""
        assert sampling_extras(
            "qwen", seed=7, cache_prompt=None, providers=("qwen",)
        ) == {"seed": 7}

    def test_local_provider_set_matches_grammar_set(self):
        """两个集合同源：改了 GRAMMAR_PROVIDERS 必须意识到这里会跟着变。"""
        assert GRAMMAR_PROVIDERS == frozenset({"ollama", "llamacpp"})


# ---------------------------------------------------------------------------
# 4. gateway 注入 attempt
# ---------------------------------------------------------------------------


async def test_gateway_injects_attempt_index_for_ledger(monkeypatch):
    """第 1 次与第 2 次请求的 metadata 必须能区分（重试会换 max_tokens）。"""
    provider = _FakeProvider(["not-json", '{"specialty":"ent_eye"}'], max_retries=1)
    gateway = ModelGateway()
    monkeypatch.setitem(gateway._providers, ModelRole.MAIN, provider)

    result = await gateway.acomplete_model(
        ModelRole.MAIN,
        schema=_Out,
        system="s",
        user="u",
        task="routing",
    )

    assert result.specialty == "ent_eye"
    assert len(provider.requests) == 2
    assert provider.requests[0].metadata["attempt"] == 1
    assert provider.requests[1].metadata["attempt"] == 2
    assert provider.requests[0].metadata["attempts_total"] == 2
    # 既有键必须保留（专科名等由上层塞进 metadata）
    assert "attempt" in provider.requests[1].metadata


async def test_gateway_preserves_caller_metadata(monkeypatch):
    """注入 attempt 不能覆盖调用方已有的键（MockModel 依赖它们）。"""
    provider = _FakeProvider(['{"specialty":"ent"}'], max_retries=0)
    gateway = ModelGateway()
    monkeypatch.setitem(gateway._providers, ModelRole.SPECIALIST, provider)

    await gateway.acomplete_model(
        ModelRole.SPECIALIST,
        schema=_Out,
        system="s",
        user="u",
        task="specialist.ent_eye",
        metadata={"specialty": "ent_eye", "specialty_name": "五官科"},
    )

    meta = provider.requests[0].metadata
    assert meta["specialty"] == "ent_eye"
    assert meta["specialty_name"] == "五官科"
    assert meta["attempt"] == 1


# ---------------------------------------------------------------------------
# 5/6. 账本行格式与开关
# ---------------------------------------------------------------------------


class TestLedgerWriter:
    def test_writes_one_json_line_per_call(self, ledger_lines):
        log_model_call(event="model_call", task="routing", response_fp="abc", attempt=1)
        assert len(ledger_lines) == 1
        payload = json.loads(ledger_lines[0])
        assert payload["event"] == "model_call"
        assert payload["task"] == "routing"
        assert payload["response_fp"] == "abc"
        assert payload["attempt"] == 1

    def test_line_carries_trace_id_key(self, ledger_lines):
        log_model_call(event="model_call")
        payload = json.loads(ledger_lines[0])
        assert "trace_id" in payload  # 默认值 "-" 也算：键必须存在以便对齐日志

    def test_disabled_ledger_writes_nothing(self, ledger_lines, monkeypatch):
        """MODEL_CALL_LEDGER=0 时必须彻底静默（回滚路径）。

        这里替换的是 `ledger_enabled` 而不是 `settings.model_call_ledger`：
        `Settings` 是 frozen dataclass，直接 setattr 会抛
        FrozenInstanceError（dataclasses 把它定义成 AttributeError 的子类），
        替换函数引用更稳，也更贴近「关掉开关」这一真实语义。
        """
        monkeypatch.setattr(repro, "ledger_enabled", lambda: False)
        log_model_call(event="model_call")
        assert ledger_lines == []

    def test_defaults_keep_previous_behaviour(self):
        """三个新字段的默认值：前两个 None（不下发），账本开。"""
        assert settings.model_seed is None
        assert settings.model_cache_prompt is None
        assert settings.model_call_ledger is True


# ---------------------------------------------------------------------------
# P2-F1：账本补齐标准 ISO 时间戳
# ---------------------------------------------------------------------------
# 病灶：实测 logs/model_calls.jsonl 的行**只有 trace_id**、没有任何时间字段，
# 只能靠行序 + 相邻 app.log 行去猜「哪次调用是什么时候」——要回答
# 「这次劣化从哪一刻开始」就只能靠猜。


class TestF1LedgerTimestamp:
    def test_line_carries_timestamp_key(self, ledger_lines):
        log_model_call(event="model_call", task="routing")
        payload = json.loads(ledger_lines[0])
        assert "timestamp" in payload

    def test_timestamp_is_parseable_iso8601(self, ledger_lines):
        from datetime import datetime

        log_model_call(event="model_call")
        payload = json.loads(ledger_lines[0])
        # 标准库可直接解析 ⇒ 是真 ISO 8601，不是自定义格式
        parsed = datetime.fromisoformat(payload["timestamp"])
        assert parsed.tzinfo is not None, "必须带时区偏移，否则跨时区/UTC 对比会错"

    def test_timestamp_is_close_to_now(self, ledger_lines):
        from datetime import datetime, timezone

        log_model_call(event="model_call")
        payload = json.loads(ledger_lines[0])
        got = datetime.fromisoformat(payload["timestamp"])
        delta = abs((datetime.now(timezone.utc) - got.astimezone(timezone.utc)).total_seconds())
        assert delta < 10, f"时间戳偏离当前时间 {delta}s，可能写死或算错"

    def test_timestamp_not_overwriting_explicit_value(self, ledger_lines):
        """显式传入的 timestamp 优先（便于回放/补录与钉死）。"""
        log_model_call(event="model_call", timestamp="2020-01-01T00:00:00+08:00")
        payload = json.loads(ledger_lines[0])
        assert payload["timestamp"] == "2020-01-01T00:00:00+08:00"

    def test_timestamp_sits_beside_trace_id(self, ledger_lines):
        """两个「自动附加」字段都必须在，且不互相覆盖。"""
        log_model_call(event="model_call", task="final_answer")
        payload = json.loads(ledger_lines[0])
        assert "trace_id" in payload and "timestamp" in payload
        assert payload["task"] == "final_answer"

    def test_now_iso_helper_shape(self):
        """辅助函数直接单测：形如 `YYYY-MM-DDTHH:MM:SS.mmm+08:00`。"""
        import re

        from app.models.repro import _now_iso

        assert re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{2}:\d{2}", _now_iso()
        )

    def test_disabled_ledger_still_silent(self, ledger_lines, monkeypatch):
        """F1 不得破坏「关掉开关就彻底静默」这条既有契约。"""
        monkeypatch.setattr(repro, "ledger_enabled", lambda: False)
        log_model_call(event="model_call")
        assert ledger_lines == []
