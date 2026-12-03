"""P1 回归护栏：模型角色配置的解析契约（2026-09-28 引擎切换时修的两处问题）。

被钉住的两个行为
----------------
1. **per-role 模型名的键名**。
   旧代码在 `_build_model_role` 里把 `prefix` 又拼了一次 `_MODEL_NAME`，
   `prefix="MAIN_MODEL"` 时实际去找 `MAIN_MODEL_MODEL_NAME` —— 这个键全仓零出现，
   而 `.env` 与 `docs/RUNBOOK.md` 写的都是 `MAIN_MODEL_NAME`。
   后果是 per-role 覆盖**静默失效**（不报错、不告警），两个角色都退回 `MODEL_NAME`。
   修法取加法：`{prefix}_NAME` 优先，旧的 `{prefix}_MODEL_NAME` 继续可用。

2. **grammar 供应商集合**。
   `providers.py` 原来用 `settings.model_provider == "ollama"` 决定要不要下发
   `response_format=json_schema`。这个硬编码比较在换引擎时**静默**关掉 grammar
   （枚举不再被锁死，模型可以吐目录外的科室 key），属于最难发现的一类回归。
   现在改为集合判断，本文件同时钉住集合内容与两个预设的运行期开关一致性。

这两个都不是「读代码能看出来」的问题：前者要跑一次才知道键名不对，
后者只在换 provider 时才暴露。所以用测试锁住。
"""

from __future__ import annotations

from app.config import (
    GRAMMAR_PROVIDERS,
    PROVIDER_PRESETS,
    _build_model_role,
)


#: 会被 `_build_model_role` 读取的所有环境变量键。
#: 测试必须先把它们清干净 —— `conftest.py` 会加载真实 `.env`，
#: 里面正设着 `MODEL_NAME=qwen25vl-sft:7b`，不清就会把断言「碰巧」蒙对。
_ALL_KEYS = (
    "MODEL_NAME",
    "MAIN_MODEL_NAME",
    "MAIN_MODEL_MODEL_NAME",
    "SPECIALIST_MODEL_NAME",
    "SPECIALIST_MODEL_MODEL_NAME",
)


def _clean(monkeypatch) -> None:
    for key in _ALL_KEYS:
        monkeypatch.delenv(key, raising=False)


def _role(monkeypatch, prefix: str = "MAIN_MODEL", model_key: str = "vision_model"):
    """构造一个角色配置。

    **不清理环境**：由调用方（`_clean` + 各自 setenv）决定输入，
    避免「辅助函数把测试刚设的键删掉」这种自己咬自己的写法。
    """
    return _build_model_role(
        prefix,
        provider="llamacpp",
        preset=PROVIDER_PRESETS["llamacpp"],
        default_model_key=model_key,
        global_api_key="k",
        global_base_url="http://127.0.0.1:8080/v1",
        default_timeout=1.0,
        default_temperature=0.0,
        default_retries=1,
    )


class TestPerRoleModelNameResolution:
    """键名解析的优先级链：`{prefix}_NAME` → `{prefix}_MODEL_NAME` → `MODEL_NAME` → 预设。"""

    def test_falls_back_to_preset(self, monkeypatch):
        _clean(monkeypatch)
        r = _role(monkeypatch)
        assert r.model == PROVIDER_PRESETS["llamacpp"]["vision_model"]
        assert r.name == r.model, "两个字段应始终一致，避免 health 里显示的名字与实际请求的不符"

    def test_global_model_name_wins_over_preset(self, monkeypatch):
        _clean(monkeypatch)
        monkeypatch.setenv("MODEL_NAME", "global-model")
        r = _role(monkeypatch)
        assert r.model == "global-model"

    def test_per_role_key_is_live(self, monkeypatch):
        """★ 核心回归点：`{prefix}_NAME` 必须能覆盖 `MODEL_NAME`。

        修复前这条会失败 —— 键名被拼成了 `MAIN_MODEL_MODEL_NAME`。
        """
        _clean(monkeypatch)
        monkeypatch.setenv("MODEL_NAME", "global-model")
        monkeypatch.setenv("MAIN_MODEL_NAME", "main-only")
        r = _role(monkeypatch)
        assert r.model == "main-only"

    def test_legacy_double_suffix_still_honored(self, monkeypatch):
        """旧的 `{prefix}_MODEL_NAME` 形式不能被这次修复弄坏（加法而非改名）。"""
        _clean(monkeypatch)
        monkeypatch.setenv("MODEL_NAME", "global-model")
        monkeypatch.setenv("MAIN_MODEL_MODEL_NAME", "legacy-form")
        r = _role(monkeypatch)
        assert r.model == "legacy-form"

    def test_documented_key_beats_legacy_key(self, monkeypatch):
        _clean(monkeypatch)
        monkeypatch.setenv("MAIN_MODEL_NAME", "documented")
        monkeypatch.setenv("MAIN_MODEL_MODEL_NAME", "legacy-form")
        r = _role(monkeypatch)
        assert r.model == "documented"

    def test_specialist_and_main_are_independent(self, monkeypatch):
        _clean(monkeypatch)
        monkeypatch.setenv("MAIN_MODEL_NAME", "main-only")
        monkeypatch.setenv("SPECIALIST_MODEL_NAME", "spec-only")
        main = _role(monkeypatch, "MAIN_MODEL", "vision_model")
        spec = _role(monkeypatch, "SPECIALIST_MODEL", "text_model")
        assert (main.model, spec.model) == ("main-only", "spec-only")


class TestGrammarProviderSet:
    """grammar（json_schema 硬约束）的开关必须覆盖所有本地端点。"""

    def test_local_endpoints_are_covered(self):
        assert "ollama" in GRAMMAR_PROVIDERS
        assert "llamacpp" in GRAMMAR_PROVIDERS

    def test_cloud_provider_not_included(self):
        # 阿里云兼容模式不保证支持 json_schema，必须回退 json_object
        assert "qwen" not in GRAMMAR_PROVIDERS

    def test_every_local_preset_is_grammar_capable(self):
        """本地预设（有 base_url 指向 127.0.0.1 的）都应在集合里。

        防止以后再加一个本地引擎预设时忘了登记 —— 那会静默丢掉枚举锁。
        """
        for name, preset in PROVIDER_PRESETS.items():
            if str(preset.get("base_url", "")).startswith("http://127.0.0.1"):
                assert name in GRAMMAR_PROVIDERS, f"本地预设 {name} 未登记进 GRAMMAR_PROVIDERS"


class TestPresetParity:
    """llamacpp 必须与 ollama 的运行期开关逐项相同。

    这是「切引擎不改变下发参数」的依据：验收全部跑是在 ollama 预设下做的，
    只换 base_url 到 llama-server。若这两个预设的开关漂了，
    已验收的行为就不再等于生产行为。
    """

    KEYS = ("send_modalities", "json_response_format", "repeat_penalty")

    def test_runtime_flags_match_ollama(self):
        o, l = PROVIDER_PRESETS["ollama"], PROVIDER_PRESETS["llamacpp"]
        for k in self.KEYS:
            assert l.get(k) == o.get(k), f"{k} 与 ollama 预设不一致：{l.get(k)} != {o.get(k)}"

    def test_llamacpp_points_at_local_llama_server(self):
        assert PROVIDER_PRESETS["llamacpp"]["base_url"] == "http://127.0.0.1:8080/v1"
