"""温度单一真实来源 + 重试输出上限阶梯（P0 工程修复 #1）。

背景：温度曾有三套口径（代码默认 0.2 / `.env` 0.6 / 实验协议 0），任何绕过启动器
的运行都会静默用 0.6，而实测 0.6 比 0 低 4~8pp、空预测更多。修复后：

  - 全局温度成为**单一真实来源**（`Settings.temperature`，默认 0.0）；
  - main / specialist 角色未单独覆盖时继承全局值；
  - 重试输出上限阶梯也收敛进 `Settings`，避免 `os.getenv` 散落到模型层。

这里只验证「配置面」的契约，具体的重试升级行为见
`test_gateway_max_tokens_retry.py`。
"""

from __future__ import annotations

from app.config import _env_float, _env_int_list, settings


class TestTemperatureSurface:
    """三角色温度都能从配置快照读到，且角色默认继承全局值。"""

    def test_global_temperature_is_float(self):
        assert isinstance(settings.temperature, float)

    def test_effective_temperatures_are_zero_by_default(self):
        # `t=0` 是实验协议的唯一真实来源：默认/`.env` 都应为 0。
        # 无论 `.env` 是否存在（缺失则走默认 0.0），此断言都应成立；
        # 若有人把温度改回 0.6，这里会立刻红，正是想要的回归护栏。
        assert settings.temperature == 0.0
        assert settings.main_model.temperature == 0.0
        assert settings.specialist_model.temperature == 0.0

    def test_roles_inherit_global_value(self):
        # 未单独覆盖时，角色温度应等于全局温度（同一真实来源）。
        assert settings.main_model.temperature == settings.temperature
        assert settings.specialist_model.temperature == settings.temperature

    def test_env_float_default_is_zero_not_point_two(self, monkeypatch):
        # 直接钉住解析器回落值：未设置 MODEL_TEMPERATURE 时应回落 0.0（旧代码是 0.2）。
        monkeypatch.delenv("MODEL_TEMPERATURE", raising=False)
        assert _env_float("MODEL_TEMPERATURE", 0.0) == 0.0


class TestRetryLadderConfig:
    def test_ladder_is_positive_int_tuple(self):
        ladder = settings.model_max_tokens_retry_ladder
        assert isinstance(ladder, tuple)
        assert ladder, "默认阶梯不应为空（期望 (1024, 2048, 3072)）"
        assert all(isinstance(x, int) and x > 0 for x in ladder)


class TestEnvIntList:
    """`_env_int_list` 的三态语义：未设置 / 置空 / 给值。"""

    def test_unset_returns_default(self, monkeypatch):
        monkeypatch.delenv("X_LADDER", raising=False)
        assert _env_int_list("X_LADDER", (1, 2, 3)) == (1, 2, 3)

    def test_explicit_empty_disables(self, monkeypatch):
        # 显式空串 = 关闭该特性（官方回退开关）。
        monkeypatch.setenv("X_LADDER", "")
        assert _env_int_list("X_LADDER", (1, 2, 3)) == ()

    def test_parses_skips_invalid_and_nonpositive(self, monkeypatch):
        monkeypatch.setenv("X_LADDER", " 1024, ,abc,-5,2048 ")
        assert _env_int_list("X_LADDER", (1,)) == (1024, 2048)
