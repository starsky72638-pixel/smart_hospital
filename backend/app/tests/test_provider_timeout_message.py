"""回归护栏：超时文案必须报「本角色实际生效」的上限与键名（2026-09-30）。

被钉住的行为
------------
`providers.py::_translate_error` 曾在超时分支打印 `settings.agent_node_timeout`
（即 `.env` 的 `AGENT_NODE_TIMEOUT`，默认 180），但真正约束 SDK 调用的是
**角色级** `MAIN_MODEL_TIMEOUT` / `SPECIALIST_MODEL_TIMEOUT`
（`config/__init__.py` 的 `_build_model_role` 读取后注入 `AsyncOpenAI(timeout=...)`），
且角色级键的优先级高于全局 `MODEL_TIMEOUT`。

实测症状：日志写「模型调用超时（当前上限 180 秒）」，而模型调用账本里
`latency_ms = 120026` 被切断 —— 文案与实际生效值差 60 秒，用户照着提示去调
`MODEL_TIMEOUT` 对 main 角色毫无效果。

为什么值得用测试锁住：两处配置读取都是「合法」的，读代码看不出谁在生效；
只有把文案与**实际切断时刻**对账才会暴露。修法是让文案直接引用实例上
保存的生效值。
"""

from __future__ import annotations

import httpx
import openai
import pytest

from app.config import ModelRoleSettings
from app.models.base import ModelRole, ModelTimeoutError
from app.models.providers import OpenAICompatModel


def _role_settings(role: ModelRole, timeout: float) -> ModelRoleSettings:
    """造一份不依赖真实 `.env` 的角色配置（api_key 只为通过构造期校验）。"""
    return ModelRoleSettings(
        name=role.value,
        model="test-model",
        base_url="http://127.0.0.1:1/v1",
        api_key="test-key",
        timeout=timeout,
        temperature=0.0,
        max_retries=2,
    )


def _timeout_error() -> openai.APITimeoutError:
    return openai.APITimeoutError(request=httpx.Request("POST", "http://127.0.0.1:1/v1"))


@pytest.mark.parametrize(
    ("role", "timeout", "env_key"),
    [
        (ModelRole.MAIN, 120.0, "MAIN_MODEL_TIMEOUT"),
        (ModelRole.SPECIALIST, 37.0, "SPECIALIST_MODEL_TIMEOUT"),
    ],
)
def test_timeout_message_reports_effective_role_timeout(
    role: ModelRole, timeout: float, env_key: str
) -> None:
    provider = OpenAICompatModel(role, _role_settings(role, timeout))
    err = provider._translate_error(_timeout_error())
    text = str(err)

    assert f"{timeout:.0f} 秒" in text, f"文案未报出生效值 {timeout:.0f} 秒：{text}"
    assert env_key in text, f"文案未点出实际生效的键 {env_key}：{text}"
    assert err.retryable is True, "超时可重试这一语义不能被文案改动带偏"
    # 类型必须能被 gateway 识别：超时**不参与**重试阶梯抬升（2026-10-01）。
    # 退化成裸 ModelError ⇒ 上述闸门失效且不报错，故在此钉死。
    assert isinstance(err, ModelTimeoutError), (
        "超时必须抛 ModelTimeoutError，否则 gateway 无法把它与普通可重试错误分开"
    )


def test_timeout_message_differs_between_roles() -> None:
    """两个角色若拿到同一句文案，说明又退回去读全局值了。"""
    main = OpenAICompatModel(ModelRole.MAIN, _role_settings(ModelRole.MAIN, 120.0))
    specialist = OpenAICompatModel(
        ModelRole.SPECIALIST, _role_settings(ModelRole.SPECIALIST, 45.0)
    )
    main_text = str(main._translate_error(_timeout_error()))
    specialist_text = str(specialist._translate_error(_timeout_error()))
    assert main_text != specialist_text
