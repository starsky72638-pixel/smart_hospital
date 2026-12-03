"""Model Gateway（对应完善程序文档第 34-36 节）。

职责边界：这是 **Agent 唯一允许调模型的地方**。
Agent 节点拿到的是「已校验的 Pydantic 对象」，而不是字符串或 dict。

文档第 34 节把模型层分成三层：

    模型角色（第 35/36 节）   main / specialist
        ↓
    模型提供商（providers）    openai-compat / mock
        ↓
    具体模型                 qwen3.5-omni-flash / qwen-plus

`ModelGateway` 承担最上面一层：按角色分发，并统一处理
**结构化输出解析与重试**（第 73 节原则九）。

为什么 `acomplete_model` 要做「带错误反馈的重试」
------------------------------------------------
模型第一次没给出合法 JSON 时，把 **Pydantic 的校验错误原文**回灌给它，
比单纯重发一次有效得多——模型能看到「哪个字段不对」并自我修正。
这是第 63 节失败处理在模型层的落地。
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import settings
from app.logging_config import get_logger
from app.models.base import (
    ChatModel,
    ModelError,
    ModelReply,
    ModelRequest,
    ModelRole,
    ModelTimeoutError,
)
from app.models.circuit import TimeoutCircuitBreaker
from app.models.json_utils import JsonParseError, extract_json
from app.models.providers import create_provider

logger = get_logger(__name__)

TSchema = TypeVar("TSchema", bound=BaseModel)

#: 进程内的连续超时熔断器（A2，2026-10-01）。
#: 为什么是模块级单例：熔断判据必须是**全局**的——按 provider 或按角色各记一份，
#: 会漏掉「主模型与专科模型交替超时」这种真实形态（实测挂死窗口内 8 种任务都超时）。
_timeout_circuit = TimeoutCircuitBreaker()


def reset_timeout_circuit() -> None:
    """清空熔断器状态（测试、配置热更新、人工恢复时用）。"""
    _timeout_circuit.reset()


def timeout_circuit_snapshot() -> dict[str, Any]:
    """暴露熔断器状态，供 `/api/health` 与日志观测。"""
    return _timeout_circuit.snapshot()


def _schema_payload(schema: type[BaseModel]) -> dict[str, Any]:
    """把 Pydantic 模型转成 Ollama grammar 可用的 JSON Schema。

    要点（都经实测确认）：

    1. **必须携带 `$defs`**。Pydantic 会把嵌套类型（枚举、子模型）放进 `$defs`，
       并在 `properties` 里用 `$ref` 引用它们。Ollama 的 grammar 能解析 `$ref`，
       但前提是 `$defs` 随 schema 一起下发——若只取 `properties` 而丢掉 `$defs`，
       Ollama 会报 ``cannot resolve $ref ... $defs not found``（HTTP 400）。
       因此这里保留 `raw["$defs"]`，而不是只留 type/properties/required。

    2. **剔除 `_framework_fields`**：模型声明了由框架代码填充、不该让模型输出的
       字段（如 SpecialistResult 的 model/latency_ms/status 等纯元信息），这些
       从 grammar 里删掉，避免模型浪费 token 去编它们。

    3. **剩余业务字段全部设为 required**：否则 required 只含 Pydantic 里真正
       必填的 `specialty`，模型会漏掉 symptoms_summary 等业务字段（实测空数组）。

    4. **注入 `_enum_overrides` 的枚举**：某些字段的取值必须是固定枚举（如
       RoutingDecision.specialties 的中文科室名），在 grammar 层锁死，从源头
       杜绝「幻觉 key」。对 list 字段注入 `items.enum`，标量字段注入 `enum`。
    """
    raw = schema.model_json_schema()
    props: dict[str, Any] = dict(raw.get("properties", {}))
    framework: set[str] = getattr(schema, "_framework_fields", set())
    for name in framework:
        props.pop(name, None)

    enum_overrides: dict[str, Any] = getattr(schema, "_enum_overrides", {}) or {}
    for field, values in enum_overrides.items():
        prop = props.get(field)
        if prop is None:
            continue
        if prop.get("type") == "array" and isinstance(prop.get("items"), dict):
            prop["items"] = {**prop["items"], "enum": list(values)}
        else:
            prop["enum"] = list(values)

    payload: dict[str, Any] = {
        "type": "object",
        "properties": props,
        "required": [name for name in props],
    }
    defs = raw.get("$defs")
    if defs:
        payload["$defs"] = defs
    return payload

#: 解析失败时追加给模型的纠正指令（第 63 节）
_CORRECTION = """

---
上一次的输出无法被解析为合法 JSON。错误如下：

{error}

请**只**输出一个 JSON 对象，不要有任何解释文字，不要使用 Markdown 代码围栏。
字段名必须与上面的示例完全一致。"""


class ModelGateway:
    """按角色分发模型调用，并负责结构化输出的解析与重试。

    实例是线程/协程安全的：提供商在首次使用时惰性创建并缓存，
    之后被所有请求共享（`AsyncOpenAI` 与 `MockModel` 都支持并发调用）。
    """

    def __init__(self) -> None:
        self._providers: dict[ModelRole, ChatModel] = {}

    # ---- 提供商管理 ----

    def provider(self, role: ModelRole) -> ChatModel:
        """取（并缓存）角色对应的提供商。

        惰性创建的意义：只用到专科模型时，主模型缺 API Key 不会导致启动失败。
        """
        provider = self._providers.get(role)
        if provider is None:
            provider = create_provider(role)
            self._providers[role] = provider
            logger.info(
                "模型提供商就绪 | 角色=%s | %s",
                role.value,
                provider.describe(),
            )
        return provider

    def describe(self) -> dict[str, Any]:
        """自描述信息，供 `/api/health` 展示（第 48 节）。

        刻意不实例化提供商：健康检查不应该因为缺 API Key 而抛错，
        那样反而看不出「服务是活的、只是模型没配好」。
        """
        info: dict[str, Any] = {
            "roles": {
                ModelRole.MAIN.value: _safe_describe(self, ModelRole.MAIN),
                ModelRole.SPECIALIST.value: _safe_describe(self, ModelRole.SPECIALIST),
            }
        }
        return info

    # ---- 调用 ----

    async def acomplete(
        self,
        role: ModelRole,
        *,
        system: str,
        user: str,
        images: tuple[str, ...] | list[str] = (),
        task: str = "",
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelReply:
        """发起一次调用，返回原始回复。

        需要结构化输出时请用 `acomplete_model`，它会保证返回合法对象。
        """
        request = ModelRequest(
            system=system,
            user=user,
            images=tuple(images),
            json_mode=json_mode,
            task=task,
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=dict(metadata or {}),
        )
        return await self.provider(role).acomplete(request)

    async def acomplete_model(
        self,
        role: ModelRole,
        *,
        schema: type[TSchema],
        system: str,
        user: str,
        images: tuple[str, ...] | list[str] = (),
        task: str = "",
        temperature: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TSchema:
        """调用模型并返回**已校验**的 Pydantic 对象。

        Args:
            schema: 期望的输出契约（`schemas/agent_io.py` 里的那些）。
            task: 节点标识，日志与 mock 分发都用它。

        Returns:
            通过校验的 schema 实例。

        Raises:
            ModelError: 重试耗尽仍无法得到合法输出。
        """
        provider = self.provider(role)
        attempts = max(1, provider.max_retries + 1)
        last_error: str = ""
        prompt = user
        # 重试输出上限阶梯（第 63 节失败处理的加强）：第 1 次请求与既有行为完全
        # 一致（**不传** max_tokens），从第 2 次起按 attempt 取阶梯值并 clamp 到
        # ≥ settings.model_max_tokens，使「输出超长被截断」这类失败在重试时可
        # 逃逸。阶梯为空 ⇒ 退回旧行为（始终不传）。**不改变任何解析语义**：
        # 抢救式补全一律不做，attempt 用尽仍在末尾抛 ModelError。
        ladder = tuple(settings.model_max_tokens_retry_ladder or ())
        floor_tokens = int(settings.model_max_tokens or 0)
        # 超时后**禁止**抬升输出上限（2026-10-01）。
        # 阶梯的既定用途是让「输出超长被截断」逃逸；超时不属于那一类。在本地慢解码
        # 上抬高预算会同时造成两个恶果：① 预算越大越不可能在固定超时内跑完，重试
        # 注定失败；② 客户端超时后 llama-server 不会立刻中断在跑的生成
        # （ggml-org/llama.cpp#11414：cancel 只被打印、生成继续到自然结束），
        # 被抬高的上限直接拉长槽位被占用的时长，把后续所有请求一起拖住。
        escalate = True

        # A2：熔断优先于一切重试逻辑。命中时**根本不碰 provider** ——
        # 「不再下发」正是打断僵尸槽位自我加重循环的唯一手段（见 circuit.py）。
        allowed, circuit_reason = _timeout_circuit.allow(
            threshold=settings.model_timeout_circuit_threshold,
            cooldown=settings.model_timeout_circuit_cooldown,
        )
        if not allowed:
            logger.error(
                "模型超时熔断中，直接失败 | 任务=%s | %s", task or "-", circuit_reason
            )
            # retryable=False：这是本进程自己下的判断，重试毫无意义。
            raise ModelTimeoutError(circuit_reason, retryable=False)

        for attempt in range(1, attempts + 1):
            retry_max_tokens: int | None = None
            if attempt >= 2 and ladder and escalate:
                level = ladder[min(attempt - 1, len(ladder) - 1)]
                retry_max_tokens = max(level, floor_tokens)
                logger.info(
                    "重试提升输出上限 | 任务=%s | 第%d/%d次 | max_tokens=%d",
                    task or "-",
                    attempt,
                    attempts,
                    retry_max_tokens,
                )
            try:
                # P0：把「第几次尝试」交给 provider，供账本区分首跑与重试。
                # 为什么必须记：第 2 次起 max_tokens 会换成阶梯值（见下），
                # 于是「同一次问诊的两条记录」参数并不相同——不记 attempt 就
                # 无法判断差异来自参数变化还是模型自身不稳定。
                # 只加键、不改既有键，MockModel 读的是它认识的固定几个键。
                call_metadata = {
                    **dict(metadata or {}),
                    "attempt": attempt,
                    "attempts_total": attempts,
                }
                reply = await provider.acomplete(
                    ModelRequest(
                        system=system,
                        user=prompt,
                        images=tuple(images),
                        json_mode=True,
                        json_schema=_schema_payload(schema),
                        task=task,
                        temperature=temperature,
                        max_tokens=retry_max_tokens,
                        metadata=call_metadata,
                    )
                )
            except ModelError as exc:
                # 传输层失败（连接/超时/限流等）：永久性错误立即失败，不浪费退避；
                # 可重试错误与解析失败共用同一退避预算。
                if not getattr(exc, "retryable", True):
                    raise
                if isinstance(exc, ModelTimeoutError):
                    # A2：先记账，再决定是否重试。记账必须在 raise 之前，
                    # 否则「快速失败」路径就永远不会累计到熔断阈值。
                    just_opened = _timeout_circuit.record_timeout(
                        threshold=settings.model_timeout_circuit_threshold,
                        cooldown=settings.model_timeout_circuit_cooldown,
                    )
                    if just_opened:
                        logger.error(
                            "模型连续超时达阈值，已熔断 | 任务=%s | 阈值=%d | 冷却=%.0fs | "
                            "后续请求将直接失败，不再制造僵尸槽位",
                            task or "-",
                            settings.model_timeout_circuit_threshold,
                            settings.model_timeout_circuit_cooldown,
                        )
                    if not settings.model_timeout_retry:
                        # 快速失败：本地 llama-server 上重试超时是**反向优化**——
                        # 同一条 prompt 在同一条慢解码路径上只会同样超时，而每次
                        # 尝试都会在服务端留下一个占用整个生成长度的僵尸槽位。
                        # 实测：MODEL_MAX_RETRIES=2 ⇒ 单节点一次超时 = 3 次下发 = 360s。
                        logger.error(
                            "超时快速失败（不重试）| 任务=%s | 第%d/%d次 | 已下发 %d 次请求 | %s",
                            task or "-",
                            attempt,
                            attempts,
                            attempt,
                            str(exc).replace("\n", " ")[:200],
                        )
                        raise
                if isinstance(exc, ModelTimeoutError) and escalate:
                    escalate = False
                    logger.warning(
                        "超时不抬升输出上限 | 任务=%s | 第%d/%d次 | "
                        "后续重试沿用默认上限（%d）——本地慢解码下抬高预算只会更晚结束，"
                        "并拉长服务端槽位占用",
                        task or "-",
                        attempt,
                        attempts,
                        floor_tokens,
                    )
                last_error = str(exc)
                logger.warning(
                    "模型调用失败（可重试）| 任务=%s | 第%d/%d次 | %s",
                    task or "-",
                    attempt,
                    attempts,
                    last_error.replace("\n", " ")[:300],
                )
                if attempt >= attempts:
                    break
                # 传输错误不拼纠正提示（那是给解析失败用的），保持原始用户消息
                prompt = user
                await asyncio.sleep(min(2 ** (attempt - 1), 4))
                continue

            # A2：拿到回复即证明「服务端还在服务、槽位还在正常释放」⇒ 连续超时计数清零。
            # 刻意放在解析之前：解析失败是模型输出问题，不是服务端可用性问题，
            # 不应该让熔断器误以为服务端仍处于挂死状态。
            _timeout_circuit.record_success()

            try:
                payload = extract_json(reply.text)
                if not isinstance(payload, dict):
                    raise JsonParseError(
                        f"期望 JSON 对象，实际得到 {type(payload).__name__}"
                    )
                return schema.model_validate(payload)
            except (JsonParseError, ValidationError) as exc:
                last_error = str(exc)
                logger.warning(
                    "结构化输出解析失败 | 任务=%s | 第%d/%d次 | %s",
                    task or "-",
                    attempt,
                    attempts,
                    last_error.replace("\n", " ")[:300],
                )
                prompt = user + _CORRECTION.format(error=last_error)

        raise ModelError(
            f"模型连续 {attempts} 次未能完成 {schema.__name__} 调用"
            f"（任务 {task or '-'}）。最后一次错误：{last_error}"
        )

    async def aclose(self) -> None:
        """释放所有已创建的提供商连接。"""
        for role, provider in list(self._providers.items()):
            try:
                await provider.aclose()
            except Exception as exc:  # noqa: BLE001 - 关闭失败不应阻塞退出
                logger.warning("关闭模型提供商失败 | 角色=%s | %s", role.value, exc)
        self._providers.clear()


def _safe_describe(gateway: ModelGateway, role: ModelRole) -> dict[str, Any]:
    """取角色描述，缺配置时返回可读说明而不是抛错。"""
    try:
        return gateway.provider(role).describe()
    except ModelError as exc:
        return {"role": role.value, "configured": False, "error": str(exc)}


@lru_cache(maxsize=1)
def get_gateway() -> ModelGateway:
    """返回全局 Model Gateway（进程内单例）。"""
    gateway = ModelGateway()
    logger.info("Model Gateway 就绪 | %s", gateway.describe())
    return gateway


def reset_gateway() -> None:
    """清空单例（测试与配置热更新用）。

    注意：调用方有责任先 `await close_gateway()` 释放连接。
    """
    get_gateway.cache_clear()


async def close_gateway() -> None:
    """关闭单例持有的连接，供应用 lifespan 退出时调用。"""
    gateway = get_gateway()
    await gateway.aclose()


__all__ = [
    "ModelGateway",
    "close_gateway",
    "get_gateway",
    "reset_gateway",
    "reset_timeout_circuit",
    "timeout_circuit_snapshot",
]
