"""Agent Adapter（对应完善程序文档第 28、29、62、63 节）。

职责边界：**隔离 MCP 层和 Agent 层**。

第 29 节：

> Agent Adapter 的作用是隔离 MCP 层和 Agent 层。这样未来即使 MCP 发生变化、
> Agent 框架发生变化、子 Agent 部署方式发生变化，也不会影响业务层。

具体隔离掉三件事：

1. **协议形状** —— 业务层交出一个 `SpecialistRequest`，
   适配器负责把它包成 MCP 的 `{"payload": {...}}` 并解析回 `SpecialistResult`。
2. **失败语义** —— 第 64 节要求「任何子 Agent 失败都不能编造结果」。
   适配器把任何 MCP 层异常转成 `SpecialistResult.unavailable()`，
   让融合节点看到的永远是**结构化、可如实转述**的失败，
   而不是一个需要 try/except 的异常。
3. **重试策略** —— 第 63 节的「调用失败重试一次」在这里实现。
   注意这与模型层重试是两件事：模型层重试的是**一次模型调用**，
   这里重试的是**整次 MCP 工具调用**（可能包含了若干次模型调用）。

第 62 节的并行执行由 `call_many()` 承担：多个专科并发调用，
任何一个失败都不影响其他专科的结果。
"""

from __future__ import annotations

import asyncio
from typing import Iterable

from app.config import settings
from app.config.agent_config import SpecialtySpec
from app.logging_config import get_logger
from app.mcp.client import MCPClient, MCPError, get_mcp_client
from app.schemas.agent_io import SpecialistRequest, SpecialistResult

logger = get_logger(__name__)


class SpecialistAgentAdapter:
    """业务层调用专科能力的**唯一**入口。

    业务层（`graph/` 节点）不应该 import `mcp.client`，
    这正是第 29 节要求的效果：换传输方式时这个类改了，业务层不知道。
    """

    def __init__(
        self,
        client: MCPClient | None = None,
        *,
        retries: int | None = None,
    ) -> None:
        self._client = client
        self._retries = settings.agent_specialist_retries if retries is None else retries

    @property
    def client(self) -> MCPClient:
        """惰性取客户端。

        惰性而不是构造时取：`get_mcp_client()` 会构造整个 MCP Server，
        在只想做单元测试的场景里（注入假 client）不应该触发它。
        """
        return self._client if self._client is not None else get_mcp_client()

    async def call(
        self, spec: SpecialtySpec, request: SpecialistRequest
    ) -> SpecialistResult:
        """调用一个专科能力，**永远**返回 `SpecialistResult`。

        失败时返回 `status=unavailable` 的结果（第 64 节），不抛异常——
        调用方是并行的图节点，抛异常会让「其他专科的结果」也一起丢掉。
        """
        arguments = {"payload": request.model_dump(mode="json")}
        attempts = max(1, self._retries + 1)
        last_error = ""

        for attempt in range(1, attempts + 1):
            try:
                payload = await self.client.call_tool(spec.mcp_tool, arguments)
                return self._to_result(spec, payload)
            except MCPError as exc:
                last_error = str(exc)
                logger.warning(
                    "MCP 专科调用失败 | %s | 第%d/%d次 | %s",
                    spec.key,
                    attempt,
                    attempts,
                    last_error,
                )
            except Exception as exc:  # noqa: BLE001 - 兜底，绝不让异常穿到图节点
                last_error = f"{type(exc).__name__}: {exc}"
                logger.exception("MCP 专科调用出现未预期异常 | %s", spec.key)

        return SpecialistResult.unavailable(
            spec.key,
            spec.name,
            _humanize(last_error),
            **_failure_identity(spec),
        )

    async def call_many(
        self,
        specs: Iterable[SpecialtySpec],
        request: SpecialistRequest,
        *,
        parallel: bool | None = None,
    ) -> dict[str, SpecialistResult]:
        """并发调用多个专科（第 62 节并行执行）。

        Args:
            specs: 要调用的专科。
            request: 统一的输入上下文（第 19 节）。
            parallel: 是否并发，默认取 `AGENT_PARALLEL_SPECIALISTS`。
                串行只用于排查问题（日志好读），生产路径应当并发。

        Returns:
            专科 key → 结果。**部分失败不影响其余**：
            每个专科要么给出结论，要么给出 unavailable 占位。
        """
        items = list(specs)
        if not items:
            return {}

        use_parallel = (
            settings.agent_parallel_specialists if parallel is None else parallel
        )
        if not use_parallel or len(items) == 1:
            results: dict[str, SpecialistResult] = {}
            for spec in items:
                results[spec.key] = await self.call(spec, request)
            return results

        gathered = await asyncio.gather(
            *(self.call(spec, request) for spec in items)
        )
        return {spec.key: result for spec, result in zip(items, gathered, strict=True)}

    @staticmethod
    def _to_result(spec: SpecialtySpec, payload: dict) -> SpecialistResult:
        """把 MCP 返回值还原成领域对象。

        专科身份以注册表为准：即使工具返回的 key 不对（不该发生），
        也以我们请求的那个专科为准，避免结果串到别的专科名下。
        """
        try:
            result = SpecialistResult.model_validate(payload)
        except Exception as exc:  # noqa: BLE001 - 工具返回值不符合契约
            logger.error(
                "MCP 工具返回值不符合 SpecialistResult 契约 | %s | %s", spec.key, exc
            )
            return SpecialistResult.unavailable(
                spec.key,
                spec.name,
                "专科返回的数据格式不正确",
                **_failure_identity(spec),
            )

        result.specialty = spec.key
        result.specialty_name = spec.name or result.specialty_name
        if result.status == "ok" and not result.is_usable:
            result.status = "ok"

        # 失败行回填「本来跑在什么上」。放在这里而不是各个失败点，
        # 是因为**只有 `_to_result` 看得到全部三条失败路径**：
        #   ① `SpecialistAgent.analyze()` 内部捕获 ModelError 后自建的占位结果
        #      （最常见——模型欠费、限流、超时都走这条）；
        #   ② MCP 传输层异常，工具根本没跑起来；
        #   ③ 工具返回值不符合 SpecialistResult 契约。
        # ① 的三件元信息在 Agent 那边就能填，②③ 不能；分散实现迟早会分叉，
        # 于是统一在这一处补齐 —— 对 ① 是幂等覆盖同值，对 ②③ 是唯一的来源。
        if not result.is_usable:
            for field, value in _failure_identity(spec).items():
                if not getattr(result, field, ""):
                    setattr(result, field, value)
        return result


def _failure_identity(spec: SpecialtySpec) -> dict[str, str]:
    """一次**失败的**专科调用「本来会跑在什么上」：模型名 + Prompt id/版本。

    ⚠ 存在的理由：`analyses` 表里一行 `status=unavailable` 如果
    `model` 与 `prompt_version` 都是空的，事后排查就只剩一句「皮肤科失败了」，
    看不到它当时跑在哪个模型、哪一版提示词上——而
    「换了模型之后这个专科开始失败」「Prompt 改过之后解析不出结果」
    恰恰是最常见的两种故障来源。失败行同样要能回答这两个问题。

    模型名取自 Gateway **实际使用的** provider（`model_name`），
    而不是配置里的名字：mock 模式下两者不同，而落库的应当是真正被调用的那个。

    惰性导入：`app.prompts` 与 `app.models` 在导入期会构造单例并打日志，
    放在函数内可以让「只注入假 client 的单元测试」不必把它们拉起来。
    """
    from app.config import settings
    from app.models import ModelRole, get_gateway
    from app.prompts import get_prompt_manager

    try:
        model = get_gateway().provider(ModelRole.SPECIALIST).model_name
    except Exception:  # noqa: BLE001 - 拿不到模型名不该把失败本身变成二次故障
        model = settings.specialist_model.model
    return {
        "model": model,
        "prompt_id": spec.prompt_id,
        "prompt_version": get_prompt_manager().version_of(spec.prompt_id),
    }


def _humanize(raw: str) -> str:
    """把错误压成一行技术摘要，写进 Trace 与数据库。

    与 `SpecialistAgent._humanize_error()` 同源：这里的内容不展示给用户，
    面向用户的措辞由 `SpecialistResult.unavailable()` 生成。
    """
    text = (raw or "").strip().replace("\n", " ")
    if len(text) > 200:
        text = text[:200] + "…"
    return text or "专科分析暂时不可用"


def get_adapter() -> SpecialistAgentAdapter:
    """构造默认适配器。"""
    return SpecialistAgentAdapter()


__all__ = [
    "SpecialistAgentAdapter",
    "get_adapter",
]
