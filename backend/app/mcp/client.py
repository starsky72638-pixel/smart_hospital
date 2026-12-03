"""MCP 客户端：进程内长连接（对应完善程序文档第 29 节）。

职责边界：**只管 MCP 协议**——建立会话、列工具、调工具、把协议错误转成
`MCPError`。不含任何医疗逻辑。

传输方式
--------
第 29 节要求「MCP 发生变化不影响业务层」，因此传输方式被隔离在这里。
当前用**进程内内存流**（`create_client_server_memory_streams`）：

- 是**真实的 MCP 协议**（JSON-RPC over anyio 内存流），不是函数直调。
  工具契约、参数校验、错误语义全部走协议，
  所以将来换成 stdio 或 HTTP 时业务代码不会有行为差异。
- 没有子进程，不需要额外端口，Windows 上也不会有进程管理麻烦。
- 实测同一 `ClientSession` 上 6 路并发 `call_tool` 结果全部正确，
  支撑第 62 节的并行子 Agent 执行。

要切到 stdio，只需把 `start()` 里的流换成 `mcp.client.stdio.stdio_client`
并改用 `MCPServer.run_stdio_async()`；`adapter.py` 与业务层无需改动。
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, suppress
from typing import Any

from mcp.client.session import ClientSession
from mcp.server.mcpserver import MCPServer
from mcp.shared.memory import create_client_server_memory_streams

from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

#: 关闭会话时等待的超时。超过就强制取消服务端任务，避免服务退出被卡住。
_CLOSE_TIMEOUT = 5.0


class MCPError(RuntimeError):
    """MCP 协议层错误（连接未建立、工具不存在、工具执行失败等）。"""


class MCPClient:
    """进程内 MCP 会话（长生命周期）。

    一个实例持有一份 ClientSession 与服务端任务，全程复用。
    每次问诊都重连一次既慢又会让服务端重复初始化。
    """

    def __init__(self, server: MCPServer) -> None:
        self._server = server
        self.server_name = server.name or settings.mcp_server_name
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._server_task: asyncio.Task[None] | None = None
        self._tool_names: list[str] = []

    # ---- 生命周期 ----

    @property
    def is_running(self) -> bool:
        return self._session is not None and self._stack is not None

    async def start(self) -> None:
        """建立会话并缓存工具清单。重复调用是安全的。"""
        if self.is_running:
            return

        lowlevel = getattr(self._server, "_lowlevel_server", None)
        if lowlevel is None:
            raise MCPError(
                "MCPServer 内部结构发生变化（缺少 _lowlevel_server），"
                "无法在进程内启动。请检查 mcp 版本是否与 requirements.txt 一致。"
            )

        stack = AsyncExitStack()
        try:
            streams = await stack.enter_async_context(
                create_client_server_memory_streams()
            )
            client_streams, server_streams = streams
            client_read, client_write = client_streams
            server_read, server_write = server_streams

            self._server_task = asyncio.create_task(
                lowlevel.run(
                    server_read,
                    server_write,
                    lowlevel.create_initialization_options(),
                ),
                name=f"mcp-server-{self.server_name}",
            )

            session = await stack.enter_async_context(
                ClientSession(client_read, client_write)
            )
            await session.initialize()
        except Exception as exc:  # noqa: BLE001 - 启动失败要清理干净再抛
            with suppress(Exception):
                await stack.aclose()
            await self._cancel_server_task()
            raise MCPError(f"MCP 会话建立失败：{exc}") from exc

        self._stack = stack
        self._session = session

        await self.refresh_tools()
        logger.info(
            "MCP 会话就绪 | 服务=%s | 工具=%s", self.server_name, self._tool_names
        )

    async def stop(self) -> None:
        """关闭会话与服务端任务。重复调用是安全的。"""
        stack, self._stack = self._stack, None
        self._session = None

        if stack is not None:
            try:
                await asyncio.wait_for(stack.aclose(), timeout=_CLOSE_TIMEOUT)
            except (TimeoutError, asyncio.TimeoutError):
                logger.warning("MCP 会话关闭超时，强制取消服务端任务")
            except Exception as exc:  # noqa: BLE001 - 关闭失败不应阻塞退出
                logger.warning("MCP 会话关闭异常 | %s", exc)

        await self._cancel_server_task()
        self._tool_names = []
        logger.info("MCP 会话已关闭 | 服务=%s", self.server_name)

    async def _cancel_server_task(self) -> None:
        task, self._server_task = self._server_task, None
        if task is None or task.done():
            return
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task

    # ---- 工具 ----

    async def refresh_tools(self) -> list[str]:
        """从服务端重新拉取工具清单。"""
        session = self._require_session()
        result = await session.list_tools()
        self._tool_names = [tool.name for tool in result.tools]
        return self._tool_names

    def tool_names(self) -> list[str]:
        """已缓存的工具名清单（供 `/api/health` 与能力发现使用）。"""
        return list(self._tool_names)

    def has_tool(self, name: str) -> bool:
        return name in self._tool_names

    async def call_tool(
        self, name: str, arguments: dict[str, Any], *, timeout: float | None = None
    ) -> dict[str, Any]:
        """调用一个 MCP 工具并返回解析后的 JSON 结果。

        Args:
            name: 工具名（如 `dermatology_analysis`）。
            arguments: 工具参数。注意 MCP 会把工具函数的参数名作为顶层 key，
                所以专科工具要传 `{"payload": {...}}`。
            timeout: 超时秒数，默认取 `MCP_CALL_TIMEOUT`。

        Returns:
            工具返回的 dict。

        Raises:
            MCPError: 会话未建立、工具不存在、工具执行失败或超时。
        """
        session = self._require_session()
        limit = settings.mcp_call_timeout if timeout is None else timeout

        try:
            result = await asyncio.wait_for(
                session.call_tool(name, arguments), timeout=limit
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise MCPError(f"MCP 工具 {name} 调用超时（>{limit:.0f} 秒）") from exc
        except MCPError:
            raise
        except Exception as exc:  # noqa: BLE001 - 统一转换为协议层异常
            raise MCPError(f"MCP 工具 {name} 调用失败：{type(exc).__name__}: {exc}") from exc

        if result.is_error:
            raise MCPError(f"MCP 工具 {name} 执行失败：{_first_text(result)}")

        return _parse_payload(name, result)

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise MCPError("MCP 会话尚未建立。请确认应用 lifespan 已调用 start()。")
        return self._session


def _first_text(result: Any) -> str:
    """取工具返回的第一段文本，用于错误信息与结果解析。"""
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if text:
            return str(text)
    return ""


def _parse_payload(name: str, result: Any) -> dict[str, Any]:
    """把工具返回内容解析成 dict。

    MCP 服务端对返回 dict 的工具会把 JSON 文本放进 `content[0].text`
    （`structured_content` 仅在工具声明 `structured_output=True` 时才填充，
    本项目不依赖它，避免额外的版本耦合）。
    """
    import json

    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict) and structured:
        return structured

    text = _first_text(result)
    if not text:
        raise MCPError(f"MCP 工具 {name} 返回了空内容")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MCPError(f"MCP 工具 {name} 返回的内容不是合法 JSON：{text[:200]}") from exc

    if not isinstance(payload, dict):
        raise MCPError(f"MCP 工具 {name} 返回的不是 JSON 对象")
    return payload


# ---------------------------------------------------------------------------
# 单例
# ---------------------------------------------------------------------------

_client: MCPClient | None = None


def get_mcp_client() -> MCPClient:
    """返回全局 MCP 客户端（进程内单例）。

    与其它模块的 `lru_cache` 单例不同，这里用模块级变量：
    客户端是有生命周期状态的（需要 await 建立与关闭），
    `lru_cache` 无法表达「构造后还要异步启动」这一步。
    """
    global _client
    if _client is None:
        from app.mcp.server import build_server

        _client = MCPClient(build_server())
    return _client


async def start_mcp_client() -> MCPClient:
    """建立全局 MCP 会话。供 FastAPI lifespan 启动时调用。"""
    client = get_mcp_client()
    await client.start()
    return client


async def stop_mcp_client() -> None:
    """关闭全局 MCP 会话。供 FastAPI lifespan 退出时调用。"""
    global _client
    if _client is not None:
        await _client.stop()
        _client = None


__all__ = [
    "MCPClient",
    "MCPError",
    "get_mcp_client",
    "start_mcp_client",
    "stop_mcp_client",
]
