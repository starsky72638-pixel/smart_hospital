"""MCP 能力层入口（对应完善程序文档第 25-29 节）。

对外暴露的调用顺序应当是：

    adapter → client → server → tools/agents

业务层（`graph/` 节点）**只 import `adapter`**，这样第 29 节要求的
「MCP 变化不影响业务层」才真的成立。
"""

from __future__ import annotations

from app.mcp.adapter import SpecialistAgentAdapter, get_adapter
from app.mcp.client import (
    MCPClient,
    MCPError,
    get_mcp_client,
    start_mcp_client,
    stop_mcp_client,
)
from app.mcp.schemas import SpecialtyToolInput, SpecialtyToolOutput
from app.mcp.server import build_server

__all__ = [
    "MCPClient",
    "MCPError",
    "SpecialistAgentAdapter",
    "SpecialtyToolInput",
    "SpecialtyToolOutput",
    "build_server",
    "get_adapter",
    "get_mcp_client",
    "start_mcp_client",
    "stop_mcp_client",
]
