"""Medical MCP Server（对应完善程序文档第 25 节）。

职责边界：把专科能力**注册成 MCP 工具**，并提供一个能力发现工具。

第 25 节的结构：

```text
Main Agent
    │ MCP
    ▼
Medical MCP Server
    ├── Dermatology Tool
    ├── Orthopedics Tool
    ├── ENT Tool
    └── Ophthalmology Tool
```

工具是从 `agents/registry.py` **生成**的，不是手写的——
新增科室在 `config/agent_config.py` 登记后，这里会自动多出一个工具。
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from app.agents import list_agents, list_specialties
from app.config import APP_VERSION, settings
from app.logging_config import get_logger
from app.mcp.schemas import SpecialtyToolInput, to_tool_result
from app.prompts import specialty_catalog_block

logger = get_logger(__name__)

SERVER_INSTRUCTIONS = """\
本服务器提供「智慧医院」系统的专科医疗分析能力。

每个工具代表一个专科方向的分析能力，接收标准化症状与多模态上下文，
返回结构化的专科意见——**不是诊断**。

调用方（Main Agent）不需要了解各专科使用什么模型、如何组织提示词、
内部有哪些节点；只需要按能力描述选择合适的工具并传入标准上下文。

所有返回结果都只是参考信息，不能替代医生面诊。
"""


class CapabilityQuery(BaseModel):
    """能力发现工具的输入（第 27 节「清晰的能力描述」）。"""

    detail: bool = Field(
        default=False,
        description="是否返回完整细节（含输入输出 JSON Schema 与 Prompt 版本）",
    )


def build_server() -> MCPServer:
    """构造并返回装好全部工具的 MCP Server。"""
    server = MCPServer(
        name=settings.mcp_server_name,
        version=APP_VERSION,
        instructions=SERVER_INSTRUCTIONS,
    )

    for spec in list_specialties():
        _register_specialty_tool(server, spec)

    _register_capability_tool(server)

    logger.info(
        "Medical MCP Server 就绪 | 名称=%s | 工具数=%d | %s",
        settings.mcp_server_name,
        len(list_specialties()) + 1,
        "、".join(spec.mcp_tool for spec in list_specialties()),
    )
    return server


def _register_specialty_tool(server: MCPServer, spec) -> None:
    """注册一个专科分析工具。

    工具名与描述都来自 Agent Registry，这里不重复任何专科知识（第 30 节）。
    """

    async def handler(payload: SpecialtyToolInput) -> dict[str, Any]:
        """工具实现：转交 Agent Registry 中对应的专科 Agent。

        刻意保持极薄——所有业务逻辑在 Agent 里，这里只做「协议 → 领域」的转换。
        这也让工具函数可以独立测试（喂一个 payload，断言一个 dict）。
        """
        from app.agents import get_agent

        agent = get_agent(spec.key)
        result = await agent.analyze(payload)
        return to_tool_result(result)

    handler.__name__ = f"{spec.key}_analysis"

    server.add_tool(
        handler,
        name=spec.mcp_tool,
        title=f"{spec.name}症状分析能力",
        description=_tool_description(spec),
    )


def _tool_description(spec) -> str:
    """生成工具描述（第 27 节）。

    描述里写清「能分析什么」与「返回什么」，不写「内部怎么实现」——
    后者是第 26 节明确要求 Main Agent 不需要知道的部分。
    """
    capabilities = "、".join(spec.capabilities) or spec.domain
    return (
        f"分析{spec.name}方向的症状并给出结构化参考意见。\n"
        f"覆盖范围：{capabilities}。\n"
        f"适用场景：{spec.domain}。\n"
        f"返回：相关症状总结、可能方向、支持症状、不确定因素、"
        f"建议补充信息、建议检查方向、就医紧急程度（0-4 级）。\n"
        f"注意：结果是参考信息而非诊断，不能替代医生面诊。"
    )


def _register_capability_tool(server: MCPServer) -> None:
    """注册能力发现工具。

    第 27 节要求每个能力有清晰描述；有了这个工具，调用方可以在运行时
    询问「现在有哪些能力」，而不是把专科清单硬编码在调用方。
    """

    async def handler(payload: CapabilityQuery) -> dict[str, Any]:
        specialties = list_specialties()
        catalog = [
            {
                "key": spec.key,
                "name": spec.name,
                "tool": spec.mcp_tool,
                "domain": spec.domain,
                "capabilities": list(spec.capabilities),
                "supports_image": spec.supports_image,
            }
            for spec in specialties
        ]
        result: dict[str, Any] = {
            "server": settings.mcp_server_name,
            "count": len(catalog),
            "specialties": catalog,
            # 给模型看的紧凑目录，与路由节点用的是同一个渲染函数
            "catalog_text": specialty_catalog_block(specialties),
        }
        if payload.detail:
            from app.mcp.schemas import describe_tool_schema

            result["schema"] = describe_tool_schema()
            result["agents"] = [agent.describe() for agent in list_agents()]
        return result

    handler.__name__ = "list_specialties"

    server.add_tool(
        handler,
        name="list_specialties",
        title="列出可用的专科分析能力",
        description=(
            "列出当前系统全部可用的专科分析能力，返回专科 key、中文名、"
            "对应的工具名与覆盖范围。"
            "detail=true 时额外返回输入输出 JSON Schema 与各能力的 Prompt 版本。"
        ),
    )


__all__ = ["CapabilityQuery", "build_server"]
