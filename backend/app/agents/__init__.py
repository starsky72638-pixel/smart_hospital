"""Agent 层入口（对应完善程序文档第 18、50 节）。

对外只暴露两样：**注册表**与 **Agent 基类**。

调用方（`graph/`、`mcp/`、`services/`）应当通过 `registry` 取 Agent，
而不是直接 `from app.agents.specialist import SpecialistAgent` 再自己 new——
那样就绕过了注册表，新增科室时会漏改。
"""

from __future__ import annotations

from app.agents.base_agent import AgentTimer, AgentUsage, BaseAgent
from app.agents.registry import (
    agent_keys,
    capabilities,
    get_agent,
    get_agents,
    list_agents,
    list_specialties,
    reset_registry,
)
from app.agents.specialist import SpecialistAgent

__all__ = [
    "AgentTimer",
    "AgentUsage",
    "BaseAgent",
    "SpecialistAgent",
    "agent_keys",
    "capabilities",
    "get_agent",
    "get_agents",
    "list_agents",
    "list_specialties",
    "reset_registry",
]
