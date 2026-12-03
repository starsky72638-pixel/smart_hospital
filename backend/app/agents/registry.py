"""Agent Registry（对应完善程序文档第 50 节）。

职责边界：**一处登记全部 Agent**，其他任何模块都不应该 import 具体的 Agent 实现。
第 50 节要求「Agent 注册表」让系统能列出可用能力；第 26 节说得更具体：
Main Agent 只需要知道「这里有一个皮肤科分析能力」，
不需要知道内部用什么模型、什么 Prompt、怎么处理图片。

因此本模块对外只提供两类东西：

    能力清单（给路由节点与 MCP 能力发现用）
    按 key 取 Agent（给调用方用）

新增科室时，只需在 `config/agent_config.py` 的 `SPECIALTIES` 里加一条；
本模块、MCP 工具、路由候选都会自动跟上。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.agents.specialist import SpecialistAgent, build_specialist_agents
from app.config.agent_config import SPECIALTIES, SpecialtySpec, get_specialty
from app.logging_config import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_agents() -> dict[str, SpecialistAgent]:
    """全部专科 Agent（进程内单例）。

    做成单例的理由：Agent 是无状态的，`ModelGateway` 与 `PromptManager`
    本身也是单例；每次调用重建一遍只会重复打日志、重复建连接。
    """
    agents = build_specialist_agents()
    logger.info(
        "Agent Registry 就绪 | 专科数=%d | %s",
        len(agents),
        "、".join(f"{a.spec.key}({a.name})" for a in agents.values()),
    )
    return agents


def get_agent(key: str) -> SpecialistAgent:
    """按专科 key 取 Agent。

    Raises:
        KeyError: 该 key 未注册。调用方应当先经 `routing` 节点筛选，
            出现未知 key 说明路由结果与注册表不同步。
    """
    agents = get_agents()
    try:
        return agents[key]
    except KeyError as exc:
        raise KeyError(
            f"未注册的专科 '{key}'。已注册：{', '.join(sorted(agents))}。"
            f"新增科室请在 config/agent_config.py 的 SPECIALTIES 中登记。"
        ) from exc


def list_agents() -> list[SpecialistAgent]:
    """全部 Agent，按注册顺序（即 `SPECIALTIES` 的声明顺序）。"""
    return list(get_agents().values())


def list_specialties() -> tuple[SpecialtySpec, ...]:
    """全部专科配置（路由节点的候选目录，第 16 节）。"""
    return SPECIALTIES


def agent_keys() -> list[str]:
    """全部已注册的专科 key。路由节点用它过滤模型给出的候选。"""
    return [spec.key for spec in SPECIALTIES]


def capabilities() -> list[dict[str, Any]]:
    """能力清单，供 MCP 的能力发现工具与 `/api/health` 展示（第 27、50 节）。"""
    return [agent.describe() for agent in list_agents()]


def reset_registry() -> None:
    """清空单例，供测试与配置热更新使用。"""
    get_agents.cache_clear()


__all__ = [
    "SpecialtySpec",
    "agent_keys",
    "capabilities",
    "get_agent",
    "get_agents",
    "get_specialty",
    "list_agents",
    "list_specialties",
    "reset_registry",
]
