"""主 Agent 包（对应完善程序文档第 8、14 节）。

对外只暴露 `MainAgent` 与其构造函数。节点怎么拼进图由 `graph/` 决定，
本包不 import `graph`——保持「Agent 层不认识编排框架」这条边界，
将来换掉 LangGraph 时只需要重写 `graph/`。
"""

from __future__ import annotations

from app.agents.main_agent.agent import MainAgent, build_main_agent

__all__ = [
    "MainAgent",
    "build_main_agent",
]
