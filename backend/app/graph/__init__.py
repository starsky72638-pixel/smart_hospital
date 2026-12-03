"""LangGraph 主图（对应完善程序文档第 12、13、15、62 节）。

第 73 节原则一把「LangGraph 作为多 Agent 编排层」定为总体框架。
本包就是那个编排层的全部实现，分成四块：

    state.py     State 形状与「形状 ↔ 模型」的转换（第 13 节）
    nodes.py     各节点做什么（第 14 节）
    routing.py   下一步去哪，含高风险短路与并行分派（第 12、15、16 节）
    workflow.py  把节点和边装配成图（第 12 节）

依赖方向是**单向**的，不允许出现回路：

    workflow  →  nodes  →  routing  →  state

`state.py` 不认识任何节点，`routing.py` 不认识任何节点函数（它只输出
节点**名字**）。这条约束让每条条件边都能脱离图直接单测——
第 58 节「Graph 层测试」要测的正是那些分叉。

本包不含模型调用（在 `agents/`）、不含持久化（在 `db/`）、
不含提示词（在 `prompts/`）。
"""

from __future__ import annotations

from app.graph.state import MedicalState, initial_state
from app.graph.workflow import (
    GRAPH_NAME,
    build_graph,
    describe_graph,
    get_graph,
    reset_graph,
)

__all__ = [
    "GRAPH_NAME",
    "MedicalState",
    "build_graph",
    "describe_graph",
    "get_graph",
    "initial_state",
    "reset_graph",
]
