"""MCP 工具契约（对应完善程序文档第 27 节「MCP Tool 设计」）。

职责边界：定义 MCP 工具**线上格式**的输入输出形状。

第 27 节规定每个 Tool 都要定义输入与输出：

    输入：标准化症状 / 多模态上下文 / 用户相关信息 / Main Agent 提出的重点问题
    输出：专科分析结果 / 风险等级 / 推荐进一步信息 / 建议检查 / 建议就医方向

第 19、20 节定义的 `SpecialistRequest` / `SpecialistResult` 恰好就是这两组内容，
所以本模块**复用**它们而不是另起一套 DTO——两套结构体必然会在某次改动后漂移，
而 MCP 工具与专科 Agent 之间本来就不该有信息损耗。

本模块存在的意义是给这个「复用」一个明确的落点：将来若 MCP 线上格式
必须与内部契约分离（例如暴露给外部 Agent 调用、需要版本化 wire format），
改动集中在这里即可，`agents/` 与 `graph/` 不受影响。
"""

from __future__ import annotations

from typing import Any

from app.schemas.agent_io import SpecialistRequest, SpecialistResult

#: 工具输入。字段与第 27 节的四组输入一一对应。
SpecialtyToolInput = SpecialistRequest

#: 工具输出。
SpecialtyToolOutput = SpecialistResult


def to_tool_result(result: SpecialistResult) -> dict[str, Any]:
    """把专科结果转成 MCP 工具返回值。

    `model_dump()` 而不是 `model_dump_json()`：MCP 服务端会自己做序列化，
    这里返回 dict 能让工具函数保持厂商无关。
    """
    return result.model_dump(mode="json")


def describe_tool_schema() -> dict[str, Any]:
    """工具输入输出的 JSON Schema，供能力发现与文档生成使用。"""
    return {
        "input": SpecialtyToolInput.model_json_schema(),
        "output": SpecialtyToolOutput.model_json_schema(),
    }


__all__ = [
    "SpecialtyToolInput",
    "SpecialtyToolOutput",
    "describe_tool_schema",
    "to_tool_result",
]
