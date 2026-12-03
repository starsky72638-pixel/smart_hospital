"""结构化输出的 JSON 解析（对应完善程序文档第 73 节原则九「结构化输出」）。

职责边界：把**模型返回的文本**变成 Python 对象，仅此而已。

为什么需要一个专门的模块
------------------------
第 73 节原则九要求 Agent 之间传递结构化结果，但真实模型很少只吐一个裸 JSON：

    ```json
    {"level": 3}
    ```
    好的，以下是分析结果：
    {"level": 3, "signals": ["..."]}
    希望这些信息对您有帮助！

上面三种（带代码围栏、带前后说明、两者都有）在真实调用里都会出现。
直接用 `json.loads` 会失败，而失败重试一次的成本远高于本地解析。

本模块的 `extract_json` 用**括号配平扫描**取第一个完整的 JSON 值，
并且正确处理字符串内的括号与转义——这正是正则做不到的部分
（例如 `{"note": "他说：{你好}"}`）。
"""

from __future__ import annotations

import json
from typing import Any


class JsonParseError(ValueError):
    """模型返回的内容里找不到合法 JSON。"""


#: 模型常用来包裹 JSON 的围栏
_FENCE_MARKERS = ("```json", "```JSON", "```")


def _strip_code_fence(text: str) -> str:
    """去掉最外层的 ```json ... ``` 围栏（如果有）。"""
    stripped = text.strip()
    for marker in _FENCE_MARKERS:
        if stripped.startswith(marker):
            body = stripped[len(marker) :]
            end = body.find("```")
            if end != -1:
                body = body[:end]
            return body.strip()
    return stripped


def _scan_balanced(text: str, start: int) -> str | None:
    """从 `text[start]`（必须是 `{` 或 `[`）开始做括号配平扫描。

    正确处理字符串字面量与转义，避免 `{"a": "}"}` 这类内容把扫描带偏。

    Returns:
        完整的 JSON 子串；扫描到结尾仍未配平则返回 None。
    """
    opening = text[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        char = text[index]

        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]

    return None


def extract_json(text: str) -> Any:
    """从模型返回文本中提取第一个完整的 JSON 值。

    依次尝试：
      1. 去掉代码围栏后整体解析（最常见的正常情况，零开销）
      2. 括号配平扫描找到第一个完整 JSON 值再解析

    Args:
        text: 模型返回的原始文本。

    Returns:
        解析出的 Python 对象（通常是 dict）。

    Raises:
        JsonParseError: 文本中不存在可解析的 JSON。
    """
    if not text or not text.strip():
        raise JsonParseError("模型返回为空，无法解析 JSON")

    candidate = _strip_code_fence(text)

    # 快路径：整体就是一个 JSON
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    # 慢路径：扫描出第一个完整 JSON 值
    for index, char in enumerate(candidate):
        if char not in "{[":
            continue
        snippet = _scan_balanced(candidate, index)
        if snippet is None:
            # 这个 { 或 [ 到文本末尾都没闭合，说明顶层 JSON 被截断了
            # （典型是打满 max_tokens）。此时必须直接报「不完整」让上层重试，
            # 而不是继续往后扫描抓它内部的某个完整子数组——否则会把半截对象里
            # 的一个完整 [ ... ] 误当成结果返回（曾致 risk 节点报「得到 list」）。
            raise JsonParseError(
                f"JSON 输出不完整（顶层 '{char}' 未闭合，可能被长度上限截断）"
            )
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            # 这段括号配平但内容非法，继续找下一处
            continue

    preview = text.strip()[:200]
    raise JsonParseError(f"模型返回中没有可解析的 JSON 对象。返回内容开头：{preview}")


def dumps_compact(payload: Any) -> str:
    """把对象序列化成紧凑 JSON（不含 ASCII 转义，便于中文日志排查）。"""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


__all__ = [
    "JsonParseError",
    "dumps_compact",
    "extract_json",
]
