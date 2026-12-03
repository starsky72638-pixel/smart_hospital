"""模型层入口（对应完善程序文档第 34-36 节）。

对外只暴露 `ModelGateway` 与它的单例访问函数。
Agent 代码**不应该**直接 import `providers`——那是换厂商时才需要碰的文件。

原先的 `app/model/` 单数包已并入本包：
`model/base.py` → `models/base.py`，`model/multimodal.py` 的职责被拆到
`models/base.py`（接口）与 `models/providers.py`（实现）。
"""

from __future__ import annotations

from app.models.base import (
    ChatModel,
    ModelError,
    ModelReply,
    ModelRequest,
    ModelRole,
)
from app.models.gateway import (
    ModelGateway,
    close_gateway,
    get_gateway,
    reset_gateway,
)
from app.models.json_utils import JsonParseError, extract_json

__all__ = [
    "ChatModel",
    "JsonParseError",
    "ModelError",
    "ModelGateway",
    "ModelReply",
    "ModelRequest",
    "ModelRole",
    "close_gateway",
    "extract_json",
    "get_gateway",
    "reset_gateway",
]
