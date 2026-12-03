"""文件契约（对应完善程序文档第 44 节文件与图片系统、第 48 节 File API）。

职责边界：定义上传与查询文件的请求/响应形状。

第 44 节要求的链路是：

    用户上传 → 文件服务 → 对象存储 → 生成文件引用 → Agent Context → 多模态模型

本模块的 `FileOut.file_id` 就是那个「文件引用」。Agent State 里只传它，
不传 base64（第 44 节明确要求 State 不保存大量二进制数据）。
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class FileOut(BaseModel):
    """文件元信息。"""

    id: str
    kind: str = Field(description="image 或 report")
    original_name: str
    mime: str
    size_bytes: int
    width: int | None = None
    height: int | None = None
    created_at: datetime
    #: 报告类文件抽取出的文本长度，图片类为 0
    parsed_text_length: int = 0


class FileUploadResponse(BaseModel):
    """上传成功响应。"""

    file: FileOut
    status: str = "success"


class FileUploadMeta(BaseModel):
    """上传时附带的说明，帮助多模态节点正确理解这张图。"""

    session_id: str = Field(default="", description="关联会话 id，可为空（先传后建会话）")
    note: str = Field(default="", description="用户对这张图的补充说明")


__all__ = ["FileOut", "FileUploadMeta", "FileUploadResponse"]
