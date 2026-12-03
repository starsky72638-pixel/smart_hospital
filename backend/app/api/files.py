"""文件上传与读取（对应完善程序文档第 44、48 节）。

    POST /api/files          上传图片 / 检查报告
    GET  /api/files/{id}     取回原始文件

第 44 节要求「Agent State 只保存文件引用」，所以上传返回的是 `file_id`，
后续发消息时只带这个 id（`ChatRequest.attachment_ids`），不重复传字节。

为什么 `GET /api/files/{id}` 是必要的
------------------------------------
前端要把用户上传的图片显示在对话流里。可选方案有两个：
把 data URL 塞进消息记录（数据库里存几百 KB 的 base64），
或者按 id 现取。后者让数据库保持「只存事实」，代价是一次额外的 HTTP 请求。

本模块**不做任何内容解析**：PDF 抽文本、图片编码都发生在图里的
`multimodal_analysis` 节点（按需解析，第 44 节）。上传阶段只校验、
落盘、登记——用户上传了一张暂时不用的图，不该产生一次解析开销。
"""

from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile, status
from fastapi.responses import FileResponse

from app.api.deps import CurrentUserDep
from app.logging_config import get_logger
from app.services.errors import ValidationError
from app.services.file_service import file_service

logger = get_logger(__name__)

router = APIRouter(tags=["files"])

#: 一次请求最多上传几个文件。前端一次最多让选 4 张，
#: 留出余量但拦住「几百个文件」这种明显异常的请求。
MAX_FILES_PER_REQUEST = 8


@router.post(
    "/api/files",
    status_code=status.HTTP_201_CREATED,
    summary="上传图片或检查报告",
)
async def upload_files(
    user: CurrentUserDep,
    files: list[UploadFile] = File(description="图片或 PDF 报告，可多选"),
    session_id: str = Form(default="", description="所属会话，可留空"),
    kind: str = Form(default="", description="可选：image / report，留空则按内容判断"),
) -> dict:
    """上传一个或多个文件，返回各自的 `file_id`。

    多文件用一次请求而不是逐个上传：用户选了三张患处照片，
    三次往返意味着三次失败重试的可能，而其中一张失败时前端的
    状态管理会立刻变得复杂（哪几张传成功了？）。一次请求要么全成，
    要么明确告诉他是哪一个文件的问题。

    `kind` 留空时由 `file_service.detect_kind()` 按**内容**判断
    （PDF 魔数 → 报告，其余 → 图片）。用户经常把报告选进图片框里，
    按内容判断才靠得住；显式传了 kind 就以用户为准。
    """
    if not files:
        return {"items": []}

    if len(files) > MAX_FILES_PER_REQUEST:
        raise ValidationError(
            f"一次最多上传 {MAX_FILES_PER_REQUEST} 个文件，收到 {len(files)} 个。"
        )

    items = []
    for upload in files:
        data = await upload.read()
        items.append(
            await file_service.save_upload(
                user_id=user.id,
                session_id=session_id or None,
                filename=upload.filename or "",
                data=data,
                declared_kind=kind,
            )
        )

    logger.info("上传完成 | 用户=%s | 文件数=%d", user.id, len(items))
    return {"items": items}


@router.get("/api/files/{file_id}", summary="取回原始文件")
async def download_file(file_id: str, user: CurrentUserDep) -> FileResponse:
    """按 id 取回原图/原报告，供前端在对话流里展示。"""
    record = await file_service.get_record(file_id, user_id=user.id)
    return FileResponse(
        path=record["path"],
        media_type=record["mime"],
        filename=record["name"],
        # 内容带 token 保护，但**不加** Cache-Control: public——
        # 中间代理缓存了别人的检查报告是灾难性的。
        headers={"Cache-Control": "private, max-age=300"},
    )


__all__ = ["MAX_FILES_PER_REQUEST", "router"]
