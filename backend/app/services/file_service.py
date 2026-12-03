"""图片与报告的上传（对应完善程序文档第 44 节）。

职责边界：**校验 → 落盘 → 登记**。不解析内容——解析发生在
`multimodal/`（PDF 抽文本、图片编码成 data URL），由图里的
`multimodal_analysis` 节点在需要时调用。

第 44 节的三条要求，逐条落在这里：

1. **只传引用，不传二进制。** 落盘后返回 `file_id`，消息里只带 id 列表；
   State 里也只放路径（`graph/state.py` 的 `media_files`）。
2. **保留原始文件。** 原图原样存下来，不因为「模型只看得下 2MB」就把
   用户的原始资料裁掉——将来换更强的模型、或医生要复核时，原图还在。
3. **可追溯。** 记 sha256：同一张图重复上传时能看出来，
   排查「这份报告到底是不是这一轮的」时也是唯一的依据。

文件名的处理
------------
落盘用 `{file_id}{ext}`，**不用用户的原始文件名**。原始文件名可能是
`../../../etc/passwd`、可能含中文与 emoji、可能两个用户重名。
原始名照原样存进数据库供展示，磁盘上一律用我们生成的 id。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.config import settings
from app.db import repository as repo
from app.db.engine import session_scope
from app.logging_config import get_logger
from app.multimodal import ImageValidationError, looks_like_pdf, probe_image
from app.schemas.common import FileKind
from app.services.errors import NotFoundError, ValidationError

logger = get_logger(__name__)

#: 允许上传的扩展名 → MIME。**按内容判断种类**（见 `detect_kind`），
#: 这张表只用来决定落盘扩展名与响应里的 MIME，不用于放行判断。
_EXT_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".pdf": "application/pdf",
}

#: 报告类文件（走 PDF 文本抽取，而不是视觉模型）。
_DOCUMENT_EXTS = {".pdf"}


def detect_kind(filename: str, data: bytes) -> str:
    """判断上传的是「症状图片」还是「检查报告」（第 44 节）。

    优先看**内容**而不是扩展名：微信导出的报告经常叫 `微信图片_2024.jpg`，
    而有些医院的报告导出文件名根本没有扩展名。只看扩展名的话，
    一份 PDF 报告会被当成图片丢给视觉模型，模型对着一堆二进制字符
    只能编出一段看起来很像诊断的描述——这是本项目最不能接受的一类错误。

    用户显式给出 `report` 时以用户为准（前端上传框会标「报告」），
    这里只负责在**看不出来**时给出一个可靠的默认。
    """
    if looks_like_pdf(data):
        return FileKind.REPORT.value
    ext = Path(filename or "").suffix.lower()
    if ext in _DOCUMENT_EXTS:
        return FileKind.REPORT.value
    return FileKind.IMAGE.value


class FileService:
    """上传文件的落盘与登记。"""

    async def save_upload(
        self,
        *,
        user_id: str,
        session_id: str | None,
        filename: str,
        data: bytes,
        declared_kind: str = "",
    ) -> dict[str, Any]:
        """保存一个上传文件并登记（第 48 节 `POST /api/files`）。

        Args:
            declared_kind: 前端声明的种类（`image` / `report`），空则自动判断。

        Returns:
            `{"file_id", "kind", "name", "mime", "size", "width", "height"}`。

        Raises:
            ValidationError: 空文件、超出大小上限、或图片格式不支持。
        """
        if not data:
            raise ValidationError("上传的文件是空的。")

        limit = settings.max_upload_bytes
        if len(data) > limit:
            raise ValidationError(
                f"文件过大（{len(data) / 1024 / 1024:.1f}MB），"
                f"上限为 {limit / 1024 / 1024:.0f}MB。"
            )

        kind = declared_kind if declared_kind in {k.value for k in FileKind} else ""
        if not kind:
            kind = detect_kind(filename, data)

        width: int | None = None
        height: int | None = None
        if kind == FileKind.IMAGE.value:
            # 把「不是图片的文件」挡在落盘之前。只探测尺寸、不做 base64 编码
            # （`probe_image` 的 docstring 说明了为什么不用 `normalize_image`）。
            # PDF 报告跳过这一步——对一份 PDF 调图像校验只会得到一句误报。
            try:
                width, height = probe_image(data)
            except ImageValidationError as exc:
                raise ValidationError(str(exc)) from exc

        ext = Path(filename or "").suffix.lower()
        if ext not in _EXT_MIME:
            ext = ".pdf" if kind == FileKind.REPORT.value else ".jpg"
        mime = _EXT_MIME.get(ext, "application/octet-stream")

        file_id = repo.new_id()
        sha256 = hashlib.sha256(data).hexdigest()
        stored_path = self._write_bytes(file_id, ext, data)

        async with session_scope() as session:
            row = await repo.create_file(
                session,
                user_id=user_id,
                session_id=session_id,
                kind=kind,
                original_name=filename or "未命名",
                stored_path=str(stored_path),
                mime=mime,
                size_bytes=len(data),
                sha256=sha256,
                width=width,
                height=height,
            )
            logger.info(
                "文件已保存 | id=%s | 种类=%s | %s | %.1fKB | %dx%d",
                row.id,
                kind,
                row.original_name,
                len(data) / 1024,
                width or 0,
                height or 0,
            )
            return {
                "file_id": row.id,
                "kind": row.kind,
                "name": row.original_name,
                "mime": row.mime,
                "size": row.size_bytes,
                "width": row.width,
                "height": row.height,
            }

    async def get_record(self, file_id: str, *, user_id: str) -> Any:
        """取文件元信息，并校验归属。"""
        async with session_scope() as session:
            row = await repo.get_file(session, file_id)
            if row is None or row.user_id != user_id:
                # 同样不区分「不存在」与「不是你的」：区分了就等于承认
                # 这个 id 存在，可以拿来枚举。
                raise NotFoundError(f"文件不存在：{file_id}")
            return {
                "file_id": row.id,
                "kind": row.kind,
                "name": row.original_name,
                "mime": row.mime,
                "size": row.size_bytes,
                "path": row.stored_path,
            }

    async def describe_for_graph(
        self, file_ids: list[str], *, user_id: str
    ) -> list[dict[str, Any]]:
        """把一组 file_id 转成本轮待解析清单，喂给图（第 44 节）。

        产出 `{file_id, kind, name, path}` —— **只有路径，没有字节**。
        理由见 `graph/state.py` 的 `media_files`：data URL 有几百 KB，
        进了 State 就会被每个超步序列化一遍（一轮问诊十几个超步）。

        找不到的文件**跳过而不是报错**：用户删掉了本地文件、或上传失败，
        都不该让整轮问诊变成 500。少一张图的分析结果是可用的，
        报错则连文本分析都拿不到。

        不属于本用户的文件同样跳过，但记 `warning`——那不是「文件没了」，
        是有人在构造别人的 file_id。让它静默通过等于把别人的检查报告
        读进自己的分析结果里。
        """
        if not file_ids:
            return []

        async with session_scope() as session:
            rows = await repo.list_files(session, file_ids)

        usable: list[dict[str, Any]] = []
        for row in rows:
            if row.user_id != user_id:
                logger.warning(
                    "本轮引用了不属于当前用户的文件，已跳过 | 文件=%s | 归属=%s | 请求者=%s",
                    row.id,
                    row.user_id,
                    user_id,
                )
                continue
            usable.append(
                {
                    "file_id": row.id,
                    "kind": row.kind,
                    "name": row.original_name,
                    "path": row.stored_path,
                }
            )

        found = {row.id for row in rows}
        missing = [fid for fid in file_ids if fid not in found]
        if missing:
            logger.warning("本轮引用了不存在的文件，已跳过 | %s", missing)

        return usable

    # ------------------------------------------------------------------

    def _write_bytes(self, file_id: str, ext: str, data: bytes) -> Path:
        """把字节写到 `data/uploads/` 下。

        两级目录（`uploads/ab/abcdef…jpg`）是为了避免单目录堆几万个文件——
        很多文件系统在单目录条目过多时目录操作会明显变慢。
        """
        root = settings.upload_dir
        shard = root / file_id[:2]
        shard.mkdir(parents=True, exist_ok=True)
        path = shard / f"{file_id}{ext}"
        path.write_bytes(data)
        return path


#: 无状态，共用一个实例即可。
file_service = FileService()

__all__ = ["FileService", "detect_kind", "file_service"]
