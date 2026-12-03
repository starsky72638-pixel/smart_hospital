"""图片预处理（对应完善程序文档第 11、44 节）。

职责边界：把上传的原始字节规范化为模型可直接消费的 data URL。

为什么单独成模块
----------------
图片规范化是横切逻辑：API 层要用它做上传校验并给出友好报错，
Agent 层要消费它产出的 data URL。塞进任何一侧都会造成职责错位
（API 层不该懂图像编码，模型层不该管 HTTP 上传）。

第 44 节要求「Agent State 只保存文件引用和必要的解析信息」，
所以本模块**只在调用模型前的那一刻**把字节转成 data URL，
不做缓存、不写进 State——data URL 动辄几百 KB，进 State 会让
checkpointer 每步都存一次。

关键约束（来自阿里云百炼官方建议）
--------------------------------
- base64 载荷超过 20MB 会导致视觉请求**直接报错**，必须在客户端先行压缩。
- 推荐缩放到约 1344x1344、JPEG 质量 85 后再传输，兼顾清晰度与成本。
- 手机拍摄的照片普遍带 EXIF 旋转标记，不处理会导致模型看到横躺的图片。
"""

from __future__ import annotations

import base64
import io

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import settings

#: Pillow 可解码且模型侧接受的输入格式（统一转成 JPEG 后送出）。
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF", "MPO"}

#: PDF 魔数。报告类文件常常不带 .pdf 后缀（或名字被改过），
#: 所以按内容判断，而不是只看扩展名。
PDF_MAGIC = b"%PDF-"


class ImageValidationError(ValueError):
    """上传的图片不合法。API 层据此返回 400。"""


def looks_like_pdf(raw: bytes) -> bool:
    """按文件头判断是不是 PDF。"""
    return raw[: len(PDF_MAGIC)] == PDF_MAGIC


def probe_image(raw: bytes) -> tuple[int, int]:
    """只做校验与尺寸探测，**不做编码**，返回 `(宽, 高)`。

    上传时要的是「这是不是一张能解码的图片、多大」，不是一份 base64。
    `normalize_image()` 会把整张图编码成 data URL（几百 KB 的字符串），
    拿它来当上传校验等于为每个上传白白做一次 base64。

    尺寸取**原始**尺寸而不是缩放后的：上传记录要如实反映用户给的文件，
    缩放到 1344 是**为了送模型**才做的事，不是文件的属性。

    Raises:
        ImageValidationError: 文件为空、超限、非图片或格式不支持。
    """
    if not raw:
        raise ImageValidationError("上传的图片为空。")

    if len(raw) > settings.max_upload_bytes:
        raise ImageValidationError(
            f"图片过大（{len(raw) / 1024 / 1024:.1f}MB），"
            f"上限为 {settings.max_upload_bytes / 1024 / 1024:.0f}MB。"
        )

    try:
        with Image.open(io.BytesIO(raw)) as img:
            source_format = (img.format or "").upper()
            if source_format not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    f"不支持的图片格式：{source_format or '未知'}。"
                    f"支持：{', '.join(sorted(ALLOWED_FORMATS))}。"
                )
            # 只读文件头就够拿到尺寸；verify()/load() 会解码整张图，
            # 上传阶段不需要为一张 20MB 的照片付出这个代价。
            return int(img.width), int(img.height)
    except UnidentifiedImageError as exc:
        raise ImageValidationError(
            "无法识别该文件为图片，请确认上传的是有效的图片文件。"
        ) from exc
    except ImageValidationError:
        raise
    except OSError as exc:
        raise ImageValidationError(f"图片解码失败：{exc}") from exc


def normalize_image(raw: bytes) -> tuple[str, dict]:
    """校验并规范化图片，返回 data URL 与元信息。

    Args:
        raw: 上传文件的原始字节。

    Returns:
        (data_url, meta)。meta 用于日志，含原始/输出尺寸与字节数。

    Raises:
        ImageValidationError: 文件为空、超限、非图片或无法解码。
    """
    if not raw:
        raise ImageValidationError("上传的图片为空。")

    if len(raw) > settings.max_upload_bytes:
        raise ImageValidationError(
            f"图片过大（{len(raw) / 1024 / 1024:.1f}MB），"
            f"上限为 {settings.max_upload_bytes / 1024 / 1024:.0f}MB。"
        )

    try:
        with Image.open(io.BytesIO(raw)) as img:
            source_format = (img.format or "").upper()
            if source_format not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    f"不支持的图片格式：{source_format or '未知'}。"
                    f"支持：{', '.join(sorted(ALLOWED_FORMATS))}。"
                )

            original_size = img.size

            # 按 EXIF 方向标记摆正，否则手机竖拍的照片会横躺
            img = ImageOps.exif_transpose(img)

            # JPEG 不支持透明通道，先合成到白底
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGBA")
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[-1])
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")

            img = _downscale(img)
            output_size = img.size

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=settings.jpeg_quality, optimize=True)
    except UnidentifiedImageError as exc:
        raise ImageValidationError(
            "无法识别该文件为图片，请确认上传的是有效的图片文件。"
        ) from exc
    except ImageValidationError:
        raise
    except OSError as exc:
        raise ImageValidationError(f"图片解码失败：{exc}") from exc

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    data_url = f"data:image/jpeg;base64,{encoded}"

    meta = {
        "source_format": source_format,
        "original_size": f"{original_size[0]}x{original_size[1]}",
        "output_size": f"{output_size[0]}x{output_size[1]}",
        "upload_bytes": len(raw),
        "encoded_bytes": len(buffer.getvalue()),
        "payload_mb": len(data_url) / 1024 / 1024,
    }
    return data_url, meta


def _downscale(img: Image.Image) -> Image.Image:
    """按最长边等比缩放，不超过配置上限。"""
    longest = max(img.size)
    if longest <= settings.max_image_side:
        return img

    ratio = settings.max_image_side / longest
    target = (max(1, round(img.width * ratio)), max(1, round(img.height * ratio)))
    return img.resize(target, Image.LANCZOS)


__all__ = [
    "ALLOWED_FORMATS",
    "ImageValidationError",
    "looks_like_pdf",
    "normalize_image",
]
