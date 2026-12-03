"""多模态能力层（对应完善程序文档第 11、44 节）。

第 11 节把多模态定为**系统能力**而不是某个 Agent 的临时能力：
「文本、图片、报告最终统一进入 Multimodal Medical Context」。
本包负责的正是进入 Context 之前的那一段——把字节变成可消费的形式。

分工：

    image.py     图片 → data URL（校验、摆正、缩放、编码）
    document.py  PDF → 文本（pypdf 抽取）
    context.py   决定每个文件走哪条路，产出 MediaAsset 与待分析清单

业务层（`graph/` 节点、`services/`）只应该 import 本包，
不要直接 import PIL 或 pypdf——换解析方式时它们不该受影响。
"""

from __future__ import annotations

from app.multimodal.context import (
    MAX_VISION_IMAGES,
    PreparedMedia,
    apply_observations,
    prepare_media,
    to_media_assets,
)
from app.multimodal.document import ExtractedDocument, extract_pdf
from app.multimodal.image import (
    ALLOWED_FORMATS,
    ImageValidationError,
    looks_like_pdf,
    normalize_image,
    probe_image,
)

__all__ = [
    "ALLOWED_FORMATS",
    "MAX_VISION_IMAGES",
    "ExtractedDocument",
    "ImageValidationError",
    "PreparedMedia",
    "apply_observations",
    "extract_pdf",
    "looks_like_pdf",
    "normalize_image",
    "prepare_media",
    "probe_image",
    "to_media_assets",
]
