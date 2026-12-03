"""文档抽取（对应完善程序文档第 11、44 节）。

职责边界：把 PDF 报告里的文字抽出来，变成一段可以喂给模型的文本。

为什么 PDF 走文本抽取而不是当图片读
----------------------------------
用户已确认的原则是「报告当图片读」——但那条原则针对的是**照片形式的报告**
（手机拍化验单）。真正的 PDF 不同：

- PDF 里本来就有文字层，抽出来是**逐字准确**的，而让视觉模型去认 PDF
  渲染出的字，是在把一个确定性问题变成一个概率性问题。
- 一份 5 页的 PDF 渲染成图后 base64 轻松超过 20MB 的上限，直接报错。
- 文本进 Prompt 的 token 成本远低于图片。

所以分工是：**照片 → 视觉模型；PDF → 文本抽取**。判断依据是文件内容
（`looks_like_pdf`），不是扩展名——用户把 PDF 改名成 .jpg 上传是常见操作。

扫描件怎么办
------------
纯扫描的 PDF 没有文字层，`pypdf` 抽出来是空的。这种情况本模块如实返回
「未抽取到文字」，由调用方决定是否降级成图片路径。**不假装抽到了内容**，
也不让模型去猜一份它没看到的报告。
"""

from __future__ import annotations

import io
from dataclasses import dataclass

from app.logging_config import get_logger

logger = get_logger(__name__)

#: 单个 PDF 最多抽多少页。报告通常几页，几十页的要么是误传，
#: 要么是整本手册——两种都不该拖进 Prompt 里。
MAX_PAGES = 20

#: 抽取文本的总长度上限。超出部分截断并标注，
#: 避免一份超长文档把一次问诊的 token 预算吃光。
MAX_CHARS = 8000


@dataclass(frozen=True)
class ExtractedDocument:
    """PDF 抽取结果。"""

    text: str
    pages: int
    truncated: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        """是否抽到了可用的文字。"""
        return bool(self.text.strip()) and not self.error

    def describe(self) -> str:
        """给模型看的观察描述，直接填进 `MediaAsset.observation`。"""
        if self.error:
            return f"这份报告未能解析：{self.error}"
        if not self.text.strip():
            return (
                "这份报告里没有可提取的文字（可能是扫描件或纯图片 PDF），"
                "内容尚未被读取。"
            )
        suffix = "（内容较长，已截取前面部分）" if self.truncated else ""
        return f"报告共 {self.pages} 页，提取到的文字如下{suffix}：\n{self.text}"


def extract_pdf(raw: bytes) -> ExtractedDocument:
    """从 PDF 字节抽取文字。

    任何解析异常都被转成 `ExtractedDocument.error`，**不向上抛**：
    一份读不出来的报告不应该让整轮问诊失败，用户还能继续描述症状。
    调用方拿到 error 后如实告知即可（第 64 节：不编造）。
    """
    if not raw:
        return ExtractedDocument(text="", pages=0, error="文件为空")

    try:
        from pypdf import PdfReader  # 惰性 import：只有真的要读 PDF 时才加载
    except ImportError:  # pragma: no cover - 依赖缺失时的兜底
        logger.error("未安装 pypdf，无法解析 PDF 报告")
        return ExtractedDocument(text="", pages=0, error="服务端缺少 PDF 解析组件")

    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            # 空密码能解开就用空密码试一次：很多报告 PDF 只设了权限密码
            try:
                reader.decrypt("")
            except Exception:  # noqa: BLE001 - 解不开就如实放弃
                return ExtractedDocument(text="", pages=0, error="报告已加密，无法读取")

        total = len(reader.pages)
        pages = min(total, MAX_PAGES)
        chunks: list[str] = []
        length = 0
        truncated = False

        for index in range(pages):
            try:
                page_text = reader.pages[index].extract_text() or ""
            except Exception as exc:  # noqa: BLE001 - 单页坏了不影响其他页
                logger.warning("PDF 第 %d 页解析失败：%s", index + 1, exc)
                continue

            page_text = page_text.strip()
            if not page_text:
                continue
            if length + len(page_text) > MAX_CHARS:
                chunks.append(page_text[: max(0, MAX_CHARS - length)])
                truncated = True
                break
            chunks.append(page_text)
            length += len(page_text)

        if total > MAX_PAGES:
            truncated = True

        return ExtractedDocument(
            text="\n\n".join(chunks), pages=total, truncated=truncated
        )
    except Exception as exc:  # noqa: BLE001 - 损坏文件、非法结构等
        logger.warning("PDF 解析失败：%s: %s", type(exc).__name__, exc)
        return ExtractedDocument(
            text="", pages=0, error=f"报告文件无法解析（{type(exc).__name__}）"
        )


__all__ = [
    "MAX_CHARS",
    "MAX_PAGES",
    "ExtractedDocument",
    "extract_pdf",
]
