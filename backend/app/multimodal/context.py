"""多模态上下文准备（对应完善程序文档第 11、14.2、44 节）。

职责边界：把**一批上传文件**变成两样东西——

1. `MediaAsset` 列表（第 44 节的 State 形状，只有引用与解析结果）
2. 需要视觉模型的图片清单 + 对应的 data URL

决策逻辑集中在这里，不散落到 Service 或图节点里。原因是「哪个文件该怎么处理」
是第 11 节多模态能力的核心判断，散开写必然在两条路径上给出不同答案。

## 分流规则

| 文件内容 | 处理方式 |
|---|---|
| PDF（按内容判断，不看扩展名） | `document.extract_pdf` 抽文字 |
| 图片 | `image.normalize_image` → data URL → 视觉模型 |
| 认不出来的 | 记一条「未能识别」，**不静默丢弃** |

用户确认的原则是「报告当图片读」，那说的是**照片形式的报告**（手机拍化验单）。
真 PDF 里本来就有文字层，抽文本比让视觉模型认字更准也更省 token。
所以这里按**内容**分流，而不是按用户勾选的 `kind`——
用户把 PDF 传成 image 类型、或把照片传成 report 类型，都不影响结果。

## 为什么不读数据库

入参里的 `raw` 由 Service 层从 files 表读出后填进来。本模块因此不认识
SQLAlchemy，可以用纯字节做单元测试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from app.logging_config import get_logger
from app.multimodal.document import extract_pdf
from app.multimodal.image import ImageValidationError, looks_like_pdf, normalize_image
from app.schemas.symptom import MediaAsset

logger = get_logger(__name__)

#: 一轮最多送几张图给视觉模型。
#: 上限来自成本与延迟：每张图都要 base64 编码并参与注意力计算，
#: 十几张图会让一次问诊明显变慢，而用户真正想看的通常只有患处那几张。
MAX_VISION_IMAGES = 6


@dataclass
class PreparedMedia:
    """一次问诊的多模态准备结果。"""

    assets: list[MediaAsset] = field(default_factory=list)
    """全部附件，按上传顺序。已解析的填好了 `observation`。"""

    pending: list[dict[str, Any]] = field(default_factory=list)
    """还需要视觉模型看的附件（`file_id` / `kind` / `name`）。"""

    images: list[str] = field(default_factory=list)
    """与 `pending` **顺序一一对应**的 data URL。"""

    skipped: list[str] = field(default_factory=list)
    """未能处理的附件说明。会如实告知用户，不静默丢弃。"""

    @property
    def needs_vision(self) -> bool:
        """本轮是否需要调用多模态模型。"""
        return bool(self.pending)

    def pending_ids(self) -> list[str]:
        """待视觉分析的 file_id 列表（喂给模型层的 metadata）。"""
        return [str(item.get("file_id", "")) for item in self.pending]


def prepare_media(files: Sequence[Mapping[str, Any]]) -> PreparedMedia:
    """按内容把上传文件分流成「已解析」与「待视觉分析」。

    Args:
        files: 每项含 `file_id` / `kind` / `name` / `raw`（bytes）。
            `raw` 缺省或为空时该文件被记为跳过。
    """
    prepared = PreparedMedia()

    for item in files:
        file_id = str(item.get("file_id", ""))
        name = str(item.get("name") or "未命名")
        kind = str(item.get("kind") or "image")
        raw = item.get("raw") or b""

        if not raw:
            prepared.assets.append(
                MediaAsset(
                    file_id=file_id,
                    kind=kind,
                    name=name,
                    observation="这个文件的内容没有被读取到，本次分析未包含它。",
                )
            )
            prepared.skipped.append(f"{name}（文件内容为空）")
            continue

        if looks_like_pdf(raw):
            prepared.assets.append(_as_document(file_id, kind, name, raw))
            continue

        # 到这里按图片处理。失败时降级为「未能识别」而不是抛错——
        # 一张坏图不该让用户没法描述症状。
        if len(prepared.pending) >= MAX_VISION_IMAGES:
            prepared.assets.append(
                MediaAsset(
                    file_id=file_id,
                    kind=kind,
                    name=name,
                    observation="本次上传的图片较多，这张没有参与分析。",
                )
            )
            prepared.skipped.append(f"{name}（超出单轮图片数量上限）")
            continue

        try:
            data_url, meta = normalize_image(raw)
        except ImageValidationError as exc:
            logger.warning("附件无法处理 | %s | %s", name, exc)
            prepared.assets.append(
                MediaAsset(
                    file_id=file_id,
                    kind=kind,
                    name=name,
                    observation=f"这个文件未能识别：{exc}",
                )
            )
            prepared.skipped.append(f"{name}（{exc}）")
            continue

        logger.info(
            "图片已规范化 | %s | %s → %s | 载荷 %.2fMB",
            name,
            meta["original_size"],
            meta["output_size"],
            meta["payload_mb"],
        )
        prepared.assets.append(
            # observation 留空：真正的观察结果由 Multimodal Analyzer 回填。
            # 这里先写上去会让「还没分析」和「分析完但没看出东西」混为一谈。
            MediaAsset(file_id=file_id, kind=kind, name=name, observation="")
        )
        prepared.pending.append({"file_id": file_id, "kind": kind, "name": name})
        prepared.images.append(data_url)

    return prepared


def _as_document(file_id: str, kind: str, name: str, raw: bytes) -> MediaAsset:
    """PDF 走文本抽取，把结果直接写进 observation。"""
    doc = extract_pdf(raw)
    logger.info(
        "PDF 报告已解析 | %s | 页数=%d | 抽取字符=%d | 截断=%s | 错误=%s",
        name,
        doc.pages,
        len(doc.text),
        doc.truncated,
        doc.error or "-",
    )
    return MediaAsset(
        file_id=file_id,
        kind="report",
        name=name,
        observation=doc.describe(),
    )


def apply_observations(
    assets: Sequence[MediaAsset | Mapping[str, Any]],
    observations: Sequence[Any],
    *,
    vision_ids: Sequence[str],
) -> list[MediaAsset]:
    """把视觉模型的观察结果回填到附件列表上（第 14.2 节）。

    按 `file_id` 匹配而不是按顺序：模型返回的顺序不保证与请求一致，
    按顺序回填会把甲图的描述贴到乙图上——这是最坏的一类错误，
    它产生的是一份**看起来合理但与实际不符**的医疗记录。

    模型没提到的附件保持原样（observation 为空），由 Multimodal Analyzer
    的降级逻辑负责补一句说明。

    Args:
        vision_ids: **实际发给视觉模型**的 file_id。只有这些文件的
            `observation` 允许被覆盖，其余一律保持原样。

            这个参数是必须的，不是保守起见：PDF 报告的 observation 里
            是 pypdf 抽出来的**原文**，而 PDF 从来没有发给视觉模型。
            一旦模型幻觉出一个撞上的 file_id，用它的描述去覆盖抽取文本，
            就等于把一份逐字准确的报告换成了模型的想象。宁可多传一个参数，
            也不要让这种覆盖有机会发生。
    """
    allowed = {str(fid) for fid in vision_ids}
    by_id: dict[str, Any] = {}
    for obs in observations:
        file_id = getattr(obs, "file_id", None)
        if file_id is None and isinstance(obs, Mapping):
            file_id = obs.get("file_id")
        if file_id:
            by_id[str(file_id)] = obs

    result: list[MediaAsset] = []
    for asset in assets:
        item = asset if isinstance(asset, MediaAsset) else MediaAsset.model_validate(asset)
        obs = by_id.get(item.file_id) if item.file_id in allowed else None
        if obs is None:
            result.append(item)
            continue

        get = obs.get if isinstance(obs, Mapping) else lambda n, d="": getattr(obs, n, d)
        note = get("note", "") or ""
        observation = get("observation", "") or ""
        quality = get("quality", "") or ""

        # 质量差或没认出来时，把说明带上——用户需要知道这张图没起到作用
        text = observation
        if note:
            text = f"{text}（{note}）" if text else note
        if quality and quality not in ("清晰",):
            text = f"{text}［图片质量：{quality}］" if text else f"［图片质量：{quality}］"

        result.append(
            MediaAsset(
                file_id=item.file_id,
                kind=item.kind,
                name=item.name,
                observation=text,
            )
        )
    return result


def to_media_assets(files: Sequence[Mapping[str, Any]]) -> list[MediaAsset]:
    """从数据库文件记录构造**未解析**的 `MediaAsset` 列表。

    用于把历史轮次的附件带进本轮上下文（第 42 节 Medical Context Memory）：
    此时只需要展示「有哪些资料」，不需要重新解析一遍。
    """
    return [
        MediaAsset(
            file_id=str(item.get("file_id", "")),
            kind=str(item.get("kind") or "image"),
            name=str(item.get("name") or "未命名"),
            observation=str(item.get("observation") or ""),
        )
        for item in files
    ]


__all__ = [
    "MAX_VISION_IMAGES",
    "PreparedMedia",
    "apply_observations",
    "prepare_media",
    "to_media_assets",
]
