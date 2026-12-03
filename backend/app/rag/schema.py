"""RAG 数据结构（知识单元）。

职责边界：只定义「一条知识长什么样」，不含任何检索/向量化/存储逻辑。
建库（indexer）与检索（retriever）都围绕这个结构展开。

一个 `KnowledgeUnit` 就是知识库里的一条记录，建库时写入、检索时取出。
五个知识库共用同一套字段，差异只体现在 `specialty` 与 `content` 的语义：

    - 路由证据库（specialty="routing"）：
        content = 「某种症状/图片特征 → 该去哪个专科」的证据
    - 四个专科库（specialty="dermatology" 等）：
        content = 该专科的鉴别要点 / 诊疗指南条目

字段说明
--------
specialty : 归属专科的 key。路由证据库用固定值 "routing"。
doc_id    : 唯一标识，用于去重、溯源、更新时覆盖旧记录。
title     : 标题（如「带状疱疹的鉴别要点」），展示与日志用。
content   : 正文，检索命中后注入 Prompt 的核心文本。
keywords  : 关键词列表，供 BM25 / 关键词精确命中，也可辅助过滤。
source    : 出处（哪本指南/第几节），论文与答辩要写出处。
"""

from __future__ import annotations

from dataclasses import dataclass, field


#: 路由证据库的专属 specialty 值，与四个专科库（dermatology 等）区分开。
ROUTING_SPECIALTY = "routing"


@dataclass(frozen=True)
class KnowledgeUnit:
    """一条知识记录（不可变，建库后内容不被改动）。"""

    specialty: str
    doc_id: str
    title: str
    content: str
    keywords: tuple[str, ...] = field(default_factory=tuple)
    source: str = ""

    def to_text(self) -> str:
        """渲染成注入 Prompt 的纯文本（标题 + 正文 + 出处）。"""
        parts: list[str] = []
        if self.title:
            parts.append(f"【{self.title}】")
        if self.content:
            parts.append(self.content)
        if self.source:
            parts.append(f"（出处：{self.source}）")
        return "\n".join(parts)


def unit_from_dict(raw: dict) -> KnowledgeUnit:
    """从字典（如 JSON 文件里读出的条目）构造 `KnowledgeUnit`。

    对缺字段保持宽容：keywords 缺省为空元组、source 缺省为空串，
    避免因一条数据写得不完整就让整次建库失败。
    """
    return KnowledgeUnit(
        specialty=str(raw.get("specialty", "")),
        doc_id=str(raw.get("doc_id", raw.get("id", ""))),
        title=str(raw.get("title", "")),
        content=str(raw.get("content", "")),
        keywords=tuple(str(k) for k in (raw.get("keywords") or [])),
        source=str(raw.get("source", "")),
    )


__all__ = ["ROUTING_SPECIALTY", "KnowledgeUnit", "unit_from_dict"]
