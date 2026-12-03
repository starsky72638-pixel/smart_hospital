#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WHO ICD-11 原始 JSON-LD → 分诊库 KnowledgeUnit 清洗脚本（数据层专用）。

职责（严格遵守数据规划）：
  1. 读 manifest.json 定位每个实体的 raw 文件（不逐个扫目录，用 manifest 的 file 字段）；
  2. 读取 raw 文件，提取 classKind / code / title / definition / indexTerm / parent 链；
  3. 过滤非疾病实体，只保留「01-22 章 疾病/损伤主干」的疾病类别；
  4. 生成 KnowledgeUnit 格式的 JSON 数组（specialty="routing"），供 indexer.py 入库；
  5. 输出详细统计到 processed/parse_stats.json（UTF-8，规避控制台 GBK 乱码）。

原则：只读 raw、只写 processed，**绝不覆盖原始数据**。

过滤规则（全部是确定性搬运，不靠脚本猜测）：
  - 硬过滤 1：classKind != "category" 一律排除
      （chapter 章节 / block 分块 / window 窗口 / 根节点）。
  - 硬过滤 2：按 WHO 官方 parent 链上溯章节，只保留章节码 ∈ {01..22}
      （疾病与损伤主干）。被排除的补充章：
        23 疾病或死亡的外因、24 影响健康状态/保健接触的因素、25 特殊目的编码、
        26 传统医学病证、V 功能评定、X 扩展码（严重程度/解剖/药剂等非疾病编码）。
  - 软过滤（默认关闭，--drop-residual 开启）：title 含「未特指/未指定/其他特指」
    的兜底分类（ICD 合法编码，临床常见「未特指的 XX」，默认保留，仅统计数量）。

字段映射（raw JSON-LD → KnowledgeUnit）：
  - specialty = "routing"
  - doc_id    = f"icd11:{code}"
  - title     = 中文疾病名
  - content   = definition（有则作疾病描述）；无则退化为 title（仅名称可检索）
  - keywords  = indexTerm 同义/索引词（WHO 官方标签，去重并剔除与 title 相同者）
  - source    = "WHO ICD-11 <release> <linearization> 第<章节>章（代码 <code>）"

用法：
  python scripts/who_icd11/parse_to_units.py                 # 默认清洗 01-22 章
  python scripts/who_icd11/parse_to_units.py --drop-residual # 额外剔除「未特指/其他」兜底
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "rag-raw" / "who_icd11" / "2026-01" / "zh"
MANIFEST_PATH = BASE / "metadata" / "manifest.json"
RAW_DIR = BASE / "raw"
PROCESSED_DIR = BASE / "processed"

#: 疾病主干章节（01-22）。这些章节的 category 才是「疾病/损伤」实体。
DISEASE_CHAPTERS = {f"{i:02d}" for i in range(1, 23)}  # {"01", ..., "22"}

#: 兜底分类特征词（未特指 / 其他特指），仅用于统计，默认不剔除。
RESIDUAL_MARKERS = ("未特指", "未指定", "其他特指")


def _lang_value(node) -> str | None:
    if isinstance(node, dict):
        v = node.get("@value")
        return str(v) if v is not None else None
    if isinstance(node, str):
        return node
    return None


def _index_terms(data: dict) -> list[str]:
    terms: list[str] = []
    for t in data.get("indexTerm", []) or []:
        if isinstance(t, dict):
            lbl = _lang_value(t.get("label"))
            if lbl:
                terms.append(lbl)
    return terms


def _load_all() -> tuple[list[dict], dict[str, dict], dict[str, str]]:
    """读 manifest + 全部 raw，返回 (entities, by_id 元数据, chapter 映射)。

    chapter 映射：entity_id -> 章节码（如 "14"）。
    """
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    entities = manifest["entities"]

    by_id: dict[str, dict] = {}
    chapter_of: dict[str, str] = {}

    for e in entities:
        f = RAW_DIR / Path(e["file"]).name
        info: dict = {
            "entity_id": e["entity_id"],
            "code": e.get("code"),
            "title": e.get("title"),
            "parent_ids": e.get("parent_ids", []),
            "classKind": None,
        }
        if f.is_file():
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                data = {}
            info["data"] = data
            info["classKind"] = data.get("classKind")
        else:
            info["data"] = {}
        by_id[e["entity_id"]] = info

        if info["classKind"] == "chapter":
            code = str(e.get("code") or "").strip()
            if code:
                chapter_of[e["entity_id"]] = code

    return entities, by_id, chapter_of


def _find_chapter(eid: str, by_id: dict, chapter_of: dict, memo: dict) -> str | None:
    """沿 parent 链上溯到 chapter，返回章节码（带 memo）。"""
    if eid in memo:
        return memo[eid]
    if eid in chapter_of:
        memo[eid] = chapter_of[eid]
        return chapter_of[eid]
    info = by_id.get(eid)
    if not info:
        memo[eid] = None
        return None
    for p in info.get("parent_ids", []):
        c = _find_chapter(p, by_id, chapter_of, memo)
        if c:
            memo[eid] = c
            return c
    memo[eid] = None
    return None


def parse_entities(drop_residual: bool = False) -> tuple[list[dict], dict]:
    entities, by_id, chapter_of = _load_all()
    release = "2026-01"
    linearization = "mms"
    # 从 manifest 头部补齐 release/linearization（若有）
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    release = manifest.get("release", release)
    linearization = manifest.get("linearization", linearization)

    units: list[dict] = []
    stats: dict = {
        "total_in_manifest": len(entities),
        "classkind": {},
        "dropped_non_category": {},
        "dropped_extra_chapter": {},
        "dropped_residual": 0,
        "kept": 0,
        "kept_with_definition": 0,
        "kept_with_keywords": 0,
        "residual_in_kept": 0,
        "chapter_distribution": {},
        "code_prefix": {},
    }

    classkind_counter: Counter = Counter()
    dropped_by_kind: Counter = Counter()
    dropped_by_chapter: Counter = Counter()
    chapter_counter: Counter = Counter()
    code_prefix_counter: Counter = Counter()
    memo: dict[str, str | None] = {}

    for e in entities:
        info = by_id[e["entity_id"]]
        ck = info.get("classKind") or "(missing)"
        classkind_counter[ck] += 1

        if ck != "category":
            dropped_by_kind[ck] += 1
            continue

        code = (info.get("code") or "").strip()
        if not code:
            dropped_by_kind["(category_without_code)"] += 1
            continue

        chapter = _find_chapter(e["entity_id"], by_id, chapter_of, memo) or "(orphan)"
        if chapter not in DISEASE_CHAPTERS:
            dropped_by_chapter[chapter] += 1
            continue

        data = info["data"]
        title = _lang_value(data.get("title")) or ""
        definition = _lang_value(data.get("definition"))
        terms = _index_terms(data)

        is_residual = any(m in title for m in RESIDUAL_MARKERS)
        if is_residual:
            stats["residual_in_kept"] += 1
            if drop_residual:
                stats["dropped_residual"] += 1
                continue

        keywords: list[str] = []
        for t in terms:
            if t and t != title and t not in keywords:
                keywords.append(t)

        content = definition if definition else title

        units.append({
            "specialty": "routing",
            "doc_id": f"icd11:{code}",
            "title": title,
            "content": content,
            "keywords": keywords,
            "source": f"WHO ICD-11 {release} {linearization} 第{chapter}章（代码 {code}）",
        })

        chapter_counter[chapter] += 1
        code_prefix_counter[code[0]] += 1
        if definition:
            stats["kept_with_definition"] += 1
        if keywords:
            stats["kept_with_keywords"] += 1

    stats["classkind"] = dict(classkind_counter)
    stats["dropped_non_category"] = dict(dropped_by_kind)
    stats["dropped_extra_chapter"] = dict(dropped_by_chapter)
    stats["kept"] = len(units)
    stats["chapter_distribution"] = dict(sorted(chapter_counter.items()))
    stats["code_prefix"] = dict(sorted(code_prefix_counter.items()))
    return units, stats


def write_outputs(units: list[dict], stats: dict) -> tuple[Path, Path]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    units_path = PROCESSED_DIR / "routing_units.json"
    units_path.write_text(
        json.dumps(units, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    stats["generated_at"] = datetime.now(timezone.utc).isoformat()
    stats["input_manifest"] = str(MANIFEST_PATH)
    stats["output_units_file"] = str(units_path)
    stats_path = PROCESSED_DIR / "parse_stats.json"
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return units_path, stats_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="WHO ICD-11 → 分诊库 KnowledgeUnit 清洗（只读 raw、只写 processed）"
    )
    parser.add_argument(
        "--drop-residual",
        action="store_true",
        help="额外剔除「未特指/其他特指」兜底分类（默认保留，仅统计）",
    )
    args = parser.parse_args()

    units, stats = parse_entities(drop_residual=args.drop_residual)
    units_path, stats_path = write_outputs(units, stats)

    print(f"[done] 清洗完成：保留 {stats['kept']} 条 → {units_path.name}")
    print(f"[done] 统计已写入 → {stats_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
