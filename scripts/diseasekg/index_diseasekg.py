# -*- coding: utf-8 -*-
"""DiseaseKG 4 专科疾病 → 4 个专科库入库脚本。

一次性离线工具：读清洗产物 diseasekg_units.json（2026 条，含 specialty 字段），
按 specialty 分组成 4 组，每组用 bge-m3 向量化后批量写入对应 Milvus collection：
    ophthalmology → rag_ophthalmology
    ent           → rag_ent
    orthopedics   → rag_orthopedics
    dermatology   → rag_dermatology

设计要点
--------
- 复用 MilvusStore 的 _ensure_collection / _row，保证 schema 与运行时 100% 一致。
- 分批 embed（默认 64/批走 ollama bge-m3）+ 批量 upsert。
- 每库写完强制 flush + get_collection_stats 核对 row_count。
- --fresh 先 drop 各库再重建（清旧 smoke 测试数据）；--limit 只入库前 N 条供小测。

运行（项目根目录）：
    .venv/Scripts/python.exe scripts/diseasekg/index_diseasekg.py --limit 100 --fresh
    .venv/Scripts/python.exe scripts/diseasekg/index_diseasekg.py --fresh
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # noqa: BLE001
    pass

from app.rag.embedder import BgeM3Embedder  # noqa: E402
from app.rag.indexer import write_stamp  # noqa: E402
from app.rag.milvus_contect import MilvusStore  # noqa: E402
from app.rag.schema import unit_from_dict  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="DiseaseKG 4 专科疾病入库")
    parser.add_argument(
        "--units",
        default=str(ROOT / "rag-raw/diseasekg/processed/diseasekg_units.json"),
        help="清洗产物 diseasekg_units.json 路径",
    )
    parser.add_argument("--batch", type=int, default=64, help="每批 embed 条数")
    parser.add_argument("--limit", type=int, default=0, help="只入库前 N 条（0=全部）")
    parser.add_argument("--fresh", action="store_true", help="先 drop 各专科库再重建")
    args = parser.parse_args()

    raw = json.loads(Path(args.units).read_text(encoding="utf-8"))
    units = [unit_from_dict(u) for u in raw]
    if args.limit and args.limit < len(units):
        units = units[: args.limit]
    print(f"Loaded {len(units)} units", flush=True)

    store = MilvusStore()
    embedder = BgeM3Embedder()

    # 先 embed 1 条拿维度（4 专科共用同一 bge-m3，维度一致）
    dim = len(embedder.embed([units[0].content])[0])
    print(f"vector dim = {dim}", flush=True)

    # 按 specialty 分组
    groups: dict[str, list] = defaultdict(list)
    for u in units:
        groups[u.specialty].append(u)

    total_all = 0
    for spec, g in groups.items():
        name = store._name(spec)
        if args.fresh and store._client.has_collection(name):
            store._client.drop_collection(name)
            print(f"dropped old rag_{spec}", flush=True)
        store._ensure_collection(name, dim)

        done = 0
        for i in range(0, len(g), args.batch):
            batch = g[i : i + args.batch]
            vecs = embedder.embed([u.content for u in batch])
            rows = [store._row(u, v) for u, v in zip(batch, vecs)]
            store._client.upsert(collection_name=name, data=rows)
            done += len(batch)
            print(f"[{spec}] progress {done}/{len(g)}", flush=True)

        # 强制 flush + 用 row_count（含内存 growing segment）核对
        store._client.flush(name)
        stats = store._client.get_collection_stats(name)
        cnt = int(stats.get("row_count", -1))
        print(f"[{spec}] upserted={len(g)} milvus_row_count={cnt}", flush=True)
        if cnt != len(g):
            print(f"[{spec}] WARNING: row count mismatch", flush=True)
            sys.exit(1)
        # 建库成功后落该专科的语料指纹（供 BM25 常驻缓存失效判断，设计 §3.3）。
        # `write_stamp` 内部兜底：写失败只 warning、绝不影响建库结果。
        write_stamp(spec, Path(args.units), cnt)
        total_all += len(g)

    print(f"DONE total_units={total_all}", flush=True)


if __name__ == "__main__":
    main()
