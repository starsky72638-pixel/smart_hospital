"""WHO ICD-11 中文疾病 → routing 分诊库入库脚本。

一次性离线工具：读清洗产物 routing_units.json（10834 条），分批用 bge-m3
向量化，批量写入 Milvus 的 rag_routing collection。

设计要点
--------
- 分批 embed（默认每批 64 条走 ollama bge-m3），避免一次性喂 1 万条把
  ollama 打爆 / 超时（bge-m3 单批 input 上限约 8192 token）。
- 批量 upsert（每批 64 条一次写），比逐条 HTTP 快两个数量级。
- 复用 app.rag.milvus_contect.MilvusStore 的 schema 定义与字段映射
  （_ensure_collection / _row），保证与运行时检索 100% 一致，避免两处
  schema 漂移。
- 默认不删旧数据；--fresh 会先 drop 再重建（清掉旧 smoke 测试数据）。

运行（在项目根目录）：
    .venv/Scripts/python.exe scripts/who_icd11/index_routing.py --limit 100
    .venv/Scripts/python.exe scripts/who_icd11/index_routing.py --fresh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

# 先加载 .env，再 import app.rag（config 是模块级单例，import 时读环境变量）
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # noqa: BLE001 - dotenv 缺省时靠 config 默认值兜底
    pass

from app.rag.embedder import BgeM3Embedder  # noqa: E402
from app.rag.indexer import write_stamp  # noqa: E402
from app.rag.milvus_contect import MilvusStore  # noqa: E402
from app.rag.schema import unit_from_dict  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="WHO 中文疾病入库 routing 分诊库")
    parser.add_argument(
        "--units",
        default=str(
            ROOT
            / "rag-raw/who_icd11/2026-01/zh/processed/routing_units.json"
        ),
        help="清洗产物 routing_units.json 路径",
    )
    parser.add_argument("--batch", type=int, default=64, help="每批 embed 条数")
    parser.add_argument("--limit", type=int, default=0, help="只入库前 N 条（0=全部，供小测）")
    parser.add_argument("--fresh", action="store_true", help="先 drop rag_routing 再重建")
    args = parser.parse_args()

    units_path = Path(args.units)
    raw = json.loads(units_path.read_text(encoding="utf-8"))
    units = [unit_from_dict(u) for u in raw]
    if args.limit and args.limit < len(units):
        units = units[: args.limit]
    print(f"Loaded {len(units)} units", flush=True)

    store = MilvusStore()
    embedder = BgeM3Embedder()
    name = store._name("routing")

    # 先 embed 1 条拿维度
    dim = len(embedder.embed([units[0].content])[0])
    print(f"vector dim = {dim}", flush=True)

    if args.fresh and store._client.has_collection(name):
        store._client.drop_collection(name)
        print("dropped old rag_routing", flush=True)

    store._ensure_collection(name, dim)
    print("collection ready", flush=True)

    total = len(units)
    done = 0
    for i in range(0, total, args.batch):
        batch = units[i : i + args.batch]
        vecs = embedder.embed([u.content for u in batch])
        rows = [store._row(u, v) for u, v in zip(batch, vecs)]
        store._client.upsert(collection_name=name, data=rows)
        done += len(batch)
        print(f"progress {done}/{total}", flush=True)

    # 强制 flush 落盘，确保数据可被检索/查询（Milvus upsert 是异步的，
    # 数据先进入内存 growing segment，不 flush 时 query 看不到完整数量）
    store._client.flush(name)
    stats = store._client.get_collection_stats(name)
    cnt = int(stats.get("row_count", -1))
    print(f"DONE total={total} milvus_row_count={cnt}", flush=True)
    if cnt != total:
        print("WARNING: row count mismatch, investigate", flush=True)
        sys.exit(1)

    # 建库成功后落语料指纹（供 BM25 常驻缓存失效判断，设计 §3.3）。
    # `write_stamp` 内部兜底：写失败只 warning、绝不影响建库结果。
    write_stamp("routing", units_path, cnt)


if __name__ == "__main__":
    main()
