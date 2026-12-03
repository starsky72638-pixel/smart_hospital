"""离线建库（indexing）。

职责边界：把知识数据（JSON 文件里的条目）→ 向量化 → 写入向量库。
这是一次性的批量动作，与「每次问诊都跑」的在线检索（retriever）严格分开。

运行方式（在 backend 目录下）：
    python -m app.rag.indexer
    或
    python -m app.rag.indexer --path <知识数据.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from app.rag.config import DEFAULT_KNOWLEDGE_PATH, RAG_DIR
from app.rag.embedder import get_embedder
from app.rag.milvus_contect import get_store
from app.rag.schema import unit_from_dict

#: 语料指纹文件（BM25 常驻缓存据此判断是否需重建）。
STAMP_PATH = RAG_DIR / ".corpus_stamp.json"


def load_units(path: Path) -> list:
    """从 JSON 文件读取知识条目列表。

    文件格式：一个 JSON 数组，每项含 specialty / doc_id / title / content /
    keywords / source（缺省字段由 `unit_from_dict` 宽容处理）。
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError(f"知识数据文件应为 JSON 数组：{path}")
    return [unit_from_dict(item) for item in raw]


def write_stamp(specialty: str, source_json_path: Path, n: int) -> Path | None:
    """把**单个专科**的语料指纹**合并**写入 `.corpus_stamp.json`。

    真实建库走 `scripts/who_icd11/index_routing.py` / `scripts/diseasekg/
    index_diseasekg.py`（直连 `MilvusStore`，不经 `index_units`），故把写
    stamp 抽成这个公共函数，由建库脚本在 `upsert` 成功后调用。

    与 `bm25_cache._fingerprint` 的读取口径**严格一致**：

    - 键 `specialty`：必须与 `BM25Cache` 的缓存键相同——即 collection 去掉
      `rag_` 前缀后的专科 key（routing / dermatology / orthopedics / ent /
      ophthalmology，见 `RagConfig.collections`）。
    - 值 `{n, sha1, built_at}`：**sha1 = 源 JSON 文件的字节摘要**
      （`Path(source_json_path).read_bytes()`）。

    「合并」语义：文件里已有的**其它**专科条目会被保留并原样写回——这样
    indexer 批量建库与两个真实建库脚本各自写各自的专科、互不覆盖；
    对同一 `(specialty, 文件内容, n)` 重复调用得到同一指纹（幂等）。

    「永不抛异常」：任何异常（文件缺失、权限、磁盘满…）只 `print` 一条
    warning 并返回 `None`——stamp 仅是「缓存是否需要重建」的优化信号，
    写失败最多让 `BM25Cache` 退化为 TTL/count 兜底，**绝不允许影响建库主流程**。

    Args:
        specialty: 专科 key（与 `bm25_cache` 缓存键一致）。
        source_json_path: 该专科语料的源 JSON 文件（sha1 取它的字节）。
        n: 该专科写入的条目数。

    Returns:
        写入成功的 stamp 文件路径；失败返回 `None`。
    """
    try:
        sha1 = hashlib.sha1(Path(source_json_path).read_bytes()).hexdigest()
        # 合并写：先读回旧内容（损坏则忽略旧值、整体重写），再覆盖本专科条目
        stamp: dict = {}
        if STAMP_PATH.is_file():
            try:
                loaded = json.loads(STAMP_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    stamp = loaded
            except Exception:  # noqa: BLE001 - stamp 损坏则丢弃旧值、整体重写
                stamp = {}
        stamp[specialty] = {
            "n": int(n),
            "sha1": sha1,
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        STAMP_PATH.write_text(
            json.dumps(stamp, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return STAMP_PATH
    except Exception as exc:  # noqa: BLE001 - stamp 失败不影响建库结果
        print(f"[warn] 语料 stamp 写入失败（不影响建库）：{exc}")
        return None


def _write_stamp(path: Path, counts: dict[str, int]) -> Path | None:
    """批量写 stamp（`index_units` 用）：逐专科委托给公共 `write_stamp` 合并写。"""
    for specialty, n in counts.items():
        write_stamp(specialty, path, n)
    return STAMP_PATH


def index_units(path: Path) -> dict[str, int]:
    """建库：读条目 → 向量化 → 写入向量库，返回各 collection 的写入条数。

    Returns:
        `{collection_name: 写入条数}`，便于日志与验证。
    """
    units = load_units(path)
    embedder = get_embedder()
    store = get_store()

    # 一次批量向量化（比逐条调 embed 更高效，真实 embedding 模型尤其如此）
    vectors = embedder.embed([u.content for u in units])

    counts: dict[str, int] = {}
    for unit, vec in zip(units, vectors):
        store.upsert(unit, vec)
        counts[unit.specialty] = counts.get(unit.specialty, 0) + 1

    # 写库成功后落语料指纹（供 BM25 常驻缓存失效判断，§3.3）
    try:
        _write_stamp(path, counts)
    except Exception as exc:  # noqa: BLE001 - stamp 失败不影响建库结果
        print(f"[warn] 语料 stamp 写入失败（不影响建库）：{exc}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 离线建库")
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_KNOWLEDGE_PATH,
        help="知识数据 JSON 文件路径",
    )
    args = parser.parse_args()

    if not args.path.is_file():
        raise SystemExit(f"知识数据文件不存在：{args.path}")

    counts = index_units(args.path)
    print("=== RAG 建库完成 ===")
    for collection, n in sorted(counts.items()):
        print(f"  {collection}: {n} 条")
    print(f"  总计: {sum(counts.values())} 条")
    print(f"  语料 stamp: {STAMP_PATH}")


if __name__ == "__main__":
    main()


__all__ = ["index_units", "load_units", "write_stamp"]
