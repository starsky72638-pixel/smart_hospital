"""vector vs hybrid 检索对比实验（P0-3 切 hybrid 的验证脚本）。

直接调用 retriever 的 retrieve_vector / retrieve_hybrid 两个函数做同 query 对比，
不依赖 .env 里的 RAG_MODE（两者在单进程里同时可测）。

同时量化 hybrid 的一个已知性能隐患：retrieve_hybrid 每次查询都 list_units
拉全库 + 现建 BM25 倒排索引，routing 库（10834 条）开销会被放大。

只读 Milvus / ollama，不写任何数据。
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

# 关键：app.rag.config 为解耦不 import app.config，故必须手动加载 .env，
# 否则 os.getenv 拿不到 RAG_EMBEDDER/RAG_STORE，会退回 mock+memory 空库。
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from app.rag.retriever import retrieve_vector, retrieve_hybrid, _doc_text
from app.rag.bm25 import BM25
from app.rag.milvus_contect import get_store

# (specialty, query, 期望命中的标题关键词)
CASES = [
    # routing 库：症状 -> 疾病判断（含历史偏移案例）
    ("routing", "膝盖疼", ["膝", "关节"]),
    ("routing", "青春痘", ["痤疮"]),
    ("routing", "耳朵疼", ["中耳炎"]),
    ("routing", "眼睛红肿流泪", ["结膜炎"]),
    ("routing", "带状疱疹", ["带状疱疹"]),
    # 4 专科库：疾病 -> 治疗/注意事项
    ("dermatology", "青春痘怎么治疗", ["痤疮"]),
    ("orthopedics", "膝盖疼肿胀走路困难", ["膝"]),
    ("ent", "耳朵疼流脓听力下降", ["中耳炎"]),
    ("ophthalmology", "眼睛干涩疲劳", ["干眼"]),
    ("ophthalmology", "睑缘炎", ["睑缘炎"]),
]

SPEC_CN = {
    "routing": "识别库",
    "dermatology": "皮肤科",
    "orthopedics": "骨科",
    "ent": "耳鼻喉科",
    "ophthalmology": "眼科",
}


def fmt_hits(hits) -> list[str]:
    if not hits:
        return ["    (无结果)"]
    lines = []
    for i, (unit, score) in enumerate(hits, 1):
        lines.append(f"    #{i} {score:.3f} | {unit.title}")
    return lines


def judge(hits, expect) -> str:
    titles = " ".join(u.title for u, _ in hits)
    return "✓命中" if any(e in titles for e in expect) else "✗偏移"


def main():
    store = get_store()
    out: list[str] = []

    # 预热：每个 specialty 先跑一次 search，触发 Milvus load + ollama 首次响应
    for spec in {c[0] for c in CASES}:
        try:
            retrieve_vector(spec, "预热", top_k=1)
        except Exception as exc:  # noqa: BLE001
            out.append(f"[预热失败] {spec}: {exc}")

    out.append("=" * 60)
    out.append("vector vs hybrid 召回对比（top_k=3）")
    out.append("=" * 60)

    for spec, query, expect in CASES:
        out.append(f"\n【{SPEC_CN[spec]} · {spec}】 Q: {query}  期望: {'/'.join(expect)}")

        t0 = time.perf_counter()
        try:
            vhits = retrieve_vector(spec, query, top_k=3)
        except Exception as exc:  # noqa: BLE001
            vhits = []
            out.append(f"    [vector 异常] {exc}")
        tv = time.perf_counter() - t0
        out.append(f"  [vector] {tv*1000:6.0f}ms  {judge(vhits, expect)}")
        out.extend(fmt_hits(vhits))

        t0 = time.perf_counter()
        try:
            hhits = retrieve_hybrid(spec, query, top_k=3)
        except Exception as exc:  # noqa: BLE001
            hhits = []
            out.append(f"    [hybrid 异常] {exc}")
        th = time.perf_counter() - t0
        out.append(f"  [hybrid] {th*1000:6.0f}ms  {judge(hhits, expect)}")
        out.extend(fmt_hits(hhits))

    # 量化 hybrid 的性能隐患：list_units + BM25 建索引的独立开销
    out.append("\n" + "=" * 60)
    out.append("hybrid 每次查询的额外开销拆解（BM25 现建索引）")
    out.append("=" * 60)
    for spec in ("routing", "dermatology"):
        t0 = time.perf_counter()
        units = store.list_units(spec)
        t_list = time.perf_counter() - t0
        t0 = time.perf_counter()
        bm25 = BM25([_doc_text(u) for u in units])
        t_index = time.perf_counter() - t0
        out.append(
            f"  {spec:14s} 文档数={len(units):6d}  "
            f"list_units={t_list*1000:6.0f}ms  BM25建索引={t_index*1000:6.0f}ms  "
            f"合计={ (t_list+t_index)*1000:6.0f}ms/次"
        )

    out_path = ROOT / "logs" / "hybrid_compare.txt"
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"WROTE {len(out)} lines -> {out_path}")


if __name__ == "__main__":
    main()
