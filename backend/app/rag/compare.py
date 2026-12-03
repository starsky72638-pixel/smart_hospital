"""RAG 三方案对比实验脚本：无 RAG vs 一般 RAG（向量）vs 混合检索。

运行方式（在 backend 目录下）：
    python -m app.rag.compare

用途
----
量化「检索环节」三种方案的差异，为论文「实验验证」一节提供数据。
三组对照：
    1. off     = 无 RAG（不检索，直接空结果）—— 基线
    2. vector  = 一般 RAG（单通道向量检索）
    3. hybrid  = 混合检索（BM25 关键词 + 向量语义，RRF 融合）

指标
----
    - Hit@k ：正确文档是否进入 top-k 结果（命中率）
    - MRR   ：正确文档的倒数排名（1/rank，排第一=1，没进结果=0）

⚠ 关于 mock embedding 的诚实说明
---------------------------------
当前 EMBEDDER=mock（哈希向量，无语义）。mock 向量基于「字符 bigram 哈希」，
与 BM25 的字面匹配存在重叠，因此「vector vs hybrid」的差异在 mock 下会被
低估。装上 bge-m3（真实语义 embedding）后重跑本脚本，两者差异才会真正拉开——
本脚本不改任何代码即可复用（embedder 由环境变量切换）。

测试集
------
内置 12 条（query → 期望命中的 doc_id），覆盖 1 个路由证据库 + 4 个专科库。
query 用「患者主诉」风格，模拟真实问诊输入。
"""

from __future__ import annotations

from app.rag.config import DEFAULT_KNOWLEDGE_PATH
from app.rag.indexer import index_units
from app.rag.retriever import retrieve_hybrid, retrieve_vector

#: (specialty, query, 期望命中的 doc_id)
TEST_CASES: list[tuple[str, str, str]] = [
    ("routing", "皮肤瘙痒起水疱该挂哪个科", "routing_skin"),
    ("routing", "膝盖疼扭伤了挂哪个科", "routing_bone"),
    ("routing", "嗓子疼说话声音嘶哑", "routing_ent"),
    ("routing", "眼睛发红发痒挂哪个科", "routing_eye"),
    ("dermatology", "身上起了水疱还很疼", "derm_shingles"),
    ("dermatology", "皮肤反复瘙痒起红疹还渗水", "derm_eczema"),
    ("orthopedics", "摔了一跤腿疼肿了还畸形", "ortho_fracture"),
    ("orthopedics", "脚踝扭了一下肿了有瘀斑", "ortho_sprain"),
    ("ent", "耳朵疼还流脓听力下降", "ent_otitis"),
    ("ent", "鼻子堵打喷嚏流鼻涕", "ent_rhinitis"),
    ("ophthalmology", "眼睛红痒有分泌物还流泪", "opht_conjunctivitis"),
    ("ophthalmology", "眼皮红肿疼痛摸到硬结", "opht_hordeolum"),
]


def _hit_at_k(ranked_doc_ids: list[str], gold: str, k: int) -> int:
    return 1 if gold in ranked_doc_ids[:k] else 0


def _reciprocal_rank(ranked_doc_ids: list[str], gold: str) -> float:
    for i, doc_id in enumerate(ranked_doc_ids):
        if doc_id == gold:
            return 1.0 / (i + 1)
    return 0.0


def _run_mode(mode: str, top_k: int = 3) -> dict:
    """对一种检索模式跑完整测试集，返回指标汇总。

    mode: "off" | "vector" | "hybrid"（off 直接空结果，不调用检索函数）。
    """
    hits_1 = hits_3 = 0
    mrr_sum = 0.0
    per_case: list[tuple[str, str, str, str]] = []

    for specialty, query, gold in TEST_CASES:
        if mode == "off":
            hits: list = []
        elif mode == "vector":
            hits = retrieve_vector(specialty, query, top_k)
        else:  # hybrid
            hits = retrieve_hybrid(specialty, query, top_k)

        ranked_ids = [unit.doc_id for unit, _score in hits]
        hits_1 += _hit_at_k(ranked_ids, gold, 1)
        hits_3 += _hit_at_k(ranked_ids, gold, 3)
        mrr_sum += _reciprocal_rank(ranked_ids, gold)
        top1 = ranked_ids[0] if ranked_ids else "（无）"
        per_case.append((query, gold, top1, "✓" if gold in ranked_ids[:3] else "✗"))

    n = len(TEST_CASES)
    return {
        "mode": mode,
        "hit1": hits_1 / n,
        "hit3": hits_3 / n,
        "mrr": mrr_sum / n,
        "per_case": per_case,
    }


def main() -> None:
    # 1. 建库（把 knowledge.json 灌进当前 store；store 是进程内单例）
    print("=== 建库 ===")
    counts = index_units(DEFAULT_KNOWLEDGE_PATH)
    for collection, n in sorted(counts.items()):
        print(f"  {collection}: {n} 条")
    print(f"  总计: {sum(counts.values())} 条\n")

    # 2. 三种模式各跑一遍
    results = [_run_mode(m) for m in ("off", "vector", "hybrid")]

    # 3. 输出对比表
    print("=" * 60)
    print("RAG 三方案检索对比（Hit@1 / Hit@3 / MRR）")
    print("=" * 60)
    name_map = {"off": "无 RAG（基线）", "vector": "一般 RAG（向量）", "hybrid": "混合检索"}
    print(f"{'模式':<16}{'Hit@1':>8}{'Hit@3':>8}{'MRR':>8}")
    print("-" * 40)
    for r in results:
        print(
            f"{name_map[r['mode']]:<16}{r['hit1']*100:>7.1f}%{r['hit3']*100:>7.1f}%"
            f"{r['mrr']:>8.3f}"
        )
    print()

    # 4. 逐条明细（方便看哪个 query 命中了什么）
    print("逐条明细（查询 → 金标 doc → top1 命中 → 是否进 top3）")
    print("-" * 60)
    for r in results:
        print(f"\n【{name_map[r['mode']]}】")
        for query, gold, top1, mark in r["per_case"]:
            print(f"  {mark} {query}  →  期望={gold}  top1={top1}")


if __name__ == "__main__":
    main()
