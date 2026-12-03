# -*- coding: utf-8 -*-
"""实验 A：纯检索通道对比（vector vs hybrid），不跑模型。

目的：在「患者主诉 → 科室」任务上，单独量化 **RAG 检索算法本身** 的能力，
对比两个检索通道：
    - vector = 单通道向量检索（bge-m3 语义召回）
    - hybrid = 混合检索（BM25 关键词 + 向量语义，RRF 融合）

预测口径：对每条主诉，对 4 个专科库分别检索，取「相似度最高的专科」作为
预测科室（top-1）。这是确定性、可解释的检索打分，不是模型概率。

与 eval_rag_fallback.py（A2 兜底评估）同一思路，但这里：
    - 数据集换成 800 条固定分层回归集（每专科 200 条）；
    - 同时对比 vector / hybrid 两路；
    - 采用批量 embedding + 预构建 BM25 索引，避免每条重复请求。

输入：title + patient_desc（不含 doctor_answer / label / source / sample_id）。
只读数据，不修改任何原始数据与业务代码。

用法（在项目根目录，用项目 venv）：
    python scripts/eval_rag_channels.py [--limit N]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # scripts/ 的上一级 = 项目根
DATA_DIR = PROJECT_ROOT / "data" / "evaluation" / "lcmdc"
OUT_DIR = DATA_DIR / "rag_compare_out"

sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import pandas as pd

from app.rag.bm25 import BM25
from app.rag.embedder import get_embedder
from app.rag.milvus_contect import get_store

# ---- 路径 ----
TESTDATA = str(DATA_DIR / "testdata" / "lcmdc_4specialty_test.csv")
IDS_800 = str(DATA_DIR / "eval_800_fixed_sample_ids.csv")
OUT_TXT = str(OUT_DIR / "eval_rag_channels_report.txt")
OUT_CSV = str(OUT_DIR / "eval_rag_channels_detail.csv")

KEYS = ["dermatology", "orthopedics", "ent", "ophthalmology"]
KEY2NAME = {
    "dermatology": "皮肤科",
    "orthopedics": "骨科",
    "ent": "耳鼻喉科",
    "ophthalmology": "眼科",
}
NAME2KEY = {v: k for k, v in KEY2NAME.items()}
SPECIALTY_NAMES = [KEY2NAME[k] for k in KEYS]


def build_query(title: str, desc: str) -> str:
    """与模型评测一致的输入口径：仅 title + patient_desc。"""
    t = (title or "").strip()
    d = (desc or "").strip()
    if t and t not in d:
        return f"{t}。{d}"
    return d


def _doc_text(unit) -> str:
    """复现 retriever._doc_text：keywords 拼接两遍抬高关键词权重。"""
    parts = [unit.title, unit.content]
    if unit.keywords:
        parts.append(" ".join(unit.keywords))
        parts.append(" ".join(unit.keywords))
    return " ".join(p for p in parts if p)


def _rrf_fusion(vec_hits, bm25_hits, k: int = 60):
    """复现 retriever._rrf_fusion，返回融合后按分数降序的 (doc_id, score)。"""
    scores: dict[str, float] = {}
    for rank, (unit, _score) in enumerate(vec_hits):
        scores[unit.doc_id] = scores.get(unit.doc_id, 0.0) + 1.0 / (k + rank + 1)
    for rank, (unit, _score) in enumerate(bm25_hits):
        scores[unit.doc_id] = scores.get(unit.doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def load_samples() -> pd.DataFrame:
    """读 800 条固定样本：从 testdata 按 eval_800 的 sample_id 过滤。"""
    df = pd.read_csv(TESTDATA, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    ids = pd.read_csv(IDS_800, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    fixed_ids = [str(x) for x in ids["sample_id"].tolist()]
    sub = df[df["sample_id"].astype(str).isin(fixed_ids)]
    sub = sub.set_index("sample_id").loc[fixed_ids].reset_index()
    return sub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全量）")
    args = ap.parse_args()

    sub = load_samples()
    if args.limit:
        sub = sub.head(args.limit)
    n = len(sub)
    print(f"本次检索对比 {n} 条（源 800 条固定分层集）", flush=True)

    queries = [build_query(r["title"], r["patient_desc"]) for _, r in sub.iterrows()]
    true_names = [str(r["label"]).strip() for _, r in sub.iterrows()]

    embedder = get_embedder()
    store = get_store()

    # ---- 预构建：4 专科库的 BM25 索引（hybrid 通道用）----
    bm25_idx: dict[str, tuple[list, BM25]] = {}
    for key in KEYS:
        units = store.list_units(key)
        bm25 = BM25([_doc_text(u) for u in units]) if units else None
        bm25_idx[key] = (units, bm25)

    # ---- 批量 embedding（分片请求：ollama bge-m3 单请求文本量过大会 400）----
    print("批量 embedding 中 ...", flush=True)
    _BATCH = 32  # 每片文本条数，避免单次 /v1/embeddings 请求超限
    query_vecs: list[list[float]] = []
    for i in range(0, len(queries), _BATCH):
        chunk = queries[i : i + _BATCH]
        query_vecs.extend(embedder.embed(chunk))
        print(f"  embedding {min(i + _BATCH, len(queries))}/{len(queries)}", flush=True)

    top_k = 3  # 融合/检索 top-k（与 config.top_k 一致）

    # 结果容器：每路 每条 -> 预测专科名 + 各专科分数
    def run_channel(mode: str) -> tuple[list[str], list[float]]:
        preds: list[str] = []
        latencies: list[float] = []
        for idx, (title, desc) in enumerate(zip(sub["title"], sub["patient_desc"])):
            t0 = time.perf_counter()
            qvec = query_vecs[idx]
            best_key = None
            best_score = -1.0
            for key in KEYS:
                if mode == "vector":
                    hits = store.search(qvec, key, top_k=1)
                    score = hits[0][1] if hits else 0.0
                else:  # hybrid
                    units, bm25 = bm25_idx[key]
                    vec_hits = store.search(qvec, key, top_k)
                    # 向量通道的 doc_id -> 余弦相似度，供跨库可比打分用
                    vec_score_by_id = {u.doc_id: s for u, s in vec_hits}
                    if bm25 is None:
                        bm25_hits: list = []
                    else:
                        bm25_scores = bm25.score(build_query(title, desc))
                        scored = [
                            (units[i], bm25_scores[i])
                            for i in range(len(units))
                            if bm25_scores[i] > 0
                        ]
                        scored.sort(key=lambda x: x[1], reverse=True)
                        bm25_hits = scored[:top_k]
                    fused = _rrf_fusion(vec_hits, bm25_hits)
                    if not fused:
                        score = 0.0
                    else:
                        # 跨库比较必须用「余弦相似度」而非 RRF 排名分：
                        # RRF 分 1/(60+rank) 只依赖库内名次、不含语义相似度，
                        # 跨 4 库比较会大面积并列（都≈0.016）退化。这里取
                        # 「RRF 重排后 top-1 文档」的余弦相似度作为该库代表
                        # 分数，与 vector 通道同口径、可跨库公平比较。
                        score = vec_score_by_id.get(fused[0][0], 0.0)
                if score > best_score:
                    best_score = score
                    best_key = key
            preds.append(KEY2NAME.get(best_key, "__EMPTY__"))
            latencies.append(time.perf_counter() - t0)
        return preds, latencies

    print("vector 通道检索中 ...", flush=True)
    vector_preds, vector_latencies = run_channel("vector")
    print("hybrid 通道检索中 ...", flush=True)
    hybrid_preds, hybrid_latencies = run_channel("hybrid")

    # ---- 指标 ----
    def evaluate(preds: list[str]) -> dict:
        correct = sum(1 for t, p in zip(true_names, preds) if t == p)
        per: dict[str, dict] = {}
        for nm in SPECIALTY_NAMES:
            sup = sum(1 for t in true_names if t == nm)
            corr = sum(1 for t, p in zip(true_names, preds) if t == nm and p == nm)
            per[nm] = {
                "support": sup,
                "correct": corr,
                "recall": corr / sup if sup else 0.0,
            }
        return {"accuracy": correct / n if n else 0.0, "per": per}

    vec_res = evaluate(vector_preds)
    hyb_res = evaluate(hybrid_preds)

    # ---- 明细 CSV ----
    detail = pd.DataFrame({
        "sample_id": sub["sample_id"].tolist(),
        "title": sub["title"].tolist(),
        "patient_desc": sub["patient_desc"].tolist(),
        "true_label": true_names,
        "vector_pred": vector_preds,
        "hybrid_pred": hybrid_preds,
        "vector_correct": [int(t == p) for t, p in zip(true_names, vector_preds)],
        "hybrid_correct": [int(t == p) for t, p in zip(true_names, hybrid_preds)],
        "vector_latency_s": [round(x, 3) for x in vector_latencies],
        "hybrid_latency_s": [round(x, 3) for x in hybrid_latencies],
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    detail.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # ---- 报告 ----
    lines = []
    lines.append("=" * 64)
    lines.append("实验 A：纯检索通道对比（vector vs hybrid，无模型）")
    lines.append("=" * 64)
    lines.append(f"样本: {n} 条（LCMDC 800 条固定分层集，每专科 200）")
    lines.append(f"口径: 对 4 专科库分别检索取 top-1 相似度最高者为预测科室")
    lines.append("")
    lines.append("【总体准确率】")
    lines.append(f"  vector (单通道向量): {vec_res['accuracy']*100:.2f}%")
    lines.append(f"  hybrid (BM25+向量RRF): {hyb_res['accuracy']*100:.2f}%")
    lines.append(f"  差值: {(hyb_res['accuracy']-vec_res['accuracy'])*100:+.2f}pp")
    lines.append("")
    lines.append("【每类 Recall（检索命中率）】")
    lines.append(f"  {'科室':<6} {'样本':>5} {'vector':>9} {'hybrid':>9}")
    for nm in SPECIALTY_NAMES:
        v = vec_res["per"][nm]
        h = hyb_res["per"][nm]
        lines.append(
            f"  {nm:<6} {v['support']:>5} {v['recall']*100:>8.2f}% {h['recall']*100:>8.2f}%"
        )
    lines.append("")
    report = "\n".join(lines)
    print(report)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n明细: {OUT_CSV}")
    print(f"报告: {OUT_TXT}")


if __name__ == "__main__":
    main()
    print("DONE")
