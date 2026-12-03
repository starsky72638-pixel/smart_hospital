"""检索验证：4 个专科库的向量检索效果。

用中文疾病/症状 query 分别查 4 个专科 collection，输出 top 命中。
只读 Milvus，不写任何数据。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.rag.milvus_contect import MilvusStore
from app.rag.embedder import BgeM3Embedder

# 各专科的测试 query（中文症状/疾病描述）
QUERIES = {
    "ophthalmology": [
        "眼睛红肿、流泪、看东西模糊",
        "白内障",
        "青光眼",
    ],
    "ent": [
        "耳朵疼痛、流脓、听力下降",
        "鼻塞、打喷嚏、流鼻涕",
        "喉咙痛、吞咽困难",
    ],
    "orthopedics": [
        "膝盖疼痛、肿胀、走路困难",
        "腰椎间盘突出",
        "骨折",
    ],
    "dermatology": [
        "皮肤红疹、瘙痒",
        "痤疮、青春痘",
        "带状疱疹、水疱刺痛",
    ],
}

SPEC_CN = {
    "ophthalmology": "眼科",
    "ent": "耳鼻喉科",
    "orthopedics": "骨科",
    "dermatology": "皮肤科",
}


def main():
    store = MilvusStore()
    embedder = BgeM3Embedder()
    out_lines = []

    for spec, queries in QUERIES.items():
        out_lines.append(f"========== {SPEC_CN[spec]} ({spec}) ==========")
        for q in queries:
            qv = embedder.embed([q])[0]
            hits = store.search(qv, spec, top_k=3)
            out_lines.append(f"\n[Q] {q}")
            if not hits:
                out_lines.append("    (无结果)")
                continue
            for i, (unit, score) in enumerate(hits, 1):
                content = (unit.content or "")[:80]
                out_lines.append(f"    #{i} score={score:.3f} | {unit.title}")
                out_lines.append(f"       {content}")
        out_lines.append("")

    out = ROOT / "logs" / "diseasekg_verify.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(out_lines), encoding="utf-8")
    print(f"WROTE {len(out_lines)} lines to {out}")


if __name__ == "__main__":
    main()
