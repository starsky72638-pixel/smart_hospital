"""bge-m3 中→英跨语言召回实测。

方法：把 MedlinePlus 全部英文主题（title + meta-desc）embed 成文档向量，
用中文疾病名 query 检索，看对应英文主题能否进入 top-k。
量化 bge-m3 的「中文问题 → 英文内容」召回能力，据此决定 MedlinePlus
是直接英文入库，还是先翻译成中文。

结果写到 logs/crosslingual_result.txt（UTF-8），避免控制台中文乱码。
"""
import json
import sys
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

TOPICS = ROOT / "rag-raw/medlineplu/processed/topics.json"
OUT = ROOT / "logs/crosslingual_result.txt"

# (中文 query, 期望的英文 MedlinePlus 主题名)
QUERIES = [
    ("带状疱疹", "Shingles"),
    ("湿疹", "Eczema"),
    ("银屑病", "Psoriasis"),
    ("皮肤癌", "Skin Cancer"),
    ("痤疮", "Acne"),
    ("白内障", "Cataract"),
    ("青光眼", "Glaucoma"),
    ("结膜炎", "Pink Eye"),
    ("中耳炎", "Ear Infections"),
    ("鼻窦炎", "Sinusitis"),
    ("扁桃体炎", "Tonsillitis"),
    ("关节炎", "Arthritis"),
    ("骨质疏松", "Osteoporosis"),
    ("骨折", "Fractures"),
]


def embed_batch(embedder, texts, batch=64):
    vecs = []
    for i in range(0, len(texts), batch):
        vecs.extend(embedder.embed(texts[i : i + batch]))
    return vecs


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


def main() -> None:
    topics = json.loads(TOPICS.read_text(encoding="utf-8"))
    titles = {t["title"].lower(): t for t in topics}

    missing = [en for _, en in QUERIES if en.lower() not in titles]
    lines = [f"docs={len(topics)}  missing_topics={missing}"]

    embedder = BgeM3Embedder()
    docs = [f"{t['title']}. {t['meta_desc']}" for t in topics]
    lines.append(f"embedding {len(docs)} docs ...")
    doc_vecs = embed_batch(embedder, docs)

    lines.append("")
    lines.append("=== 中->英 召回结果 ===")
    hit1 = hit3 = 0
    n = 0
    for zh, en in QUERIES:
        if en.lower() not in titles:
            continue
        n += 1
        qvec = embedder.embed([zh])[0]
        scored = sorted(range(len(doc_vecs)), key=lambda i: -cos(qvec, doc_vecs[i]))
        rank = None
        for r, i in enumerate(scored, 1):
            if topics[i]["title"].lower() == en.lower():
                rank = r
                break
        top3 = [
            (topics[i]["title"], round(cos(qvec, doc_vecs[i]), 3)) for i in scored[:3]
        ]
        ok1 = rank == 1
        ok3 = rank is not None and rank <= 3
        hit1 += ok1
        hit3 += ok3
        tag = "HIT1" if ok1 else ("HIT3" if ok3 else "MISS")
        lines.append(f"[{zh}] -> 期望[{en}] 排名={rank} {tag} | top3={top3}")

    lines.append("")
    lines.append(
        f"=== 汇总: Hit@1={hit1}/{n} ({hit1 / n * 100:.0f}%)  "
        f"Hit@3={hit3}/{n} ({hit3 / n * 100:.0f}%) ==="
    )
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
