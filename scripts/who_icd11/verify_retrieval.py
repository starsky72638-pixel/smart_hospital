"""检索验证：用中文症状 query 测 routing 分诊库的向量召回质量。

把结果写到 UTF-8 文件（logs/retrieval_verify.txt），避免 Windows 控制台
重定向的中文乱码。每个 query 检索 top_k=3，打印命中疾病名 + 出处 + 相似度。
"""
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

from app.rag.embedder import get_embedder  # noqa: E402
from app.rag.milvus_contect import get_store  # noqa: E402

# (query, 期望专科) —— 覆盖 4 专科 + 通用症状
QUERIES = [
    ("身上起了很多红色疹子，非常痒", "皮肤科"),
    ("眼睛红肿疼痛，不停流泪，看东西模糊", "眼科"),
    ("耳朵疼痛，有脓液流出，听力下降", "耳鼻喉"),
    ("膝盖疼痛肿胀，走路困难", "骨科"),
    ("发烧、咳嗽、喉咙痛", "呼吸/感染"),
    ("皮肤上长了水疱，刺痛", "皮肤科"),
]

OUT = ROOT / "logs" / "retrieval_verify.txt"


def main() -> None:
    embedder = get_embedder()
    store = get_store()
    lines = []
    for q, expect in QUERIES:
        vec = embedder.embed([q])[0]
        hits = store.search(vec, "routing", 3)
        lines.append(f"=== Query: {q}  (期望: {expect}) ===")
        if not hits:
            lines.append("  (无命中)")
        for u, score in hits:
            lines.append(f"  [{score:.4f}] {u.title}  --  {u.source}")
            if u.content and u.content != u.title:
                lines.append(f"        定义: {u.content[:60]}")
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
