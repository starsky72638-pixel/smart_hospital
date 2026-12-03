"""MedlinePlus 英文主题 → 中文翻译 + WHO 术语锚定脚本。

数据层约定：只读 rag-raw/medlineplu/ 原始 XML，只写 processed/。代码在 scripts/。

流程：
1. 过滤 language="English"（剔除 1016 个西语主题，避免噪声）。
2. 用 ollama qwen2.5vl:7b（format=json 结构化输出）把 title + meta-desc 翻成中文。
3. 术语锚定（确定性精确匹配，零假阳性）：
   - 用 WHO 10834 条中文疾病名 + WHO 官方 indexTerm 同义词建 lookup；
   - 翻译后的中文标题 == WHO 标准名 → 锚定（canonical）；
   - == WHO 同义词 → 锚定到对应标准名；
   - 否则保留模型翻译（不锚定，仍为正确中文，但不链接 ICD 编码）。
4. 产出 processed/medlineplus_zh.json + translate_stats.json。

运行（项目根目录）：
    .venv/Scripts/python.exe scripts/medlineplus/translate_medlineplus.py --limit 20
    .venv/Scripts/python.exe scripts/medlineplus/translate_medlineplus.py --full --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

XML = ROOT / "rag-raw/medlineplu/mplus_topics_2026-09-17.xml"
WHO_UNITS = ROOT / "rag-raw/who_icd11/2026-01/zh/processed/routing_units.json"
OUT_DIR = ROOT / "rag-raw/medlineplu/processed"
OLLAMA = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen2.5vl:7b"

PROMPT = (
    "Translate the medical topic below from English to Simplified Chinese. "
    'Return a JSON object with exactly two keys: "title" and "desc". '
    'The "title" should be the standard/common Chinese medical term. '
    'The "desc" should be a natural Simplified Chinese translation of the description.\n\n'
    "Topic title: {title}\n"
    "Description: {desc}"
)


def chat_json(prompt: str, timeout: int = 180) -> dict:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        content = json.loads(r.read().decode("utf-8"))["message"]["content"]
    # qwen 有时会在 JSON 前后夹带解释文字，这里做容错抽取
    start = content.find("{")
    end = content.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"no json in response: {content[:120]}")
    return json.loads(content[start : end + 1])


def load_who_lookup() -> dict:
    units = json.loads(WHO_UNITS.read_text(encoding="utf-8"))
    title2code: dict[str, str] = {}
    syn2codes: dict[str, list[str]] = {}
    doc2title: dict[str, str] = {}
    for u in units:
        code = u.get("doc_id", "")
        title = (u.get("title") or "").strip()
        if not code or not title:
            continue
        title2code[title] = code
        doc2title[code] = title
        for kw in u.get("keywords") or []:
            kw = (kw or "").strip()
            if kw:
                syn2codes.setdefault(kw, [])
                if code not in syn2codes[kw]:
                    syn2codes[kw].append(code)
    # 只保留"唯一对应一个编码"的同义词（歧义同义词不锚定，避免锚错）
    syn2code = {kw: codes[0] for kw, codes in syn2codes.items() if len(codes) == 1}
    return {"title2code": title2code, "syn2code": syn2code, "doc2title": doc2title}


def load_topics() -> list[dict]:
    tree = ET.parse(str(XML))
    root = tree.getroot()
    topics = []
    for ht in root.iter("health-topic"):
        if ht.get("language") != "English":
            continue
        title = ht.get("title", "")
        if not title:
            continue
        topics.append(
            {
                "title_en": title,
                "meta_desc": ht.get("meta-desc", ""),
                "url": ht.get("url", ""),
                "also_called": [x.text or "" for x in ht.findall("also-called")],
            }
        )
    return topics


def translate_one(item: dict) -> dict:
    try:
        obj = chat_json(PROMPT.format(title=item["title_en"], desc=item["meta_desc"] or "(none)"))
        item["title_zh"] = (obj.get("title") or "").strip()
        item["desc_zh"] = (obj.get("desc") or "").strip()
        item["status"] = "ok"
    except Exception as e:  # noqa: BLE001 - 单条失败不中断整体
        item["title_zh"] = ""
        item["desc_zh"] = ""
        item["status"] = f"failed: {e}"
    return item


def main() -> None:
    parser = argparse.ArgumentParser(description="MedlinePlus 中文化 + WHO 锚定")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条（0=全部）")
    parser.add_argument("--full", action="store_true", help="处理全部英文主题")
    parser.add_argument("--workers", type=int, default=1, help="翻译并发数")
    args = parser.parse_args()

    topics = load_topics()
    print(f"English topics: {len(topics)}", flush=True)
    if args.limit and args.limit < len(topics):
        topics = topics[: args.limit]

    t0 = time.time()
    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(translate_one, t) for t in topics]
            for i, fut in enumerate(as_completed(futs), 1):
                fut.result()
                if i % 20 == 0:
                    print(f"translated {i}/{len(topics)}", flush=True)
    else:
        for i, t in enumerate(topics, 1):
            translate_one(t)
            if i % 20 == 0:
                print(f"translated {i}/{len(topics)}", flush=True)
    dt = time.time() - t0
    print(f"translation done in {dt:.0f}s ({dt / max(len(topics), 1):.1f}s/topic)", flush=True)

    # 确定性精确匹配锚定
    lookup = load_who_lookup()
    title2code = lookup["title2code"]
    syn2code = lookup["syn2code"]
    doc2title = lookup["doc2title"]

    anchored_title = 0
    anchored_syn = 0
    for item in topics:
        zh = item.get("title_zh", "")
        item["anchor_code"] = ""
        item["anchor_title"] = ""
        item["anchor_type"] = "none"
        if item["status"] != "ok" or not zh:
            continue
        if zh in title2code:
            item["anchor_code"] = title2code[zh]
            item["anchor_title"] = zh
            item["anchor_type"] = "title"
            anchored_title += 1
        elif zh in syn2code:
            code = syn2code[zh]
            item["anchor_code"] = code
            item["anchor_title"] = doc2title.get(code, "")
            item["anchor_type"] = "synonym"
            anchored_syn += 1

    ok = sum(1 for t in topics if t["status"] == "ok")
    failed = len(topics) - ok
    anchored = anchored_title + anchored_syn

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "medlineplus_zh.json").write_text(
        json.dumps(topics, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    stats = {
        "total": len(topics),
        "translated_ok": ok,
        "translated_failed": failed,
        "anchored_total": anchored,
        "anchored_by_title": anchored_title,
        "anchored_by_synonym": anchored_syn,
        "anchor_rate": round(anchored / max(ok, 1), 4),
        "model": MODEL,
    }
    (OUT_DIR / "translate_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("STATS=", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
