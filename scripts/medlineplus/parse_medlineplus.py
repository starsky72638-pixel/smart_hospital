"""解析 MedlinePlus health-topics XML，抽取英文主题的核心字段。

MedlinePlus 官方 health-topics XML 结构（约 2033 个主题）：
<health-topics total="2033" date-generated="...">
  <health-topic title="A1C" meta-desc="..." url="..." id="..." language="English">
    <also-called>...</also-called>
    <full-summary>HTML escaped (&lt;p&gt;...)</full-summary>
    <group>...</group>
    <mesh-heading><descriptor id="D006442">...</descriptor></mesh-heading>
    ...
  </health-topic>
</health-topics>

抽取字段：title / meta-desc（一句话纯文本描述，最适合做 content）/ also-called
（同义词）/ groups（分组）/ mesh-heading（可关联 MeSH 词表）。
full-summary 暂不抽（HTML 转义长文，实测阶段用不上，且需额外清洗）。

只读 raw，只写 processed（遵守数据层 raw/processed 分离约定）。
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
XML_PATH = ROOT / "rag-raw/medlineplu/mplus_topics_2026-09-17.xml"
OUT = ROOT / "rag-raw/medlineplu/processed/topics.json"


def main() -> None:
    tree = ET.parse(str(XML_PATH))
    root = tree.getroot()
    total = root.get("total", "?")
    topics = []
    for ht in root.iter("health-topic"):
        title = ht.get("title", "")
        if not title:
            continue
        also_called = [x.text or "" for x in ht.findall("also-called")]
        groups = [x.text or "" for x in ht.findall("group")]
        mesh = []
        mh = ht.find("mesh-heading")
        if mh is not None:
            for d in mh.findall("descriptor"):
                mesh.append({"id": d.get("id", ""), "name": (d.text or "").strip()})
        topics.append(
            {
                "title": title,
                "meta_desc": ht.get("meta-desc", ""),
                "url": ht.get("url", ""),
                "also_called": also_called,
                "groups": groups,
                "mesh": mesh,
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(topics, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"extracted {len(topics)} topics (total attr={total}) -> {OUT}")


if __name__ == "__main__":
    main()
