# -*- coding: utf-8 -*-
"""DiseaseKG medical.json → 4 专科 KnowledgeUnit 清洗文件。

一次性离线工具：读 rag-raw/diseasekg/.../medical.json（8808 条疾病），按
category ∪ cure_department 两个字段匹配「眼科/耳鼻喉/骨科/皮肤科」4 个
专科，生成 KnowledgeUnit 格式的清洗文件（只读 raw、只写 processed）。

关键设计
--------
- doc_id 用 MongoDB OID（`_id.$oid`），全局唯一、可溯源，覆盖更新时能定位。
- content 把「疾病名 + 简介 + 病因 + 症状 + 预防/注意事项 + 治疗 + 就诊科室
  + 检查 + 周期 + 治愈率 + 费用 + 推荐药」拼成结构化文本，正对应用户要的
  「疾病名称 + 注意事项 + 就医事项」三要素。
- keywords = 疾病名 + 全部症状，供 BM25 关键词通道用。
- source 如实标注来源（不编造）：OpenKG 开放平台收录 + 原始采集自寻医问药网。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital")
MED = ROOT / "rag-raw" / "diseasekg" / "disease-kb-main" / "data" / "medical.json"
OUT_DIR = ROOT / "rag-raw" / "diseasekg" / "processed"
OUT_FILE = OUT_DIR / "diseasekg_units.json"
STATS_FILE = OUT_DIR / "diseasekg_stats.json"

#: 出处（诚实、可追溯，不把"OpenKG 平台收录"夸大成"OpenKG 官方制作"）。
SOURCE = (
    "OpenKG 开放知识图谱平台 DiseaseKG 数据集"
    "（openkg.cn/dataset/disease-information），原始数据采集自寻医问药网"
)

#: 4 专科关键词（匹配 category 与 cure_department 两个字段，确定性、零猜）。
SPEC = {
    "ophthalmology": ["眼科"],
    "ent": ["耳鼻喉"],
    "orthopedics": ["骨科", "骨外科"],
    "dermatology": ["皮肤科", "皮肤性病", "性病科"],
}


def classify(d: dict) -> str | None:
    """按 category ∪ cure_department 判定归属专科，无匹配返回 None。"""
    cats = d.get("category") or []
    deps = d.get("cure_department") or []
    pool: list[str] = []
    for x in list(cats) + list(deps):
        if isinstance(x, str) and x.strip():
            pool.append(x)
    for spec, kws in SPEC.items():
        if any(kw in t for t in pool for kw in kws):
            return spec
    return None


def join_list(x) -> str:
    """list/str → 顿号连接的字符串（空值返回空串）。"""
    if not x:
        return ""
    if isinstance(x, str):
        return x.strip()
    return "、".join(str(i).strip() for i in x if str(i).strip())


def build_content(d: dict) -> str:
    """拼装注入 Prompt 的核心文本。

    跳过空字段；对长文本字段做长度截断——bge-m3 的 token 上限约 8192，
    而 DiseaseKG 部分疾病的「简介/病因」拼接后可达上万字符（如骨质疏松
    达 1.7 万），会触发 ollama 400 且长文会稀释 embedding 语义。故把
    背景性字段（简介/病因/预防）截到 400 字，检索关键字段（症状）放宽到
    1000 字，其余短字段基本不受影响。
    """
    MAX_SHORT = 400     # 简介/病因/预防/治疗/科室/检查/药物等字段上限
    MAX_SYMPTOM = 1000  # 症状是检索关键字段，放宽上限

    def trunc(v: str, limit: int = MAX_SHORT) -> str:
        v = (v or "").strip()
        return v if len(v) <= limit else v[:limit] + "…"

    parts: list[str] = []

    def add(label: str, val, limit: int = MAX_SHORT) -> None:
        v = val.strip() if isinstance(val, str) else val
        if v:
            parts.append(f"{label}：{trunc(v, limit)}")

    add("简介", d.get("desc"))
    cause = (d.get("cause") or "").strip()
    # 源数据里部分 cause 值自带"病因："前缀，剥掉避免"病因：病因："重复
    for p in ("病因：", "病因:"):
        if cause.startswith(p):
            cause = cause[len(p):].strip()
    add("病因", cause)
    s = join_list(d.get("symptom"))
    if s:
        parts.append(f"症状：{trunc(s, MAX_SYMPTOM)}")
    add("预防与注意事项", d.get("prevent"))
    cw = join_list(d.get("cure_way"))
    if cw:
        parts.append(f"治疗方法：{trunc(cw)}")
    cd = join_list(d.get("cure_department"))
    if cd:
        parts.append(f"就诊科室：{trunc(cd)}")
    chk = join_list(d.get("check"))
    if chk:
        parts.append(f"检查项目：{trunc(chk)}")
    add("治疗周期", d.get("cure_lasttime"))
    add("治愈概率", d.get("cured_prob"))
    add("预估费用", d.get("cost_money"))
    rd = join_list(d.get("recommand_drug"))
    if rd:
        parts.append(f"推荐药物：{trunc(rd)}")
    return "\n".join(parts)


def main() -> None:
    lines = [l for l in MED.read_text(encoding="utf-8").splitlines() if l.strip()]
    data = [json.loads(l) for l in lines]

    units: list[dict] = []
    stats = {
        "total": len(data),
        "by_specialty": {},
        "unmatched": 0,
        "no_oid": 0,
    }

    for d in data:
        spec = classify(d)
        if spec is None:
            stats["unmatched"] += 1
            continue
        oid = (d.get("_id") or {}).get("$oid", "") if isinstance(d.get("_id"), dict) else ""
        if not oid:
            stats["no_oid"] += 1
            oid = (d.get("name") or "unknown").strip() or "unknown"
        name = (d.get("name") or "").strip()

        # keywords = 疾病名 + 全部症状（去重保序）
        seen: set[str] = set()
        kw: list[str] = []
        for k in [name] + [str(s).strip() for s in (d.get("symptom") or [])]:
            if k and k not in seen:
                seen.add(k)
                kw.append(k)

        units.append({
            "specialty": spec,
            "doc_id": f"diseasekg:{oid}",
            "title": name,
            "content": build_content(d),
            "keywords": kw,
            "source": SOURCE,
        })
        stats["by_specialty"][spec] = stats["by_specialty"].get(spec, 0) + 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(units, ensure_ascii=False, indent=2), encoding="utf-8")
    STATS_FILE.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"DONE total_units={len(units)}", flush=True)
    print(f"by_specialty={stats['by_specialty']}", flush=True)
    print(f"unmatched={stats['unmatched']} no_oid={stats['no_oid']}", flush=True)


if __name__ == "__main__":
    main()
