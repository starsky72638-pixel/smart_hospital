# -*- coding: utf-8 -*-
"""一次性规范化：把已落盘的骨科图像标签由 MURA 原始编码 `0`/`1` 改为 `normal`/`abnormal`。

来源依据（arXiv:1712.06957 / MURA 官方）：
    "binary label y∈{0,1} indicating whether the study is normal or abnormal, respectively"
    ⇒ 0 = normal，1 = abnormal

做两件事（均为原地、可重复执行）：
1. 目录重命名 `data/images/ortho/{0,1}` → `data/images/ortho/{normal,abnormal}`；
   目标目录已存在时**拒绝执行**，避免覆盖。
2. 重写 `data/meta/images_manifest.jsonl`：`specialty == "ortho"` 的记录按同一映射
   同步修改 `label` 与 `path`；其余专科记录逐字节保持原样。

配套改动：`download_medical_images.py` 的 ortho 源已加 `label_map`，
后续重跑不会再产生 `0`/`1` 目录。

用法：
    python normalize_ortho_labels.py            # 干跑，只打印计划
    python normalize_ortho_labels.py --apply     # 实际执行
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

FT_ROOT = Path(__file__).resolve().parents[1]
IMG_ROOT = FT_ROOT / "data" / "images"
MANIFEST = FT_ROOT / "data" / "meta" / "images_manifest.jsonl"

LABEL_MAP = {"0": "normal", "1": "abnormal"}
SPECIALTY = "ortho"


def plan_dirs() -> list[tuple[Path, Path]]:
    jobs = []
    for old, new in LABEL_MAP.items():
        src, dst = IMG_ROOT / SPECIALTY / old, IMG_ROOT / SPECIALTY / new
        if src.exists():
            jobs.append((src, dst))
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="骨科标签 0/1 → normal/abnormal 规范化")
    ap.add_argument("--apply", action="store_true", help="实际执行（默认干跑）")
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    ortho = [r for r in rows if r.get("specialty") == SPECIALTY]
    print(f"清单共 {len(rows)} 条，其中 ortho {len(ortho)} 条")
    print(f"清单内 ortho 标签分布：{dict(Counter(r['label'] for r in ortho).most_common())}")

    jobs = plan_dirs()
    print("\n目录重命名计划：")
    if not jobs:
        print("  （无待重命名目录：可能已规范化）")
    for src, dst in jobs:
        n = sum(1 for f in src.rglob("*") if f.is_file())
        exists = "目标已存在(将拒绝)" if dst.exists() else "ok"
        print(f"  {src.relative_to(FT_ROOT)}  ({n} 文件)  →  {dst.relative_to(FT_ROOT)}   [{exists}]")

    need = [r for r in ortho if r["label"] in LABEL_MAP]
    print(f"\n清单待改写记录：{len(need)} 条")

    if not args.apply:
        print("\n[dry-run] 未做任何改动。加 --apply 执行。")
        return 0

    # ---- 1) 目录重命名 ----
    for src, dst in jobs:
        if dst.exists():
            print(f"  ✗ 目标已存在，跳过：{dst}")
            return 2
        src.rename(dst)
        print(f"  ✓ {src.name} → {dst.name}")

    # ---- 2) 重写清单（其余专科记录原样保留）----
    changed = 0
    for r in rows:
        if r.get("specialty") != SPECIALTY:
            continue
        new_lab = LABEL_MAP.get(r["label"])
        if not new_lab:
            continue
        r["label"] = new_lab
        for old, new in LABEL_MAP.items():
            r["path"] = r["path"].replace(f"{SPECIALTY}\\{old}\\", f"{SPECIALTY}\\{new}\\")
        r["label_normalized_from"] = "MURA 0/1 encoding"
        changed += 1
    tmp = MANIFEST.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(MANIFEST)
    print(f"  ✓ 清单已重写，改写 {changed} 条")

    # ---- 3) 校验 ----
    rows2 = [json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    o2 = [r for r in rows2 if r.get("specialty") == SPECIALTY]
    print(f"\n校验：清单 {len(rows2)} 条（原 {len(rows)}）")
    print(f"  ortho 标签分布：{dict(Counter(r['label'] for r in o2).most_common())}")
    miss = [r["path"] for r in rows2 if not (FT_ROOT / r["path"]).exists()]
    disk = {str(f.relative_to(IMG_ROOT / SPECIALTY)).replace("\\", "/")
            for f in (IMG_ROOT / SPECIALTY).rglob("*") if f.is_file()}
    inman = {r["path"].replace("\\", "/").split(f"{SPECIALTY}/", 1)[-1] for r in o2}
    print(f"  磁盘 ortho 文件 {len(disk)}；清单 ortho {len(inman)}；"
          f"清单指向缺失文件 {len(miss)}；磁盘孤儿 {len(disk - inman)}")
    ok = (len(rows2) == len(rows)) and not miss and not (disk - inman) and len(o2) == len(ortho)
    print("  " + ("✅ 规范化通过：四专科清单与磁盘 1:1，标签已语义化"
                  if ok else "❌ 校验未通过，见上方计数"))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
