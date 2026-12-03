# -*- coding: utf-8 -*-
"""清理图像目录里的「孤儿文件」：磁盘上存在但不在 images_manifest.jsonl 清单内的图片。

为什么需要：清单是后续构 SFT 的唯一事实来源（vision 任务只认清单里的路径）。
若磁盘上留有历史遗留/命名方案变更产生的图片，会造成「磁盘张数 ≠ 清单张数」，
统计与训练集口径不一致。本脚本把孤儿文件**非破坏性移动**到
`data/images/_raw/orphans_archive/<专科>/`，不做删除。

用法：
    python prune_orphan_images.py            # 干跑（只报告）
    python prune_orphan_images.py --apply    # 实际移动到归档目录
    python prune_orphan_images.py --apply --specialty eye
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

FT_ROOT = Path(__file__).resolve().parents[1]
IMG_ROOT = FT_ROOT / "data" / "images"
MANIFEST = FT_ROOT / "data" / "meta" / "images_manifest.jsonl"
ARCHIVE = IMG_ROOT / "_raw" / "orphans_archive"
SPECIALTIES = ("skin", "eye", "ortho", "ent")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="移动清单外的孤儿图片到归档目录（非破坏）")
    ap.add_argument("--apply", action="store_true", help="不传则只报告（dry-run）")
    ap.add_argument("--specialty", nargs="*", default=list(SPECIALTIES))
    args = ap.parse_args(argv)

    if not MANIFEST.exists():
        print(f"清单不存在：{MANIFEST}")
        return 2
    listed = set()
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            listed.add(json.loads(line)["path"])

    total = 0
    for spec in args.specialty:
        d = IMG_ROOT / spec
        if not d.exists():
            continue
        orphans = []
        for p in sorted(d.rglob("*.jpg")):
            rel = str(p.relative_to(FT_ROOT))
            if rel not in listed:
                orphans.append(p)
        keep = sum(1 for _ in d.rglob("*.jpg")) - len(orphans)
        print(f"[{spec}] 磁盘 {keep + len(orphans)} 张 | 清单内 {keep} | 孤儿 {len(orphans)}")
        for p in orphans[:5]:
            print(f"    - {p.relative_to(IMG_ROOT)}")
        if args.apply and orphans:
            dst_root = ARCHIVE / spec
            dst_root.mkdir(parents=True, exist_ok=True)
            for p in orphans:
                tgt = dst_root / p.parent.name / p.name
                tgt.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(tgt))
            print(f"    → 已归档 {len(orphans)} 张到 {dst_root}")
        total += len(orphans)
    print(f"\n{'已归档' if args.apply else '待归档'}孤儿文件合计：{total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
