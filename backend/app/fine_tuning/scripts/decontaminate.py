# -*- coding: utf-8 -*-
"""P0 红线：按 **完整 LCMDC 测试集（14,174 条）** 对训练语料做去污染。

背景（本轮实测，见 `_ft_redline.txt`）：
- 既有 `data/evaluation/lcmdc/dataset/triage_clean/*.csv` **只**针对 800 条基准集
  （`eval_800_fixed_sample_ids.csv`）做了去污染；
- 对**完整 14,174 条测试集**（`testdata/lcmdc_4specialty_test.csv`），它们仍有大量重叠：
  `label_3_train_clean` 5,155 行 / 4,847 样本 = **34.20%**、`label_3_verylite_train_clean` 5.82%、
  `label_1_train_clean` 3.65% —— 污染被旧口径低估约 19 倍。
- 微调红线要求：训练语料不得含任何测试集文本。故必须按**完整测试集**重新去污染。

本脚本以**原始训练切分**（`dataset/triage/*/label_*_train.csv`）为唯一输入，一次性剔除
与完整测试集发生文本命中的行，输出到 `fine_tuning/data/text/<name>.decon.csv`。
（原始切分的去污染天然覆盖旧口径：E800 ⊆ 完整测试集。）

命中口径与 `finetune_guard.py` **完全一致**（复用其 norm / join_rule / 指纹表）：
归一化 = NFKC + lower + 仅保留字母与数字；命中 = 语料 `titles` / `infos` / `titles。infos`
（joined）三字段的归一化文本 **任一** 命中评测集 `joined` / `title` / `desc` 三张指纹表
**任一** —— 即 3×3 交叉比对，安全优先的保守超集。

> 交叉比对是必需的：实测存在「语料 `infos` 归一化后恰等于评测集 `title`+`desc` 拼接」的样本
> （`label_1_train` row 118711 / 179800、`label_3_train` row 113007 / 130467，对应评测样本
> 4597 / 5073）。只比**同名字段**（`infos`↔`desc`、`titles`↔`title`）会整体漏掉这一类，
> 泄漏文本仍会进入 SFT 训练集。

用法：
    python decontaminate.py                 # 全量去污染（5 个训练语料）
    python decontaminate.py --dry-run       # 只统计不落盘
    python decontaminate.py --verify        # 仅复扫已产出文件（应为 0 命中）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

# --- 路径引导：复用工程 scripts/ 下的 finetune_guard（唯一事实来源，避免口径漂移）---
FT_ROOT = Path(__file__).resolve().parents[1]          # .../backend/app/fine_tuning
PROJECT_ROOT = FT_ROOT.parents[2]                      # .../smart_hospital
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import finetune_guard as G  # noqa: E402

OUT_DIR = FT_ROOT / "data" / "text"
META_DIR = FT_ROOT / "data" / "meta"

#: 训练语料清单：逻辑名 → 原始训练切分路径
CORPORA = {
    "label_1_train": G.TRIAGE / "label_1_cls_data" / "label_1_train.csv",
    "label_1_lite_train": G.TRIAGE / "label_1_lite_data" / "label_1_lite_train.csv",
    "label_1_verylite_train": G.TRIAGE / "label_1_verylite_data" / "label_1_verylite_train.csv",
    "label_3_train": G.TRIAGE / "label_3_cls_data" / "label_3_train.csv",
    "label_3_verylite_train": G.TRIAGE / "label_3_verylite_data" / "label_3_verylite_train.csv",
}

#: 医患问答语料（「专科文本问诊」任务的答案来源）
CONSULT_DIR = G.LCM / "dataset" / "consultation"
CONSULT_GLOB = "med_qa_*.txt"
#: 问题/回答的最小长度，低于此值视为脏行
QA_MIN_LEN = 4
#: 问答行分隔符：2 个及以上空白（实测每行均含，gb18030 编码）
GAP_RE = re.compile(r"\s{2,}")


def sha1_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def decontaminate(name: str, src: Path, dst_dir: Path, dry_run: bool = False) -> dict:
    """剔除与完整测试集命中的行，写出 <name>.decon.csv。返回统计记录。"""
    s_join, s_title, s_desc, n_eval = G.build_eval_fingerprints()
    enc = G.detect_encoding(src)
    dst = dst_dir / f"{name}.decon.csv"
    rows = kept = dropped = 0
    dropped_samples: set[str] = set()
    dropped_rows_idx: list[int] = []
    sample_drops: list[dict] = []

    with open(src, encoding=enc, newline="") as fi:
        rd = csv.DictReader(fi)
        fields = rd.fieldnames or []
        fo = None
        wr = None
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            fo = open(dst, "w", encoding="utf-8", newline="")
            wr = csv.DictWriter(fo, fieldnames=fields, lineterminator="\n")
            wr.writeheader()
        try:
            for i, r in enumerate(rd):
                rows += 1
                ti = (r.get("titles") or "").strip()
                inf = (r.get("infos") or "").strip()
                fields_norm = {"joined": G.norm(G.join_rule(ti, inf)),
                               "titles": G.norm(ti),
                               "infos": G.norm(inf)}
                # 交叉比对：语料**任一字段**的 norm 命中评测集**任一指纹表**即判泄漏。
                # 必须交叉而不能只比同名字段——实测存在「语料 infos 恰等于评测集 title+desc
                # 拼接」的样本（label_1_train row 118711/179800、label_3_train row
                # 113007/130467），同名字段口径（infos↔desc、titles↔title）会整体漏掉这一类。
                hit = hit_on = None
                for col, nv in fields_norm.items():
                    if not nv:
                        continue
                    sid = s_join.get(nv) or s_title.get(nv) or s_desc.get(nv)
                    if sid:
                        hit, hit_on = sid, col
                        break
                if hit:
                    dropped += 1
                    dropped_samples.add(hit)
                    if len(dropped_rows_idx) < 200:
                        dropped_rows_idx.append(i)
                    if len(sample_drops) < 50:
                        sample_drops.append({"row": i, "eval_sample_id": hit,
                                             "on": hit_on or ""})
                    continue
                kept += 1
                if wr is not None:
                    wr.writerow(r)
        finally:
            if fo is not None:
                fo.close()

    rec = {
        "name": name,
        "src": str(src),
        "dst": None if dry_run else str(dst),
        "encoding": enc,
        "eval_scope": G.scope_desc(),
        "eval_n": n_eval,
        "src_rows": rows,
        "kept_rows": kept,
        "dropped_rows": dropped,
        "dropped_eval_samples": len(dropped_samples),
        "drop_rate_rows": round(dropped / rows, 6) if rows else 0.0,
        "drop_rate_vs_eval": round(len(dropped_samples) / n_eval, 6) if n_eval else 0.0,
        "first_dropped_rows": dropped_rows_idx[:20],
        "drop_examples": sample_drops,
        "sha1_src": sha1_of(src),
        "sha1_dst": None if dry_run else sha1_of(dst),
    }
    return rec


def decontaminate_consult(dst_dir: Path, dry_run: bool = False) -> dict:
    """对 consultation/med_qa_*.txt 去污染，产出干净问答对 jsonl。

    实测（`_ft_qa_redline.json`）：原始 476,965 对中有 15,029 个**问句**命中完整 14,174 条
    测试集（回答 0 命中）—— 不去污染就会把测试集文本注入 SFT 训练语料。
    """
    s_join, s_title, s_desc, n_eval = G.build_eval_fingerprints()
    dst = dst_dir / "consult_qa.decon.jsonl"
    stats = {"files": [], "pairs": 0, "kept": 0, "dropped": 0, "junk": 0,
             "hit_examples": []}
    fo = None
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        fo = open(dst, "w", encoding="utf-8", newline="")
    try:
        for p in sorted(CONSULT_DIR.glob(CONSULT_GLOB)):
            f_kept = f_drop = f_junk = 0
            for i, line in enumerate(p.read_text(encoding="gb18030").splitlines()):
                m = GAP_RE.search(line)
                if not m or m.start() == 0:
                    f_junk += 1
                    continue
                q = line[:m.start()].strip().strip('"').strip()
                a = line[m.end():].strip().strip('"').strip()
                if len(q) < QA_MIN_LEN or len(a) < QA_MIN_LEN:
                    f_junk += 1
                    continue
                stats["pairs"] += 1
                nq = G.norm(q)
                hit = s_join.get(nq) or s_title.get(nq) or s_desc.get(nq)
                if hit:
                    f_drop += 1
                    if len(stats["hit_examples"]) < 20:
                        stats["hit_examples"].append(
                            {"file": p.name, "line": i, "eval_sample_id": hit, "q_head": q[:60]})
                    continue
                f_kept += 1
                if fo is not None:
                    fo.write(json.dumps({"q": q, "a": a, "src": p.name, "line": i},
                                        ensure_ascii=False) + "\n")
            stats["files"].append({"file": p.name, "kept": f_kept, "dropped": f_drop,
                                   "junk": f_junk})
            stats["kept"] += f_kept
            stats["dropped"] += f_drop
            stats["junk"] += f_junk
    finally:
        if fo is not None:
            fo.close()
    stats["dst"] = None if dry_run else str(dst)
    stats["sha1_dst"] = None if dry_run else sha1_of(dst)
    return stats


def verify(out_dir: Path) -> list[dict]:
    """复扫已产出的 .decon.csv，确认对完整测试集 0 命中（自证）。"""
    out = []
    for p in sorted(out_dir.glob("*.decon.csv")):
        sc = G.scan_corpus(p)
        out.append({"file": p.name, "rows": sc["rows"], "hit_rows": sc["hit_rows"],
                    "hit_samples": sc["hit_samples"], "clean": sc["hit_rows"] == 0})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="按完整 LCMDC 测试集去污染训练语料（P0 红线）")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    ap.add_argument("--verify", action="store_true", help="仅复扫已产出文件")
    ap.add_argument("--skip-consult", action="store_true", help="跳过错诊问答语料去污染")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    print(f"== 去污染（口径：{G.scope_desc()}）==")
    print(f"输入：原始训练切分 {G.TRIAGE}")
    print(f"输出：{out_dir}")
    print("")

    if args.verify:
        res = verify(out_dir)
        ok = all(r["clean"] for r in res)
        for r in res:
            print(f"  [{'OK' if r['clean'] else 'FAIL'}] {r['file']:<40} rows={r['rows']:<8} "
                  f"命中行={r['hit_rows']} 命中样本={r['hit_samples']}")
        print(f"\n复扫结论：{'全部 0 命中 ✅' if ok else '存在命中 ❌'}")
        return 0 if ok else 2

    reports = []
    for name, src in CORPORA.items():
        if not src.exists():
            print(f"  [SKIP] {name}：源文件不存在 {src}")
            continue
        rec = decontaminate(name, src, out_dir, dry_run=args.dry_run)
        reports.append(rec)
        print(f"  {name:<26} {rec['src_rows']:>8} → {rec['kept_rows']:>8} 行  "
              f"剔除 {rec['dropped_rows']:>6} 行 / {rec['dropped_eval_samples']:>5} 个评测样本  "
              f"(丢行率 {rec['drop_rate_rows']*100:.3f}%)")

    consult = None
    if not args.skip_consult:
        print("\n== 问诊问答语料去污染（consultation/med_qa_*.txt）==")
        consult = decontaminate_consult(out_dir, dry_run=args.dry_run)
        for f in consult["files"]:
            print(f"  {f['file']:<22} 保留 {f['kept']:>7}  剔除 {f['dropped']:>6}  脏行 {f['junk']:>4}")
        print(f"  合计：{consult['pairs']:,} 对 → 保留 {consult['kept']:,} / "
              f"剔除 {consult['dropped']:,}（命中测试集的问句）/ 脏行 {consult['junk']:,}")

    summary = {
        "scope": G.scope_desc(),
        "eval_n": G.build_eval_fingerprints()[3],
        "corpora": reports,
        "consult": consult,
        "totals": {
            "src_rows": sum(r["src_rows"] for r in reports),
            "kept_rows": sum(r["kept_rows"] for r in reports),
            "dropped_rows": sum(r["dropped_rows"] for r in reports),
        },
    }
    if not args.dry_run:
        META_DIR.mkdir(parents=True, exist_ok=True)
        (META_DIR / "decontamination_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        v = verify(out_dir)
        summary["verify"] = v
        (META_DIR / "decontamination_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n== 产出复扫（应全部 0 命中）==")
        for r in v:
            print(f"  [{'OK' if r['clean'] else 'FAIL'}] {r['file']:<40} 命中行={r['hit_rows']}")
        print(f"\n合计：{summary['totals']['src_rows']:,} → {summary['totals']['kept_rows']:,} 行"
              f"（剔除 {summary['totals']['dropped_rows']:,}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
