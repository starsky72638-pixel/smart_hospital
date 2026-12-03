# -*- coding: utf-8 -*-
"""微调数据准备入口（门 2 收口）。

流程：原始语料 → 准入守卫（禁用清单断言）→ 宽松口径清洗 → `dataset/triage_clean/<name>_clean.csv`

- 绝对禁用源（`data_all_raw`、全部 `*_test` / `*_data`）**不参与清洗**，守卫直接拒绝；
- 必须清洗源（`label_*_train`）剔除与 E800 评测集三字段任一命中的**行**；
- 产出物含 sha1 与标签分布前后对照，供微调前冻结。

用法：
    python scripts/prepare_finetune_corpus.py --build     # 生成清洗语料
    python scripts/prepare_finetune_corpus.py --matrix    # 打印准入矩阵
    python scripts/prepare_finetune_corpus.py --build --only label_3_train
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune_guard import (  # noqa: E402
    CLEAN_DIR, HARD_FORBIDDEN_NAMES, REQUIRE_CLEAN_NAMES, TRIAGE,
    build_eval_fingerprints, cli_matrix, detect_encoding, join_rule, norm,
)

CLEANABLE = ["label_1_train", "label_1_lite_train", "label_1_verylite_train",
             "label_3_train", "label_3_verylite_train"]


def find_source(name: str) -> Path | None:
    if name in HARD_FORBIDDEN_NAMES:
        raise RuntimeError(f"「{name}」在绝对禁用清单内，不参与清洗。")
    hits = sorted(TRIAGE.rglob(f"{name}.csv"))
    return hits[0] if hits else None


def label_column(header: list[str]) -> str | None:
    for c in header:
        if c.startswith("labels_"):
            return c
    return None


def clean_one(name: str) -> dict:
    src = find_source(name)
    if src is None:
        return {"name": name, "ok": False, "reason": f"未在 {TRIAGE} 下找到 {name}.csv"}
    s_join, s_title, s_desc, n_eval = build_eval_fingerprints()
    enc = detect_encoding(src)
    with open(src, encoding=enc, newline="") as f:
        rows_all = list(csv.reader(f))
    header, body = rows_all[0], rows_all[1:]
    i_t, i_i = header.index("titles"), header.index("infos")
    lc = label_column(header)
    i_l = header.index(lc) if lc else None
    hi = max(i_t, i_i, i_l if i_l is not None else 0)

    before: dict[str, int] = {}
    after: dict[str, int] = {}
    kept: list[list[str]] = []
    dropped = 0
    malformed = 0
    for r in body:
        if len(r) <= hi:
            malformed += 1
            kept.append(r)
            continue
        lab = r[i_l].strip() if i_l is not None else ""
        before[lab] = before.get(lab, 0) + 1
        ti, inf = r[i_t], r[i_i]
        if (s_join.get(norm(join_rule(ti, inf))) or s_title.get(norm(ti))
                or s_desc.get(norm(inf))):
            dropped += 1
            continue
        kept.append(r)
        after[lab] = after.get(lab, 0) + 1

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    out = CLEAN_DIR / f"{name}_clean.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(kept)
    sha = hashlib.sha1(out.read_bytes()).hexdigest()[:12]
    return {
        "name": name, "ok": True, "source": str(src), "encoding": enc,
        "eval_samples": n_eval, "src_rows": len(body), "dropped": dropped,
        "malformed_kept": malformed, "kept_rows": len(kept),
        "output": str(out), "sha1": sha, "before": before, "after": after,
    }


def build(only: str | None = None) -> int:
    names = [only] if only else CLEANABLE
    bad = [n for n in names if n not in REQUIRE_CLEAN_NAMES]
    if bad:
        print(f"拒绝：{bad} 不在「必须清洗」清单内（禁用源不得清洗使用）。")
        return 2
    print("== 微调数据准备：清洗（宽松口径 = E800 三字段任一精确命中）==")
    print(f"清洗产物落点：{CLEAN_DIR}\n")
    results = []
    for n in names:
        try:
            r = clean_one(n)
        except Exception as e:  # noqa: BLE001
            r = {"name": n, "ok": False, "reason": f"{type(e).__name__}: {e}"}
        results.append(r)
        if r["ok"]:
            print(f"[{n}] 源={r['src_rows']} 行（{r['encoding']}）→ 剔除 {r['dropped']} "
                  f"→ 干净 {r['kept_rows']} 行（异常短行保底 {r['malformed_kept']}）")
            print(f"    产物={r['output']}  sha1={r['sha1']}")
            print(f"    标签分布 前→后：{json.dumps(r['before'], ensure_ascii=False)}")
            print(f"                    {json.dumps(r['after'], ensure_ascii=False)}")
        else:
            print(f"[{n}] 失败：{r['reason']}")
        print("")
    summary = CLEAN_DIR / "_clean_summary.json"
    summary.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"清洗摘要已落盘：{summary}")
    return 0 if all(r["ok"] for r in results) else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="微调数据准备入口（门 2）")
    ap.add_argument("--build", action="store_true", help="生成清洗后语料")
    ap.add_argument("--matrix", action="store_true", help="打印准入矩阵")
    ap.add_argument("--only", help="仅处理某一个语料名")
    args = ap.parse_args(argv)
    if args.matrix:
        cli_matrix()
        return 0
    if args.build:
        return build(args.only)
    ap.print_help()
    return 3


if __name__ == "__main__":
    sys.exit(main())
