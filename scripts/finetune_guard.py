# -*- coding: utf-8 -*-
"""微调语料准入守卫（门 2 收口 · 代码级断言）。

背景（门 2 裁决，2026-09-23；**P0 修正** 同日）：
- `dataset/data_all_raw.csv`（未切分原始池）与全部 `*_test.csv` / `*_data.csv`
  （合并池，含评测行）——**绝对禁用**；
- **P0 修正**：本模块原先只用 800 条基准集建指纹，**漏检了完整 14,174 条测试集的污染**。
  实测（`_ft_redline.py`）：`label_3_train_clean` 对完整测试集重叠 **5,155 行 / 4,847 样本 = 34.20%**，
  而旧口径下只有 262 行 / 241 样本 —— **污染被低估约 19 倍**。
  现默认口径改为 `full_test`（完整 14,174 条，E800 已实测为其子集）。
- 各训练语料与评测集的重叠（`full_test` 口径，样本级）：`label_3_train` 4,847 / 14,174 = 34.20%、
  `label_3_verylite_train` 825 = 5.82%、`label_1_train` 518 = 3.65%、
  `label_1_lite_train` 10 = 0.07%、`label_1_verylite_train` 9 = 0.06% → **全部必须清洗**。
  > 对账依据：`_ft_redline.py`、`_reconcile_g3.py`（本工作区）。
- 任何语料一旦与评测集发生文本命中，即拒绝（无论命中 1 行还是 5,155 行）。

口径：归一化 = NFKC + lower + 仅保留字母与数字；命中 = 样本级 `title` / `patient_desc` /
`title。desc`（joined）三字段**任一**精确命中（安全性优先的保守超集）。
指纹范围由环境变量 `FT_GUARD_SCOPE` 控制：`full_test`（默认）| `eval800`（旧口径，仅存档用）。

用法：
    # 1) 校验单个语料（CLI）
    python scripts/finetune_guard.py --check <corpus.csv> [--name <logical_name>]
    python scripts/finetune_guard.py --matrix          # 打印当前语料准入矩阵
    python scripts/finetune_guard.py --selftest        # 断言自检（正例放行 / 反例拒绝）

    # 2) 在训练入口**第一行**调用（训练脚本 import）
    from finetune_guard import assert_finetune_corpus
    assert_finetune_corpus(["/path/a_clean.csv", "/path/b_clean.csv"])

退出码：0 = 全部允许；2 = 存在被拒绝语料；3 = 用法/环境错误。
依赖：仅标准库（可在无网络离线机器上运行）。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import unicodedata
from pathlib import Path

# --- 路径（可用环境变量覆盖，便于拷到离线训练机）---
ROOT = Path(os.environ.get("SMART_HOSPITAL_ROOT", r"C:\Users\lenovo\PycharmProjects\smart_hospital"))
LCM = Path(os.environ.get("LCMDC_DIR", str(ROOT / "data" / "evaluation" / "lcmdc")))
TRIAGE = LCM / "dataset" / "triage"
DATASET = LCM / "dataset"
CLEAN_DIR = TRIAGE.parent / "triage_clean"          # 旧清洗落点（仅对 E800 清洗，已证不足）
#: **P0 修正后的规范落点**：按完整 14,174 条去污染的产物（`scripts/decontaminate.py` 产出）。
FT_TEXT = ROOT / "backend" / "app" / "fine_tuning" / "data" / "text"
EVAL_IDS = LCM / "eval_800_fixed_sample_ids.csv"
TESTDATA = LCM / "testdata" / "lcmdc_4specialty_test.csv"

#: 指纹口径范围（**P0 修正，2026-09-23**）：
#:   "full_test"（默认，推荐）—— 用**完整 14,174 条** LCMDC 测试集建指纹。
#:   "eval800"   —— 仅用 800 条基准集建指纹（**旧口径，实测严重漏检**）：
#:                  `label_3_train_clean` 对完整测试集重叠 5,155 行 / 4,847 样本 = 34.20%，
#:                  而该旧口径下仅 262 行 / 241 样本 —— 差 19 倍的污染被漏掉。
#: 注：E800 ⊆ 完整测试集（已实测：E800 − 测试集 = 0 条），故 full_test 是安全超集。
GUARD_SCOPE = os.environ.get("FT_GUARD_SCOPE", "full_test")


def scope_desc() -> str:
    return ("完整 LCMDC 测试集 14,174 条" if GUARD_SCOPE != "eval800"
            else "E800 基准集 800 条（旧口径，已证漏检）")

# --- 准入清单（唯一事实来源）---
#: 绝对禁用：未切分原始池 + 全部测试集 / 合并池（含评测行）
HARD_FORBIDDEN_NAMES = {
    "data_all_raw",
    "label_1_test", "label_1_data",
    "label_1_lite_test", "label_1_lite_data",
    "label_1_verylite_test", "label_1_verylite_data",
    "label_3_test", "label_3_data",
    "label_3_verylite_test", "label_3_verylite_data",
}
#: 必须清洗后（且扫描零命中）才可使用
REQUIRE_CLEAN_NAMES = {
    "label_1_train", "label_1_lite_train", "label_1_verylite_train",
    "label_3_train", "label_3_verylite_train",
}

_KEEP = ("L", "N")


class GuardError(RuntimeError):
    """语料未通过准入断言时抛出。"""


def norm(t: str) -> str:
    """NFKC 归一化 + 小写 + 仅保留字母/数字（与门 2 审计口径一致）。"""
    if not t:
        return ""
    t = unicodedata.normalize("NFKC", t).lower()
    return "".join(c for c in t if unicodedata.category(c)[0] in _KEEP)


def join_rule(title: str, desc: str) -> str:
    """复现评测侧 user_text 拼接规则。"""
    title = (title or "").strip()
    desc = (desc or "").strip()
    return f"{title}。{desc}" if (title and title not in desc) else desc


def detect_encoding(path: Path) -> str:
    for enc in ("utf-8-sig", "gb18030"):
        try:
            with open(path, encoding=enc, newline="") as f:
                f.read(8192)
            return enc
        except UnicodeDecodeError:
            continue
    return "gb18030"


_FP_CACHE: tuple[dict, dict, dict, int] | None = None


def build_eval_fingerprints() -> tuple[dict, dict, dict, int]:
    """读评测集文本，返回 (joined, title, desc) 三张归一化指纹表与样本数（进程内缓存）。

    口径由 `GUARD_SCOPE` 决定：`full_test`（完整 14,174，默认）或 `eval800`（旧口径）。
    """
    global _FP_CACHE
    if _FP_CACHE is not None:
        return _FP_CACHE
    if not TESTDATA.exists():
        raise GuardError(f"缺少评测集文本：{TESTDATA}")
    want: set[str] | None = None
    if GUARD_SCOPE == "eval800":
        if not EVAL_IDS.exists():
            raise GuardError(f"缺少 E800 样本清单：{EVAL_IDS}")
        ids: list[str] = []
        with open(EVAL_IDS, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                ids.append(str(r["sample_id"]).strip())
        want = set(dict.fromkeys(ids))
    s_join, s_title, s_desc = {}, {}, {}
    n = 0
    with open(TESTDATA, encoding=detect_encoding(TESTDATA), newline="") as f:
        for r in csv.DictReader(f):
            sid = str(r["sample_id"]).strip()
            if want is not None and sid not in want:
                continue
            n += 1
            ti = (r.get("title") or "").strip()
            de = (r.get("patient_desc") or "").strip()
            s_join[norm(join_rule(ti, de))] = sid
            s_title[norm(ti)] = sid
            s_desc[norm(de)] = sid
    _FP_CACHE = (s_join, s_title, s_desc, n)
    return _FP_CACHE


def scan_corpus(path: Path, max_hits: int = 50) -> dict:
    """逐行扫描语料，返回与 E800 的命中情况（宽松口径：三字段任一命中）。"""
    s_join, s_title, s_desc, _ = build_eval_fingerprints()
    enc = detect_encoding(path)
    rows = hit_rows = 0
    hits: list[dict] = []
    hit_sids: set[str] = set()
    with open(path, encoding=enc, newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames or []
        if "titles" not in fields or "infos" not in fields:
            raise GuardError(
                f"语料缺少 titles/infos 列（实际列：{fields[:8]}…）：{path}")
        for i, r in enumerate(rd):
            rows += 1
            ti = (r.get("titles") or "").strip()
            inf = (r.get("infos") or "").strip()
            fields_norm = {"joined": norm(join_rule(ti, inf)),
                           "titles": norm(ti),
                           "infos": norm(inf)}
            # 3×3 交叉比对：语料任一字段命中评测集任一指纹表即判泄漏。
            # 只比同名字段会漏掉「语料 infos == 评测集 title+desc 拼接」这类样本
            # （实测 label_1_train row 118711 / label_3_train row 113007，评测样本 4597）。
            sid = on = None
            for col, nv in fields_norm.items():
                if not nv:
                    continue
                sid = s_join.get(nv) or s_title.get(nv) or s_desc.get(nv)
                if sid:
                    on = col
                    break
            if not sid:
                continue
            hit_rows += 1
            hit_sids.add(sid)
            if len(hits) < max_hits:
                hits.append({"row": i, "eval_sample_id": sid, "on": on or ""})
    return {
        "path": str(path),
        "encoding": enc,
        "rows": rows,
        "hit_rows": hit_rows,
        "hit_samples": len(hit_sids),
        "hits": hits,
    }


def logical_name(path: Path) -> str:
    stem = path.stem
    return stem[:-6] if stem.endswith("_clean") else stem


def check_corpus(path: Path, name: str | None = None) -> dict:
    """综合判定单个语料是否允许用于微调。返回 dict(ok, reasons, name, ...)。"""
    path = Path(path)
    nm = name or logical_name(path)
    reasons: list[str] = []
    if not path.exists():
        return {"ok": False, "name": nm, "path": str(path),
                "reasons": [f"文件不存在：{path}"], "hits": [], "hit_rows": None}
    if nm in HARD_FORBIDDEN_NAMES:
        reasons.append(f"「{nm}」在绝对禁用清单内（未切分原始池 / 含评测行的测试集或合并池）")
    in_clean_dir = path.parent.name == CLEAN_DIR.name
    if nm in REQUIRE_CLEAN_NAMES and not in_clean_dir:
        reasons.append(f"「{nm}」与评测集存在文本重叠，必须去污染后使用"
                       f"（去污染产物需落在 {FT_TEXT.as_posix()}/*.decon.csv）")
    try:
        sc = scan_corpus(path)
    except GuardError as e:
        reasons.append(f"扫描失败（{e}）")
        return {"ok": False, "name": nm, "path": str(path), "reasons": reasons,
                "hits": [], "hit_rows": None, "hit_samples": None, "rows": None,
                "in_clean_dir": in_clean_dir}
    if sc["hit_rows"]:
        reasons.append(f"与评测集（{scope_desc()}）命中 {sc['hit_rows']} 行"
                       f"（涉及 {sc['hit_samples']} 个评测样本），构成语料泄漏")
    return {"ok": not reasons, "name": nm, "path": str(path), "reasons": reasons,
            "hits": sc["hits"], "hit_rows": sc["hit_rows"], "hit_samples": sc["hit_samples"],
            "rows": sc["rows"], "in_clean_dir": in_clean_dir}


def assert_finetune_corpus(paths) -> list[dict]:
    """训练入口断言：全部通过则返回报告；任一不合规立即抛 GuardError。"""
    reports = [check_corpus(Path(p)) for p in paths]
    bad = [r for r in reports if not r["ok"]]
    if bad:
        msg = ["微调语料准入断言失败（门 2）："]
        for r in bad:
            msg.append(f"  ✗ {r['name']}  ({r['path']})")
            msg.extend(f"      - {x}" for x in r["reasons"])
        msg.append("拒绝启动训练。请改用按**完整测试集**去污染且扫描零命中的语料："
                   f"{FT_TEXT}/*.decon.csv（由 scripts/decontaminate.py 产出）。")
        raise GuardError("\n".join(msg))
    return reports


def cli_matrix() -> None:
    """打印当前语料准入矩阵（对 triage/、triage_clean/ 与去污染产物目录全量扫描）。"""
    print("== 微调语料准入矩阵（门 2 断言）==")
    print(f"指纹口径：{scope_desc()}   [FT_GUARD_SCOPE={GUARD_SCOPE}]")
    print(f"指纹源  ：{TESTDATA}")
    print(f"旧清洗落点：{CLEAN_DIR}")
    print(f"规范落点  ：{FT_TEXT}（按完整 14,174 去污染后的产物）")
    print("")
    for d in (TRIAGE, CLEAN_DIR, FT_TEXT):
        if not d.exists():
            print(f"[{d}] 不存在，跳过")
            continue
        print(f"[{d}]")
        for p in sorted(d.rglob("*.csv")):
            r = check_corpus(p)
            flag = "允许" if r["ok"] else "拒绝"
            print(f"  {flag}  {p.name:<38} rows={r['rows']:<8} "
                  f"命中行={r['hit_rows']}  原因={'; '.join(r['reasons']) or '-'}")
        print("")


def cli_selftest() -> int:
    """断言自检：正例须放行、反例须拒绝。

    同时检验两类错误：假阳性（合规语料被误拒）与假阴性（违规语料被漏放）。
    """
    cases = [
        ("正例·按完整 14,174 去污染后的语料（应放行）",
         FT_TEXT / "label_1_train.decon.csv", True),
        ("正例·按完整 14,174 去污染后的语料·lite（应放行）",
         FT_TEXT / "label_1_lite_train.decon.csv", True),
        ("反例·旧 triage_clean 产物（仅对 E800 清洗，对 14,174 仍重叠，应拒绝）",
         CLEAN_DIR / "label_1_train_clean.csv", False),
        ("反例·评测集（绝对禁用）", TRIAGE / "label_1_cls_data" / "label_1_test.csv", False),
        ("反例·未切分原始池（绝对禁用）", DATASET / "data_all_raw.csv", False),
        ("反例·未清洗训练集（必须清洗）", TRIAGE / "label_3_cls_data" / "label_3_train.csv", False),
    ]
    print("== 训练入口断言自检（finetune_guard --selftest）==")
    fails: list[str] = []
    for label, path, expect_ok in cases:
        if not Path(path).exists():
            print(f"  [SKIP] {label}：文件不存在 {path}")
            continue
        try:
            assert_finetune_corpus([path])
            got_ok = True
        except GuardError:
            got_ok = False
        good = got_ok == expect_ok
        if not good:
            fails.append(label)
        print(f"  [{'PASS' if good else 'FAIL'}] {label}："
              f"期望「{'放行' if expect_ok else '拒绝'}」，实际「{'放行' if got_ok else '拒绝'}」")
    if fails:
        print(f"自检失败项：{fails}")
        return 2
    print("自检结果：全部通过（正例放行、反例拒绝，无假阳性 / 假阴性）")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="微调语料准入守卫（门 2 代码级断言）")
    ap.add_argument("--check", metavar="CSV", help="校验单个语料文件")
    ap.add_argument("--name", help="逻辑语料名（默认取文件名）")
    ap.add_argument("--matrix", action="store_true", help="打印全量准入矩阵")
    ap.add_argument("--selftest", action="store_true", help="断言自检（正例/反例）")
    args = ap.parse_args(argv)

    if args.selftest:
        return cli_selftest()
    if args.matrix:
        cli_matrix()
        return 0
    if not args.check:
        ap.print_help()
        return 3

    r = check_corpus(Path(args.check), args.name)
    print(f"语料：{r['name']}  ({r['path']})")
    print(f"行数：{r.get('rows')}  命中行：{r.get('hit_rows')}  命中评测样本：{r.get('hit_samples')}")
    if r["ok"]:
        print("判定：允许用于微调 ✅")
        return 0
    print("判定：拒绝 ❌")
    for x in r["reasons"]:
        print(f"  - {x}")
    for h in r["hits"][:10]:
        print(f"  命中样例：row#{h['row']} → E800 id={h['eval_sample_id']} [{h['on']}]")
    return 2


if __name__ == "__main__":
    sys.exit(main())
