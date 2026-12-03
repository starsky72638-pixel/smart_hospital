# -*- coding: utf-8 -*-
"""8088 三路对比数据（无RAG / 纯向量检索 / 混合检索）的完整性与溯源核验。

背景
----
8088（`backend/app/modle_recognition/ability_main.py`）页面的全部量化数据来自
一个文件：

    data/evaluation/lcmdc/rag_model_compare_result.json

该文件按 `scripts/build_rag_compare_result.py` 的契约，由两类实验产物合并而成：

    实验 B（模型侧三路，每路 200 条）：
        data/evaluation/lcmdc/rag_compare_out/eval_model_rag_result.json
        data/evaluation/lcmdc/rag_compare_out/eval_model_rag_detail_{off,vector,hybrid}.csv
    实验 A（纯检索侧两路，800 条）：
        data/evaluation/lcmdc/rag_compare_out/eval_rag_channels_detail.csv

本脚本**不生产也不修改任何数据**，只做「独立重算 + 交叉核对 + 溯源留痕」：

    1) 从实验 B 的三个明细 CSV **独立重算** 模型三路全部指标，
       与 eval_model_rag_result.json 逐字段比对（不信任汇总 JSON）。
    2) 从实验 A 明细 CSV 独立重算 纯检索两路命中率，
       与最终 rag_model_compare_result.json 的 retrieval_compare 比对。
    3) 校验抽样链：200 ⊂ 800 ⊂ 测试集(14174)，且每专科配比与金标一致。
    4) 复刻 8088 页面 JS 读取的**每一个字段路径**并断言存在，
       等价于「数据层可完整渲染」——比截图更严格。
    5) 扫描目录内是否存在**已被取代**的同型结果文件（旧跑），
       如有则显式列出其与当前值的差异，避免被误引。
    6) 输出溯源清单 rag_compare_out/rag_compare_provenance.json
       （每个来源文件的大小 / mtime / sha256 + 核验结论）。

退出码
------
    0 = 全部通过
    4 = 存在不一致（缺字段 / 数值不符 / 溯源断裂），**不可用于交付**

用法
----
    python scripts/audit_rag_compare_artifacts.py
    python scripts/audit_rag_compare_artifacts.py --no-write-provenance
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# 路径与常量
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "evaluation" / "lcmdc"
OUT_DIR = DATA_DIR / "rag_compare_out"

RESULT_JSON = DATA_DIR / "rag_model_compare_result.json"          # 8088 读取的文件
MODEL_JSON = OUT_DIR / "eval_model_rag_result.json"               # 实验 B 汇总
RETRIEVAL_CSV = OUT_DIR / "eval_rag_channels_detail.csv"          # 实验 A 明细
MODEL_DETAIL_CSV = {                                              # 实验 B 明细
    m: OUT_DIR / f"eval_model_rag_detail_{m}.csv" for m in ("off", "vector", "hybrid")
}
IDS_800 = DATA_DIR / "eval_800_fixed_sample_ids.csv"
IDS_200 = DATA_DIR / "eval_rag_compare_200_ids.csv"
TEST_CSV = DATA_DIR / "testdata" / "lcmdc_4specialty_test.csv"

SPECIALTIES = ["眼科", "耳鼻喉科", "骨科", "皮肤科"]
MODES = ["off", "vector", "hybrid"]
EMPTY = "__EMPTY__"

N_TEST = 14174          # 官方 test 子集
N_FIXED_800 = 800       # 纯检索固定集
N_MODEL = 200           # 模型三路每路
PER_CLASS_800 = 200
PER_CLASS_MODEL = 50

# 实验 A 明细里 CSV 只保留 2 位小数，时长类指标容差取 5e-3
TIME_TOL = 5e-3

failures: list[str] = []
warnings: list[str] = []


def ok(cond: bool, msg: str) -> bool:
    """断言；不通过则记入 failures 并返回 False。"""
    if cond:
        print(f"  [OK]   {msg}")
    else:
        print(f"  [FAIL] {msg}")
        failures.append(msg)
    return cond


def warn(msg: str) -> None:
    print(f"  [WARN] {msg}")
    warnings.append(msg)


def sha256_file(p: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_meta(p: Path) -> dict:
    st = p.stat()
    return {
        "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "bytes": st.st_size,
        "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        "sha256": sha256_file(p),
    }


def read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)


# --------------------------------------------------------------------------
# 指标重算（与 scripts/eval_model_rag_compare.py 同口径，独立实现）
# --------------------------------------------------------------------------
def metrics_from_details(df: pd.DataFrame) -> dict:
    """从逐条明细重算 accuracy / macro_* / empty_* / per_class / confusion。

    口径：单标签 top-1 判定（predicted_label = 模型有序列表第 1 名），
    空预测记为 __EMPTY__ 且算错；Macro-* 为 4 专科算术平均。
    """
    n = len(df)
    tl = df["true_label"].tolist()
    pl = df["predicted_label"].tolist()
    empt = df["is_empty"].astype(int).tolist()
    lat = df["latency_s"].astype(float).tolist()

    per_class, confusion = {}, {}
    for c in SPECIALTIES:
        idx = [i for i, t in enumerate(tl) if t == c]
        sup = len(idx)
        cor = sum(1 for i in idx if pl[i] == c)
        emp = sum(1 for i in idx if empt[i])
        predicted_as_c = [i for i, p in enumerate(pl) if p == c]
        prec = (sum(1 for i in predicted_as_c if tl[i] == c) / len(predicted_as_c)) if predicted_as_c else 0.0
        rec = cor / sup if sup else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[c] = {"support": sup, "correct": cor, "precision": prec,
                        "recall": rec, "f1": f1, "empty": emp}
        row = {k: sum(1 for i in idx if pl[i] == k) for k in SPECIALTIES}
        row[EMPTY] = emp
        confusion[c] = row

    return {
        "n": n,
        "total": n,
        "accuracy": sum(1 for t, p in zip(tl, pl) if t == p) / n,
        "macro_f1": sum(per_class[c]["f1"] for c in SPECIALTIES) / len(SPECIALTIES),
        "macro_p": sum(per_class[c]["precision"] for c in SPECIALTIES) / len(SPECIALTIES),
        "macro_r": sum(per_class[c]["recall"] for c in SPECIALTIES) / len(SPECIALTIES),
        "empty_count": sum(empt),
        "empty_rate": sum(empt) / n,
        "avg_time": statistics.fmean(lat),
        "per_class": per_class,
        "confusion": confusion,
    }


def retrieval_metrics(df: pd.DataFrame) -> dict:
    """从实验 A 明细重算纯检索两路命中率（含每专科 recall）。"""
    n = len(df)
    tl = df["true_label"].astype(str).tolist()

    def per_class(preds: list[str]) -> dict:
        out = {}
        for nm in SPECIALTIES:
            sup = sum(1 for t in tl if t == nm)
            cor = sum(1 for t, p in zip(tl, preds) if t == nm and p == nm)
            out[nm] = {"support": sup, "correct": cor,
                       "recall": cor / sup if sup else 0.0}
        return out

    return {
        "n": n,
        "vector": {"accuracy": sum(df["vector_correct"].astype(int)) / n,
                   "per_class": per_class(df["vector_pred"].astype(str).tolist())},
        "hybrid": {"accuracy": sum(df["hybrid_correct"].astype(int)) / n,
                   "per_class": per_class(df["hybrid_pred"].astype(str).tolist())},
    }


# --------------------------------------------------------------------------
# 各项核验
# --------------------------------------------------------------------------
def check_inputs() -> None:
    print("\n[1] 输入文件存在性")
    need = [RESULT_JSON, MODEL_JSON, RETRIEVAL_CSV, IDS_800, IDS_200, TEST_CSV,
            *MODEL_DETAIL_CSV.values()]
    for p in need:
        ok(p.exists(), f"{p.relative_to(PROJECT_ROOT)} 存在")


def check_model_three_way() -> dict:
    print("\n[2] 实验 B：模型三路（无RAG / 向量 / 混合）独立重算 vs 汇总 JSON")
    summary = json.loads(MODEL_JSON.read_text(encoding="utf-8"))["model_compare"]
    result = json.loads(RESULT_JSON.read_text(encoding="utf-8"))["model_compare"]
    recomputed = {}

    for m in MODES:
        df = read_csv(MODEL_DETAIL_CSV[m])
        r = metrics_from_details(df)
        recomputed[m] = r
        print(f"  -- 通道 {m}：明细 {len(df)} 条 --")
        ok(len(df) == N_MODEL, f"[{m}] 明细行数 == {N_MODEL}（实际 {len(df)}）")

        # 与实验 B 汇总 JSON 对账
        for key in ("accuracy", "macro_f1", "macro_p", "macro_r", "empty_rate", "empty_count"):
            ok(abs(r[key] - summary[m][key]) < 1e-9,
               f"[{m}] {key}: 重算 {r[key]:.6f} == 汇总 {summary[m][key]:.6f}")
        ok(abs(r["avg_time"] - summary[m]["avg_time"]) < TIME_TOL,
           f"[{m}] avg_time: 重算 {r['avg_time']:.4f}s ≈ 汇总 {summary[m]['avg_time']:.4f}s（CSV 2 位小数容差）")
        ok(r["per_class"] == summary[m]["per_class"], f"[{m}] per_class 与汇总逐字段一致")
        ok(r["confusion"] == summary[m]["confusion"], f"[{m}] confusion 与汇总完全一致")

        # 与 8088 最终文件对账（页面真正读取的那份）
        for key in ("accuracy", "macro_f1", "macro_p", "macro_r", "empty_rate", "empty_count"):
            ok(abs(r[key] - result[m][key]) < 1e-9,
               f"[{m}] {key}: 重算 == 8088 结果文件")
        ok(r["per_class"] == result[m]["per_class"], f"[{m}] per_class == 8088 结果文件")
        ok(r["confusion"] == result[m]["confusion"], f"[{m}] confusion == 8088 结果文件")
    return recomputed


def check_retrieval() -> dict:
    print("\n[3] 实验 A：纯检索（vector / hybrid）独立重算 vs 8088 结果文件")
    result = json.loads(RESULT_JSON.read_text(encoding="utf-8"))["retrieval_compare"]
    df = read_csv(RETRIEVAL_CSV)
    r = retrieval_metrics(df)

    ok(len(df) == N_FIXED_800, f"检索明细行数 == {N_FIXED_800}（实际 {len(df)}）")
    ok(r["n"] == result["n"], f"retrieval.n: 重算 {r['n']} == 结果文件 {result['n']}")
    for k in ("vector", "hybrid"):
        ok(abs(r[k]["accuracy"] - result[k]["accuracy"]) < 1e-12,
           f"[{k}] accuracy: 重算 {r[k]['accuracy']:.5f} == 结果文件 {result[k]['accuracy']:.5f}")
        ok(r[k]["per_class"] == result[k]["per_class"],
           f"[{k}] per_class（每专科 support/correct/recall）== 结果文件")
        for c in SPECIALTIES:
            ok(r[k]["per_class"][c]["support"] == PER_CLASS_800,
               f"[{k}] 专科 {c} support == {PER_CLASS_800}")
    return r


def check_sample_chain() -> None:
    print("\n[4] 抽样链：200 ⊂ 800 ⊂ 测试集，配比与金标一致")
    ids800_df = read_csv(IDS_800)
    ids200_df = read_csv(IDS_200)
    test_df = read_csv(TEST_CSV)

    ok(len(test_df) == N_TEST, f"测试集行数 == {N_TEST}（实际 {len(test_df)}）")
    ok(len(ids800_df) == N_FIXED_800, f"800 固定集行数 == {N_FIXED_800}")
    ok(len(ids200_df) == N_MODEL, f"200 抽样行数 == {N_MODEL}")

    s800 = set(ids800_df["sample_id"])
    s200 = set(ids200_df["sample_id"])
    ok(len(s800) == len(ids800_df), "800 固定集 sample_id 唯一")
    ok(len(s200) == len(ids200_df), "200 抽样 sample_id 唯一")
    ok(s200 <= s800, "200 抽样是 800 固定集的子集")

    test_ids = set(test_df["sample_id"])
    ok(s800 <= test_ids, f"800 固定集全部来自测试集（未命中 {len(s800 - test_ids)} 条）")

    ok(dict(Counter(ids800_df["label"])) == {c: PER_CLASS_800 for c in SPECIALTIES},
       "800 固定集每专科 200 条")
    ok(dict(Counter(ids200_df["label"])) == {c: PER_CLASS_MODEL for c in SPECIALTIES},
       "200 抽样每专科 50 条")

    # 明细里的金标必须与 id 文件的标注一致
    lbl800 = dict(zip(ids800_df["sample_id"], ids800_df["label"]))
    lbl200 = dict(zip(ids200_df["sample_id"], ids200_df["label"]))
    d_ret = read_csv(RETRIEVAL_CSV)
    ok(all(lbl800.get(i) == t for i, t in zip(d_ret["sample_id"], d_ret["true_label"])),
       "实验 A 明细：逐 id 金标与 800 固定集一致")
    ok(set(d_ret["sample_id"]) == s800, "实验 A 明细：id 集合 == 800 固定集")
    for m in MODES:
        d = read_csv(MODEL_DETAIL_CSV[m])
        ok(set(d["sample_id"]) == s200, f"实验 B[{m}] 明细：id 集合 == 200 抽样")
        ok(all(lbl200.get(i) == t for i, t in zip(d["sample_id"], d["true_label"])),
           f"实验 B[{m}] 明细：逐 id 金标与 200 抽样一致")

    # 文本同源：明细 title 应等于测试集同 id 的 title
    title_of = dict(zip(test_df["sample_id"], test_df["title"]))
    bad = sum(1 for i, t in zip(d_ret["sample_id"], d_ret["title"]) if title_of.get(i) != t)
    ok(bad == 0, f"实验 A 明细：逐 id title 与测试集同源（不一致 {bad} 条）")


def check_page_binding() -> None:
    """复刻 8088 页面 JS 读取的全部字段路径并断言存在。

    等价于"数据层可完整渲染"——比截图更严格：页面缺字段只会静默画空图，
    这里直接判失败。
    """
    print("\n[5] 页面字段绑定（复刻 ability_map._build_html 的 JS 取值路径）")
    data = json.loads(RESULT_JSON.read_text(encoding="utf-8"))

    ok(data.get("evaluation_kind") == "rag_model_compare",
       f"evaluation_kind == 'rag_model_compare'（实际 {data.get('evaluation_kind')!r}）")

    mc = data.get("model_compare", {})
    ok(all(m in mc for m in MODES), f"model_compare 含全部三路 {MODES}")

    for m in MODES:
        for k in ("accuracy", "macro_f1", "macro_p", "macro_r", "empty_rate", "empty_count", "avg_time"):
            ok(isinstance(mc[m].get(k), (int, float)), f"model_compare[{m}].{k} 为数值")
        for c in SPECIALTIES:
            pc = (mc[m].get("per_class") or {}).get(c) or {}
            ok(isinstance(pc.get("recall"), (int, float)), f"model_compare[{m}].per_class[{c}].recall 存在")
            ok(isinstance(pc.get("f1"), (int, float)), f"model_compare[{m}].per_class[{c}].f1 存在")
        conf = mc[m].get("confusion") or {}
        for tr in SPECIALTIES:
            row = conf.get(tr) or {}
            ok(all(isinstance(row.get(pc), int) for pc in SPECIALTIES),
               f"model_compare[{m}].confusion[{tr}] 四列齐备")
            ok(isinstance(row.get(EMPTY), int), f"model_compare[{m}].confusion[{tr}].{EMPTY} 存在")

    rc = data.get("retrieval_compare", {})
    ok(isinstance(rc.get("n"), int), "retrieval_compare.n 为整数")
    for k in ("vector", "hybrid"):
        ok(isinstance((rc.get(k) or {}).get("accuracy"), (int, float)),
           f"retrieval_compare.{k}.accuracy 存在")
        for c in SPECIALTIES:
            pc = (rc[k].get("per_class") or {}).get(c) or {}
            ok(isinstance(pc.get("recall"), (int, float)),
               f"retrieval_compare.{k}.per_class[{c}].recall 存在")

    ds = data.get("dataset", {})
    ok(bool(ds.get("name")), f"dataset.name 存在（{ds.get('name')!r}）")
    ok(isinstance(ds.get("total_samples"), int), "dataset.total_samples 为整数")
    if ds.get("model_per_mode_n") is None:
        warn("dataset.model_per_mode_n 缺失：页面副标题会回退到 mc.off.total / 200，"
             "显示值仍正确，但建议在 dataset 中显式写入 200 以便溯源")
    ok(ds.get("specialties") == SPECIALTIES, f"dataset.specialties == {SPECIALTIES}")


def scan_superseded() -> list[dict]:
    """扫描目录内其它同型结果文件（旧跑），列出与当前值的差异。"""
    print("\n[6] 旧跑扫描（同型结果文件，避免误引）")
    current = json.loads(RESULT_JSON.read_text(encoding="utf-8"))
    found = []
    # 注意：旧产物未必以 .json 结尾（例如 .archive/*.json.stale-YYYY-MM-DD.bak），
    # 因此不能只 rglob("*.json")，否则会漏掉被取代的结果文件。
    for p in DATA_DIR.rglob("*"):
        if not p.is_file() or p == RESULT_JSON:
            continue
        if p.stat().st_size > 5 * 1024 * 1024:      # 明细 CSV 等大文件直接跳过
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "model_compare" not in d:
            continue
        diff = {}
        for m in MODES:
            a = (d["model_compare"].get(m) or {}).get("accuracy")
            b = (current["model_compare"].get(m) or {}).get("accuracy")
            if a != b:
                diff[m] = {"该文件": a, "当前生效": b}
        found.append({"file": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                      "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                      "model_accuracy_differs": diff})
    for f in found:
        mark = "已被取代（数值不同）" if f["model_accuracy_differs"] else "数值与当前一致"
        print(f"  - {f['file']}  [{f['mtime']}]  -> {mark}")
        for m, dv in f["model_accuracy_differs"].items():
            print(f"      {m}: {dv['该文件']} vs 当前 {dv['当前生效']}")
    if not found:
        print("  （无其它同型结果文件）")
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description="核验 8088 三路对比数据的完整性与溯源")
    ap.add_argument("--no-write-provenance", action="store_true",
                    help="不写出 rag_compare_provenance.json")
    args = ap.parse_args()

    print("=" * 86)
    print("8088 三路对比（无RAG / 纯向量检索 / 混合检索）数据核验")
    print(f"结果文件：{RESULT_JSON.relative_to(PROJECT_ROOT)}")
    print("=" * 86)

    check_inputs()
    if failures:
        print("\n输入缺失，终止。")
        return 4

    check_model_three_way()
    check_retrieval()
    check_sample_chain()
    check_page_binding()
    superseded = scan_superseded()

    verdict = "PASS" if not failures else "FAIL"
    print("\n" + "=" * 86)
    print(f"结论：{verdict} | 失败项 {len(failures)} | 提示项 {len(warnings)}")
    for f in failures:
        print(f"  [FAIL] {f}")
    for w in warnings:
        print(f"  [WARN] {w}")
    print("=" * 86)

    if not args.no_write_provenance:
        current = json.loads(RESULT_JSON.read_text(encoding="utf-8"))
        prov = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "generator": "scripts/audit_rag_compare_artifacts.py",
            "verdict": verdict,
            "failures": failures,
            "warnings": warnings,
            "page_consumer": "backend/app/modle_recognition/ability_main.py (8088) "
                             "-> contact.evaluate_rag_compare -> ability_map",
            "result_file": file_meta(RESULT_JSON),
            "sources": {
                "model_three_way_summary": file_meta(MODEL_JSON),
                "model_three_way_details": {m: file_meta(p) for m, p in MODEL_DETAIL_CSV.items()},
                "retrieval_800_detail": file_meta(RETRIEVAL_CSV),
                "ids_800": file_meta(IDS_800),
                "ids_200": file_meta(IDS_200),
                "test_set": file_meta(TEST_CSV),
            },
            "numbers_in_effect": {
                "model_compare": {m: {"accuracy": current["model_compare"][m]["accuracy"],
                                      "macro_f1": current["model_compare"][m]["macro_f1"],
                                      "empty_count": current["model_compare"][m]["empty_count"],
                                      "avg_time": current["model_compare"][m]["avg_time"]}
                                  for m in MODES},
                "retrieval_compare": {"n": current["retrieval_compare"]["n"],
                                      "vector": current["retrieval_compare"]["vector"]["accuracy"],
                                      "hybrid": current["retrieval_compare"]["hybrid"]["accuracy"]},
            },
            "superseded_artifacts": superseded,
            "checks": [
                "模型三路：由 detail_{off,vector,hybrid}.csv 独立重算，与汇总 JSON 及 8088 结果文件逐字段一致",
                "纯检索：由 eval_rag_channels_detail.csv 独立重算，与 8088 结果文件逐字段一致",
                "抽样链：200 ⊂ 800 ⊂ 测试集(14174)，每专科 50/200，逐 id 金标与 title 同源",
                "页面绑定：复刻 ability_map JS 的全部取值路径，无缺字段",
            ],
        }
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        prov_path = OUT_DIR / "rag_compare_provenance.json"
        prov_path.write_text(json.dumps(prov, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n溯源清单已写出：{prov_path.relative_to(PROJECT_ROOT)}")

    return 0 if not failures else 4


if __name__ == "__main__":
    sys.exit(main())
