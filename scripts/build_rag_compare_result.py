# -*- coding: utf-8 -*-
"""合并实验 A + 实验 B 的量化结果，生成 8088 页面读取的标准结果 JSON。

数据来源（都在项目内 data/evaluation/lcmdc/rag_compare_out/）：
    - 实验 A（纯检索通道对比，800 条，无模型）：
        eval_rag_channels_detail.csv  字段 true_label / vector_pred / hybrid_pred
                                        / vector_correct / hybrid_correct
    - 实验 B（模型 + RAG 三路对比，每路 200 条）：
        eval_model_rag_result.json    含 model_compare: {off, vector, hybrid}

输出（项目内标准位置）：
    data/evaluation/lcmdc/rag_model_compare_result.json

本脚本只读实验产物、写一个合并结果文件，不修改任何原始数据与业务代码。

防污染：本脚本**拒绝残缺输入**——实验 A 检索明细或实验 B 模型结果样本数不符，
即在计算/写盘之前 `raise SystemExit`，绝不写出失真的合并 JSON（该 JSON 是线上
`backend/app/modle_recognition/contact.py` 读取的展示路径）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# ---- 路径 ----
PROJECT_ROOT = Path(__file__).resolve().parents[1]          # scripts/ 的上一级 = 项目根
DATA_DIR = PROJECT_ROOT / "data" / "evaluation" / "lcmdc"
OUT_DIR = DATA_DIR / "rag_compare_out"

# ---- 输入（项目内实验产物）----
MODEL_JSON = OUT_DIR / "eval_model_rag_result.json"
RETRIEVAL_CSV = OUT_DIR / "eval_rag_channels_detail.csv"

# ---- 输出（项目内标准位置）----
OUT_JSON = PROJECT_ROOT / "data" / "evaluation" / "lcmdc" / "rag_model_compare_result.json"

SPECIALTY_NAMES = ["眼科", "耳鼻喉科", "骨科", "皮肤科"]
MODES = ["off", "vector", "hybrid"]

# ---- 防污染期望值（残缺输入即拒绝）----
RETRIEVAL_EXPECTED_N = 800
RETRIEVAL_EXPECTED_PER_CLASS = 200
MODEL_EXPECTED_N = 200
MODEL_EXPECTED_PER_CLASS = 50

# ---- 溯源文件（校验 200 ⊂ 800）----
IDS_800 = DATA_DIR / "eval_800_fixed_sample_ids.csv"
IDS_200 = DATA_DIR / "eval_rag_compare_200_ids.csv"


def build_retrieval_compare(csv_path: Path) -> dict:
    """从实验 A 明细 CSV 计算纯检索通道命中率（vector vs hybrid）。

    两路都用「跨库可比的余弦相似度」判定 top-1：vector 取向量 top-1 的
    相似度；hybrid 取 RRF 重排后 top-1 文档的相似度（已在 eval_rag_channels.py
    内修正）。因此 hybrid 的命中率是真实、公平、可跨库比较的值。
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    n = len(df)
    vector_correct = df["vector_correct"].astype(int).tolist()
    hybrid_correct = df["hybrid_correct"].astype(int).tolist()
    true_labels = df["true_label"].astype(str).tolist()
    vector_pred = df["vector_pred"].astype(str).tolist()
    hybrid_pred = df["hybrid_pred"].astype(str).tolist()

    def per_class(preds: list[str]) -> dict:
        out: dict[str, dict] = {}
        for nm in SPECIALTY_NAMES:
            sup = sum(1 for t in true_labels if t == nm)
            corr = sum(1 for t, p in zip(true_labels, preds) if t == nm and p == nm)
            out[nm] = {"support": sup, "correct": corr, "recall": corr / sup if sup else 0.0}
        return out

    return {
        "n": n,
        "vector": {
            "accuracy": sum(vector_correct) / n if n else 0.0,
            "per_class": per_class(vector_pred),
        },
        "hybrid": {
            "accuracy": sum(hybrid_correct) / n if n else 0.0,
            "per_class": per_class(hybrid_pred),
        },
    }


def _validate_inputs(model: dict, retrieval: dict) -> None:
    """在计算与写盘之前校验产物完整性，不符即 SystemExit，绝不写出 OUT_JSON。

    刻意在 `main()` 里、构建 result 之前调用：宁可整个脚本失败，也不让残缺
    输入静默产出一份会被线上页面读取的失真合并 JSON。
    """
    # 1) 实验 A 检索明细：行数 800，且 4 专科各自 support == 200
    if retrieval["n"] != RETRIEVAL_EXPECTED_N:
        raise SystemExit(
            f"实验 A 检索明细样本数不符：期望 {RETRIEVAL_EXPECTED_N} 行，"
            f"实际 {retrieval['n']} 行（来自 {RETRIEVAL_CSV}）。拒绝合并残缺产物。"
        )
    for name in ("vector", "hybrid"):
        for c in SPECIALTY_NAMES:
            sup = retrieval[name]["per_class"][c]["support"]
            if sup != RETRIEVAL_EXPECTED_PER_CLASS:
                raise SystemExit(
                    f"实验 A [{name}] 每类 support 不符：专科 {c} 期望 "
                    f"{RETRIEVAL_EXPECTED_PER_CLASS}，实际 {sup}。拒绝合并。"
                )

    # 2) 实验 B 模型结果：每路 off/vector/hybrid 各科 support == 50 且合计 == 200
    mc = model.get("model_compare", {})
    for mode in MODES:
        if mode not in mc:
            raise SystemExit(
                f"实验 B 结果缺少通道 [{mode}]：实际通道 {list(mc.keys())}。拒绝合并。"
            )
        per_class = mc[mode].get("per_class", {})
        total_sup = 0
        for c in SPECIALTY_NAMES:
            sup = per_class.get(c, {}).get("support")
            if sup != MODEL_EXPECTED_PER_CLASS:
                raise SystemExit(
                    f"实验 B [{mode}] 每类 support 不符：专科 {c} 期望 "
                    f"{MODEL_EXPECTED_PER_CLASS}，实际 {sup}。拒绝合并。"
                )
            total_sup += sup
        if total_sup != MODEL_EXPECTED_N:
            raise SystemExit(
                f"实验 B [{mode}] 样本合计不符：期望 {MODEL_EXPECTED_N}，"
                f"实际 {total_sup}。拒绝合并。"
            )

    # 3) 溯源一致性：200 条 id 必须是 800 固定集的子集
    if not IDS_800.exists() or not IDS_200.exists():
        raise SystemExit(
            f"溯源文件缺失：需 {IDS_800} 与 {IDS_200} 同时存在以校验 200⊂800 子集关系。"
        )
    ids800 = {str(x) for x in pd.read_csv(IDS_800, dtype=str)["sample_id"].tolist()}
    ids200 = {str(x) for x in pd.read_csv(IDS_200, dtype=str)["sample_id"].tolist()}
    if not ids200 <= ids800:
        raise SystemExit(
            f"溯源不一致：200 条 id 中有 {len(ids200 - ids800)} 条不属于 800 固定集。"
            "拒绝合并。"
        )


def main() -> None:
    if not MODEL_JSON.exists():
        raise SystemExit(f"实验 B 结果缺失：{MODEL_JSON}\n请先运行 scripts/eval_model_rag_compare.py")
    if not RETRIEVAL_CSV.exists():
        raise SystemExit(f"实验 A 结果缺失：{RETRIEVAL_CSV}\n请先运行 scripts/eval_rag_channels.py")

    model = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
    retrieval = build_retrieval_compare(RETRIEVAL_CSV)

    # 防污染：校验不通过立即退出，绝不写出 OUT_JSON
    _validate_inputs(model, retrieval)

    result = {
        "evaluation_kind": "rag_model_compare",
        # 被测模型元信息（由 eval_model_rag_compare.py 写入 gateway 实际解析值，
        # 8088 页面据此显示模型名，避免标注与实测不符）
        "model": model.get("model", {}),
        "dataset": model.get("dataset", {}),
        "model_compare": model.get("model_compare", {}),
        "retrieval_compare": retrieval,
    }
    result["dataset"]["specialties"] = SPECIALTY_NAMES
    test_csv = DATA_DIR / "testdata" / "lcmdc_4specialty_test.csv"
    result["dataset"]["total_samples"] = len(
        pd.read_csv(test_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    )
    result["dataset"]["retrieval_n"] = retrieval["n"]
    # 显式写入每路样本数：由实验 B「off」通道逐类 support 求和得到（_validate_inputs
    # 已断言每路 = 200），页面副标题据此显示。核验脚本 audit_rag_compare_artifacts.py
    # 原对该字段缺失报 WARN，写入后消除。
    result["dataset"]["model_per_mode_n"] = sum(
        result["model_compare"]["off"]["per_class"][c]["support"]
        for c in SPECIALTY_NAMES
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("合并完成：")
    print(f"  模型三路: {list(result['model_compare'].keys())}")
    print(f"  纯检索: vector={retrieval['vector']['accuracy']*100:.2f}%  "
          f"hybrid={retrieval['hybrid']['accuracy']*100:.2f}%  (n={retrieval['n']})")
    print(f"  输出: {OUT_JSON}")


if __name__ == "__main__":
    main()
