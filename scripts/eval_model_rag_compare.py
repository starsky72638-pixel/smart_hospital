# -*- coding: utf-8 -*-
"""实验 B：模型 + RAG 三路对比（off / vector / hybrid）。

目的：量化「模型本身能力」与「RAG 对模型的增益」，三路对照：
    - off    = 纯模型（无 RAG，检索返回空）→ 模型能力基线
    - vector = 模型 + 单通道向量检索（一般 RAG）
    - hybrid = 模型 + 混合检索（BM25 + 向量 + RRF）

实现方式：切换 `app.rag.config.config.mode`（frozen dataclass 用
object.__setattr__ 改字段），跑同一个主 Agent `route()`。route 内部
`routing_evidence_for` → `retrieve()` 按 mode 分发，所以无需改业务代码。

数据：从 800 条固定集分层抽 200（每专科 50，seed=42），共 200 条/路。
      采样池**只**来自 `eval_800_fixed_sample_ids.csv`（800 条），与实验 A 同口径，
      不从全量 testdata 直接抽样。
输入：仅 title + patient_desc（纯文本，不传图片）。

指标口径（与 eval_lcmdc_4specialty_v2.py 一致）：
    - predicted_label = 模型有序列表 top-1；空预测记 __EMPTY__（算错）
    - 只报 Accuracy / Macro-F1 / Macro-P / Macro-R / 每类 P·R·F1 / 空预测率 /
      混淆矩阵 / 耗时。不报 ROC/PR（模型无四类概率）。

用法（项目根目录，项目 venv）：
    python scripts/eval_model_rag_compare.py [--limit N] [--concurrency C] [--no-resume]

断点续跑：每路会逐条增量落盘到 `rag_compare_out/eval_model_rag_detail_{mode}.csv`，
进程中断后重跑会自动跳过「行数与样本集都匹配」的已完成通道；`--no-resume`
则忽略并删除全部检查点、从头全量重跑。
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # scripts/ 的上一级 = 项目根
DATA_DIR = PROJECT_ROOT / "data" / "evaluation" / "lcmdc"
OUT_DIR = DATA_DIR / "rag_compare_out"

sys.path.insert(0, str(PROJECT_ROOT / "backend"))

import pandas as pd

TESTDATA = str(DATA_DIR / "testdata" / "lcmdc_4specialty_test.csv")
IDS_800 = str(DATA_DIR / "eval_800_fixed_sample_ids.csv")
OUT_IDS = str(DATA_DIR / "eval_rag_compare_200_ids.csv")
OUT_DETAIL = str(OUT_DIR / "eval_model_rag_detail.csv")
OUT_TXT = str(OUT_DIR / "eval_model_rag_report.txt")

SPECIALTY_NAMES = ["眼科", "耳鼻喉科", "骨科", "皮肤科"]
EMPTY = "__EMPTY__"
SEED = 42
PER_CLASS = 50
MODES = ["off", "vector", "hybrid"]
MODE_CN = {"off": "无RAG(纯模型)", "vector": "向量检索RAG", "hybrid": "混合检索RAG"}

#: 明细 CSV 列（逐路检查点与最终合并 CSV 用同一套列，保证格式一致）
DETAIL_COLUMNS = [
    "mode", "sample_id", "true_label", "predicted_label", "predicted_full",
    "is_empty", "correct", "latency_s", "raw", "error",
]


def checkpoint_path(mode: str) -> Path:
    """逐路增量检查点文件路径。"""
    return OUT_DIR / f"eval_model_rag_detail_{mode}.csv"


def detail_to_row(d: dict) -> dict:
    """把内存明细 dict 转成一行 CSV 记录（与最终 OUT_DETAIL 列一致）。"""
    return {
        "mode": d["mode"],
        "sample_id": d["sample_id"],
        "true_label": d["true_label"],
        "predicted_label": d["predicted_label"],
        "predicted_full": d["predicted_full"],
        "is_empty": int(d["is_empty"]),
        "correct": int(d["correct"]),
        "latency_s": round(d["latency_s"], 2),
        "raw": json.dumps(d["raw"], ensure_ascii=False),
        "error": d["error"],
    }


def row_to_detail(r: dict) -> dict:
    """把一行检查点 CSV 记录还原为内存明细 dict（用于断点续跑）。"""
    raw_text = r.get("raw") or ""
    try:
        raw_obj = json.loads(raw_text) if raw_text else {}
    except (json.JSONDecodeError, TypeError):
        raw_obj = {}
    return {
        "mode": str(r.get("mode") or ""),
        "sample_id": str(r["sample_id"]),
        "true_label": str(r["true_label"]),
        "predicted_label": str(r["predicted_label"]),
        "predicted_full": str(r["predicted_full"]),
        "is_empty": int(float(r["is_empty"])),
        "correct": int(float(r["correct"])),
        "latency_s": float(r["latency_s"]),
        "raw": raw_obj,
        "error": str(r["error"]),
    }


def load_checkpoint(ckpt: Path, expected_ids: set[str], expected_n: int) -> list[dict] | None:
    """读检查点；仅当「行数==expected_n 且 sample_id 集合完全一致」时视为有效。

    否则返回 None（调用方负责删除并重跑），以防陈旧 / 部分样本集污染结果。
    """
    if not ckpt.exists():
        return None
    try:
        df = pd.read_csv(ckpt, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except Exception:  # noqa: BLE001 - 文件损坏视为无效
        return None
    if len(df) != expected_n or "sample_id" not in df.columns:
        return None
    if set(df["sample_id"].astype(str)) != expected_ids:
        return None
    return [row_to_detail(rec) for rec in df.to_dict("records")]


def build_user_text(title: str, desc: str) -> str:
    t = (title or "").strip()
    d = (desc or "").strip()
    if t and t not in d:
        return f"{t}。{d}"
    return d


def load_fixed_200(
    df: pd.DataFrame,
    pool_path: str = IDS_800,
    ids_path: str = OUT_IDS,
) -> pd.DataFrame:
    """从 800 条固定分层回归集里，严格分层抽固定 200 条（每专科 50，seed=42）。

    采样池**只**来自 `pool_path`（eval_800_fixed_sample_ids.csv，800 条，
    列 sample_id/label）：在 800 池内按 label 每科抽 50 条，得到 200 条**真子集**。
    绝不从全量 testdata（14174 条）直接抽样，以保证与实验 A 的 800 条口径一致。

    Args:
        df: 全量 testdata（用于按 sample_id 取回 title/patient_desc/label）。
        pool_path: 800 条固定集 id 文件路径（列 sample_id）。
        ids_path: 200 条输出 id 文件路径。

    Raises:
        SystemExit: 800 池条数不符、或已存在的 200 id 文件不是 800 池子集时。
    """
    # 1) 读 800 条固定集 id 集合
    ids_800 = [str(x) for x in pd.read_csv(pool_path, dtype=str)["sample_id"].tolist()]
    ids_800_set = set(ids_800)

    # 2) 只在 800 池内取样本（保留全量 df 的列，含 label/title/patient_desc）
    pool = df[df["sample_id"].astype(str).isin(ids_800_set)]

    # 3) 硬断言：800 文件必须真能对应到 800 条，防止文件被换掉后静默失真
    if len(pool) != 800:
        raise SystemExit(
            f"固定 800 样本集对齐失败：期望池内 800 条，实际 {len(pool)} 条。"
            f"请检查 {pool_path} 与 {TESTDATA} 的 sample_id 是否一致。"
        )

    # 4) 已存在 200 id 文件：必须是 800 池真子集，否则明确报错（防陈旧文件被沿用）
    if Path(ids_path).exists():
        fixed = [str(x) for x in pd.read_csv(ids_path, dtype=str)["sample_id"].tolist()]
        fixed_set = set(fixed)
        if not fixed_set <= ids_800_set:
            bad = sorted(fixed_set - ids_800_set)[:5]
            raise SystemExit(
                f"已存在的 200 条 id 文件不是 800 固定集的子集：{ids_path} 中有 "
                f"{len(fixed_set - ids_800_set)} 条不在 800 池内（示例 {bad}）。"
                "请删除该陈旧文件后重跑以重新生成。"
            )
        sub = pool.set_index("sample_id").loc[fixed].reset_index()
        print(
            f"已加载固定 200 条 sample_ids（{ids_path}），"
            f"与 800 集交集 {len(fixed_set & ids_800_set)}/{len(fixed)}"
        )
        return sub

    # 5) 首次：在 800 池内每专科抽 50 条
    sub = (
        pool.groupby("label")
        .sample(n=PER_CLASS, random_state=SEED)
        .reset_index(drop=True)
    )
    counts = sub["label"].value_counts().to_dict()
    if len(sub) != 200 or any(counts.get(c, 0) != PER_CLASS for c in SPECIALTY_NAMES):
        raise SystemExit(
            f"分层抽样失败：期望 200 条且每科 {PER_CLASS}，实际 {len(sub)} 条 / {counts}。"
        )
    # 写盘列改为 sample_id,label（增加 label 便于端到端错误样本溯源；下游按列名读无害）
    pd.DataFrame(
        {
            "sample_id": sub["sample_id"].astype(str).tolist(),
            "label": sub["label"].astype(str).tolist(),
        }
    ).to_csv(ids_path, index=False, encoding="utf-8-sig")
    print(f"已在 800 固定集内分层抽样 200 条（每专科 {PER_CLASS}，seed={SEED}）并落盘")
    return sub


def set_rag_mode(mode: str) -> None:
    """切换 RAG 检索模式（绕过 frozen dataclass）。"""
    from app.rag.config import config

    object.__setattr__(config, "mode", mode)


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


async def run_route(
    agent, key2name: dict, sem, row, user_text: str
) -> dict:
    """并发跑一条 route，返回预测结果。"""
    true_label = str(row["label"]).strip()
    sample_id = str(row["sample_id"])
    async with sem:
        t0 = time.perf_counter()
        try:
            decision = await agent.route(user_text=user_text)
            pred_keys = list(decision.specialties or [])
            raw = decision.model_dump()
            error = ""
        except Exception as exc:  # noqa: BLE001
            pred_keys = []
            raw = {}
            error = f"{type(exc).__name__}: {exc}"
        dt = time.perf_counter() - t0

    pred_names = [key2name.get(k, k) for k in pred_keys]
    predicted_label = pred_names[0] if pred_names else EMPTY
    return {
        "sample_id": sample_id,
        "true_label": true_label,
        "predicted_label": predicted_label,
        "predicted_full": "|".join(pred_names),
        "is_empty": int(predicted_label == EMPTY),
        "correct": int(predicted_label != EMPTY and predicted_label == true_label),
        "raw": raw,
        "error": error,
        "latency_s": dt,
    }


async def run_one_mode(
    agent, key2name, sub, mode: str, concurrency: int, ckpt: Path
) -> list[dict]:
    """在指定 mode 下跑完 sub，**每完成一条立即追加落盘**到检查点，返回明细列表。

    逐条落盘（writerow + flush）是关键：即使进程被外部中断，已完成的样本
    也不会丢，下次启动可靠 `load_checkpoint` 续跑。
    """
    set_rag_mode(mode)
    sem = asyncio.Semaphore(concurrency)

    # 预热（当前 mode 首次走检索路径，冷启动不计时）
    try:
        await agent.route(user_text="眼睛红痒三天了，请问看什么科")
    except Exception as exc:  # noqa: BLE001
        print(f"  [预热异常，忽略] {type(exc).__name__}: {exc}")

    tasks = []
    for _, row in sub.iterrows():
        user_text = build_user_text(row["title"], row["patient_desc"])
        tasks.append(run_route(agent, key2name, sem, row, user_text))

    results = []
    t_start = time.perf_counter()
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with open(ckpt, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DETAIL_COLUMNS)
        writer.writeheader()
        fh.flush()
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            r = await fut
            r["mode"] = mode
            results.append(r)
            writer.writerow(detail_to_row(r))
            fh.flush()
            if i % 50 == 0 or i == len(tasks):
                elapsed = time.perf_counter() - t_start
                print(f"    [{mode}] {i}/{len(tasks)} | {elapsed:.0f}s", flush=True)
    return results


def compute_metrics(details: list[dict]) -> dict:
    """从明细算单标签口径指标（与 eval_v2 一致）。"""
    total = len(details)
    empty_count = sum(1 for d in details if d["is_empty"])
    correct_count = sum(1 for d in details if d["correct"])
    accuracy = correct_count / total if total else 0.0
    non_empty_acc = correct_count / (total - empty_count) if (total - empty_count) else 0.0

    conf = {c: {p: 0 for p in SPECIALTY_NAMES + [EMPTY]} for c in SPECIALTY_NAMES}
    for d in details:
        conf[d["true_label"]][d["predicted_label"]] += 1

    per_class = {}
    for c in SPECIALTY_NAMES:
        tp = conf[c][c]
        fp = sum(conf[o][c] for o in SPECIALTY_NAMES if o != c)
        fn = sum(conf[c][o] for o in SPECIALTY_NAMES if o != c) + conf[c][EMPTY]
        support = tp + fn
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / support if support else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        per_class[c] = {
            "support": support, "correct": tp, "precision": p,
            "recall": r, "f1": f1, "empty": conf[c][EMPTY],
        }

    macro_p = statistics.mean([per_class[c]["precision"] for c in SPECIALTY_NAMES])
    macro_r = statistics.mean([per_class[c]["recall"] for c in SPECIALTY_NAMES])
    macro_f1 = statistics.mean([per_class[c]["f1"] for c in SPECIALTY_NAMES])

    times = sorted([d["latency_s"] for d in details])
    avg_time = sum(times) / len(times) if times else 0.0

    return {
        "total": total,
        "empty_count": empty_count,
        "empty_rate": empty_count / total if total else 0.0,
        "accuracy": accuracy,
        "non_empty_accuracy": non_empty_acc,
        "macro_p": macro_p, "macro_r": macro_r, "macro_f1": macro_f1,
        "per_class": per_class,
        "conf": conf,
        "avg_time": avg_time,
        "p50": percentile(times, 50),
        "p95": percentile(times, 95),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="每路只跑前 N 条（0=全量 200）")
    ap.add_argument("--concurrency", type=int, default=3, help="并发数")
    ap.add_argument(
        "--no-resume", action="store_true",
        help="忽略并删除全部逐路检查点，从头全量重跑",
    )
    args = ap.parse_args()

    from app.agents.main_agent import build_main_agent
    from app.config import settings
    from app.config.agent_config import SPECIALTIES

    # 被测模型元信息：取自 gateway 实际解析出的 main 角色配置（.env / 环境变量覆盖后），
    # 写进报告头与结果 JSON，避免「换了模型但报告仍写旧名」的溯源失真。
    model_name = settings.main_model.model
    model_base_url = settings.main_model.base_url
    model_provider = settings.model_provider

    name2key = {s.name: s.key for s in SPECIALTIES}
    key2name = {s.key: s.name for s in SPECIALTIES}
    assert set(SPECIALTY_NAMES) == set(name2key), "专科集合不一致"

    df = pd.read_csv(TESTDATA, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sub = load_fixed_200(df, IDS_800, OUT_IDS)
    if args.limit:
        sub = sub.head(args.limit)
    n = len(sub)
    print(f"每路样本 {n} 条 | 三路 off/vector/hybrid | 并发 {args.concurrency}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    expected_ids = set(sub["sample_id"].astype(str))

    # --no-resume：先删除所有检查点，强制全量重跑
    if args.no_resume:
        for mode in MODES:
            cp = checkpoint_path(mode)
            if cp.exists():
                cp.unlink()
                print(f"[{mode}] --no-resume：已删除检查点 {cp.name}")

    agent = build_main_agent()
    all_details: dict[str, list[dict]] = {}
    for mode in MODES:
        ckpt = checkpoint_path(mode)
        recovered = None if args.no_resume else load_checkpoint(ckpt, expected_ids, n)
        if recovered is not None:
            print(
                f"\n===== [{mode}] 从检查点恢复 {len(recovered)} 条（{ckpt.name}）=====",
                flush=True,
            )
            all_details[mode] = recovered
            continue
        if ckpt.exists():
            print(f"\n[{mode}] 检查点无效（行数/样本集不符），已删除并重跑：{ckpt.name}")
            ckpt.unlink()
        print(f"\n===== 跑 [{mode}] {MODE_CN[mode]} =====", flush=True)
        all_details[mode] = asyncio.run(
            run_one_mode(agent, key2name, sub, mode, args.concurrency, ckpt)
        )

    # 恢复默认 vector，避免影响后续
    set_rag_mode("vector")

    # ---- 汇总 ----
    metrics = {mode: compute_metrics(all_details[mode]) for mode in MODES}

    # 明细 CSV：按 MODES 顺序合并三路检查点（与逐路增量落盘内容完全一致）
    frames = [
        pd.read_csv(
            checkpoint_path(mode), encoding="utf-8-sig", dtype=str, keep_default_na=False
        )
        for mode in MODES
    ]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged = pd.concat(frames, ignore_index=True)[DETAIL_COLUMNS]
    merged.to_csv(OUT_DETAIL, index=False, encoding="utf-8-sig")

    # ---- 报告 ----
    lines = []
    lines.append("=" * 70)
    lines.append("实验 B：模型 + RAG 三路对比（off / vector / hybrid）")
    lines.append("=" * 70)
    lines.append(
        f"模型: {model_name}（纯文本路由 | 端点 {model_base_url} | provider={model_provider}）"
        f" | 每路 {n} 条（每专科 {PER_CLASS}，seed={SEED}）"
    )
    lines.append("")
    lines.append("【总体对比】")
    hdr = f"  {'通道':<18} {'Accuracy':>9} {'Macro-F1':>9} {'Macro-P':>8} {'Macro-R':>8} {'空预测':>7} {'均耗时':>7}"
    lines.append(hdr)
    for mode in MODES:
        m = metrics[mode]
        lines.append(
            f"  {MODE_CN[mode]:<18} {m['accuracy']*100:>8.2f}% {m['macro_f1']*100:>8.2f}% "
            f"{m['macro_p']*100:>7.2f}% {m['macro_r']*100:>7.2f}% "
            f"{m['empty_count']:>5} {m['avg_time']:>6.2f}s"
        )
    lines.append("")
    lines.append("【每类 Recall】")
    lines.append(f"  {'科室':<6} " + "".join(f"{MODE_CN[m][:6]:>9}" for m in MODES))
    for c in SPECIALTY_NAMES:
        row = f"  {c:<6} "
        for mode in MODES:
            row += f"{metrics[mode]['per_class'][c]['recall']*100:>8.2f}% "
        lines.append(row)
    lines.append("")
    lines.append("【每类 F1】")
    lines.append(f"  {'科室':<6} " + "".join(f"{MODE_CN[m][:6]:>9}" for m in MODES))
    for c in SPECIALTY_NAMES:
        row = f"  {c:<6} "
        for mode in MODES:
            row += f"{metrics[mode]['per_class'][c]['f1']*100:>8.2f}% "
        lines.append(row)
    lines.append("")

    report = "\n".join(lines)
    print("\n" + report)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(report)

    # 导出结果 JSON 供 8088 页面读取
    result_json = {
        "model": {
            "name": model_name,
            "base_url": model_base_url,
            "provider": model_provider,
        },
        "dataset": {
            "name": "LCMDC_4specialty_800", "per_class_n": PER_CLASS,
            "per_class_total": {c: metrics["vector"]["per_class"][c]["support"] for c in SPECIALTY_NAMES},
        },
        "model_compare": {
            mode: {
                "accuracy": metrics[mode]["accuracy"],
                "macro_f1": metrics[mode]["macro_f1"],
                "macro_p": metrics[mode]["macro_p"],
                "macro_r": metrics[mode]["macro_r"],
                "empty_rate": metrics[mode]["empty_rate"],
                "empty_count": metrics[mode]["empty_count"],
                "avg_time": metrics[mode]["avg_time"],
                "p50": metrics[mode]["p50"],
                "p95": metrics[mode]["p95"],
                "per_class": metrics[mode]["per_class"],
                "confusion": metrics[mode]["conf"],
            }
            for mode in MODES
        },
    }
    json_path = OUT_TXT.replace("_report.txt", "_result.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)

    print(f"\n明细: {OUT_DETAIL}")
    print(f"报告: {OUT_TXT}")
    print(f"结果JSON: {json_path}")


if __name__ == "__main__":
    main()
    print("DONE")
