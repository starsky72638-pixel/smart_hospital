#!/usr/bin/env python
"""真实链路 N 次复跑的分层归因：哪一层开始分叉。

原理：logs/model_calls.jsonl 每条记录带 trace_id + task + response_fp。
     同一个输入在真实链路上跑 N 次 ⇒ N 个 trace；
     逐 task 比较 response_fp，第一个出现多指纹的 task 就是分叉点。

用法：
    python tools/repro_attribution.py --after 44 --tags v1 v2 v3
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "logs" / "model_calls.jsonl"

#: 链路顺序（用于把「第一个分叉的 task」放在流程语境里读）
CHAIN_ORDER = [
    "input_analysis",
    "multimodal_analysis",
    "symptom_extraction",
    "risk_analysis",
    "risk_review",
    "followup",
    "routing",
    "fusion",
    "final_answer",
]


def load_rows(after: int) -> list[dict]:
    if not LEDGER.exists():
        raise SystemExit(f"账本不存在：{LEDGER}")
    lines = [l for l in io.open(LEDGER, encoding="utf-8") if l.strip()]
    rows = []
    for i, l in enumerate(lines):
        if i < after:
            continue
        try:
            rows.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", type=int, default=0, help="只分析账本第 N 行之后的记录（跳过历史）")
    ap.add_argument(
        "--require-task",
        default="",
        help="只保留含该 task 的 trace（如 final_answer）。"
        "用途：过滤掉输入不同/链路不完整的杂 trace，否则「首个分叉」会被污染。",
    )
    ap.add_argument("--tags", nargs="*", default=[], help="网页脚本的 tag，用于读取用户可见正文")
    ap.add_argument("-o", "--out", default="", help="分析报告输出路径（.txt）")
    args = ap.parse_args()

    rows = load_rows(args.after)
    if not rows:
        raise SystemExit("指定区间内没有账本记录")

    by_trace: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_trace[r.get("trace_id", "-")].append(r)

    dropped = 0
    if args.require_task:
        kept = {
            t: rs
            for t, rs in by_trace.items()
            if any(x.get("task") == args.require_task for x in rs)
        }
        dropped = len(by_trace) - len(kept)
        by_trace = collections.defaultdict(list, kept)
        rows = [x for rs in by_trace.values() for x in rs]

    out = io.StringIO()

    def p(*a):
        s = " ".join(str(x) for x in a)
        out.write(s + "\n")
        print(s)

    p("=" * 78)
    p("真实链路分层归因报告")
    p("=" * 78)
    p(f"账本：{LEDGER}")
    p(f"分析区间：第 {args.after} 行之后，共 {len(rows)} 条记录 / {len(by_trace)} 个 trace")
    if args.require_task:
        p(f"过滤条件：仅保留含 `{args.require_task}` 的 trace"
          f"（已剔除 {dropped} 个输入不同或链路不完整的杂 trace）")
    p("")

    traces = sorted(by_trace)
    p("--- 各 trace 的链路形态 ---")
    for t in traces:
        tasks = [r.get("task") for r in by_trace[t]]
        kinds = collections.Counter(tasks)
        shape = " → ".join(dict.fromkeys(tasks))
        p(f"  {t}")
        p(f"    调用数={len(tasks)}  {shape}")
        if kinds.get("specialist.ent_eye"):
            p(f"    含专科派发 specialist.ent_eye x{kinds['specialist.ent_eye']}")
    p("")

    # 逐 task 比较指纹
    p("--- 逐任务指纹一致性（关键：第一个出现多指纹的任务 = 分叉点） ---")
    # key: task -> trace -> set(fp)
    per_task: dict[str, dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    chars: dict[str, dict[str, set[int]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for t in traces:
        for r in by_trace[t]:
            task = r.get("task", "?")
            fp = r.get("response_fp", "")
            cc = r.get("response_chars")
            if fp:
                per_task[task][t].add(fp)
            # 同 task 同一 trace 可能多次调用（如重试/多轮），用 (fp,chars) 集合
            chars[task][t].add(cc if cc is not None else -1)

    first_diverge = None
    for task in CHAIN_ORDER + [k for k in per_task if k not in CHAIN_ORDER]:
        if task not in per_task:
            continue
        all_fps = set()
        detail = []
        for t in traces:
            fps = per_task[task].get(t)
            if not fps:
                detail.append(f"{t[:8]}=—")
                continue
            all_fps |= fps
            detail.append(f"{t[:8]}={len(fps)}种/{sorted(fps)[0][:8]}")
        flag = "★分叉" if len(all_fps) > 1 else "  一致"
        if len(all_fps) > 1 and first_diverge is None:
            first_diverge = task
        # 覆盖不全也标注
        covered = sum(1 for t in traces if per_task[task].get(t))
        note = "" if covered == len(traces) else f"  ⚠ 仅 {covered}/{len(traces)} 个 trace 有该任务（链路形态不同）"
        p(f"  [{flag}] {task:<24} 指纹种类={len(all_fps)}  " + "  ".join(detail) + note)
    p("")

    if first_diverge:
        p(f"⇒ 第一个分叉的任务 = **{first_diverge}**（其后所有任务都受影响）")
    else:
        p("⇒ 所有任务在各次跑之间指纹完全一致 ⇒ 该输入在本条件下推理侧确定")
    p("")

    # 用户可见正文
    if args.tags:
        p("--- 用户可见最终正文（最后一轮） ---")
        replies: dict[str, str] = {}
        for tag in args.tags:
            f = ROOT.parent / "tools" / "acceptance" / "web_test" / f"web_e2e_{tag}.json"
            if not f.exists():
                f = Path("E:/smart_hospital/tools/acceptance/web_test") / f"web_e2e_{tag}.json"
            if not f.exists():
                p(f"  ({tag}: 未找到 {f})")
                continue
            d = json.load(io.open(f, encoding="utf-8"))
            rounds = d.get("rounds", [])
            last = rounds[-1] if rounds else {}
            rep = last.get("reply") or ""
            replies[tag] = rep
            import hashlib
            fp = hashlib.sha256(rep.encode("utf-8")).hexdigest()[:16]
            p(f"  {tag}: 轮数={len(rounds)} 末轮 finished={last.get('sseFinished')} "
              f"specialties={last.get('specialties')} 正文={len(rep)}字 fp={fp}")
        if len(replies) > 1:
            fps = {hashlib.sha256(v.encode('utf-8')).hexdigest()[:16] for v in replies.values()}
            p(f"  ⇒ 正文指纹种类={len(fps)}（1 = 逐字相同）")
            if len(fps) > 1:
                tags = list(replies)
                base = replies[tags[0]]
                for t in tags[1:]:
                    cur = replies[t]
                    n = min(len(base), len(cur))
                    i = next((k for k in range(n) if base[k] != cur[k]), None)
                    if i is None:
                        p(f"     {tags[0]} vs {t}: 前缀相同，长度 {len(base)} vs {len(cur)}")
                    else:
                        p(f"     {tags[0]} vs {t}: 首处差异@第{i}字"
                          f" | 基准…{base[max(0,i-25):i+25]!r}")
                        p(f"     {' ' * len(tags[0])}   {' ' * len(t)}  | 本次…{cur[max(0,i-25):i+25]!r}")
        p("")
        from collections import Counter
        sig = {t: (replies[t].count("——") + replies[t].count("|")) for t in replies if replies[t]}
        if sig:
            p(f"  （附）正文内疑似「表格/分隔符」计数：{sig}")
            p("")

    # 采样参数一致性
    p("--- 采样参数一致性（证明「同一条件」） ---")
    fields = ["temperature", "max_tokens", "seed", "cache_prompt", "repeat_penalty", "json_schema"]
    for f in fields:
        vals = {str(r.get(f)) for r in rows}
        p(f"  {f:<16} 取值={sorted(vals)}")
    atts = {str(r.get("attempt")) for r in rows}
    p(f"  {'attempt':<16} 取值={sorted(atts)}")
    notes = {str(r.get("note")) for r in rows if r.get("note")}
    p(f"  {'note(非空)':<16} 取值={sorted(notes) if notes else '（无降级/重试分支）'}")
    p("")
    p("=" * 78)

    if args.out:
        Path(args.out).write_text(out.getvalue(), encoding="utf-8")
        print(f"报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
