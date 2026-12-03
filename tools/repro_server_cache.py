#!/usr/bin/env python
"""服务器级决定性实验：同一请求连发 N 次，判定 llama.cpp 的 run-to-run 漂移源。

为什么要在「服务器级」而不是「应用级」做
----------------------------------------
真实链路的观察（2026-09-28）：t=0、带 grammar、无重试、输入相同，
`risk_analysis` 仍会漂移，并让下游全线继承（用户可见风险等级从「建议注意」
变成「建议近期就医」）。应用层已排除：temperature=0 且 seed/cache_prompt 均未下发、
attempt 全为 1。剩下的候选只有 **服务端自身**：

  A. prompt 前缀缓存复用 ⇒ 每次请求要新算的 token 数不同 ⇒ 批组成不同
     ⇒ 浮点归约顺序不同 ⇒ logits 有极微差异 ⇒ 贪心下遇到近似并列就翻转。
  B. KV 量化（-ctk/-ctv q8_0）带来的数值噪声。
  C. 多槽（-np 3）批调度。

本脚本只测 A：同一请求体连发 N 次，比较两次条件（缓存按默认 vs 显式关闭）。
若「默认」出现多指纹而「关闭」只有 1 种 ⇒ A 成立且开关即解药。

用法（必须在 backend 目录下跑，用项目 venv）：
    python ../tools/repro_server_cache.py --n 10 --cache-prompt default
    python ../tools/repro_server_cache.py --n 10 --cache-prompt 0
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import time
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

# 一个「够长」的提示词：长度接近生产（账本里 prompt_chars 约 3200）。
# 长前缀才可能让缓存复用产生明显的批组成差异。
SYSTEM = (
    "你是医疗辅助分诊系统的风险分析模块。请依据用户主诉，输出风险等级、风险信号"
    "与简要理由。要求：只输出 JSON；不得给出确诊结论；措辞符合安全要求；"
    "风险等级取值只能是 0（低）、1（中）、2（高）之一。\n"
    "参考维度（逐条核对，不要遗漏）：起病时间与进展速度、疼痛程度与性质、"
    "是否伴发热、是否伴视力改变、是否伴恶心呕吐、是否为外伤所致、是否单侧、"
    "是否有分泌物、是否影响进食与睡眠、是否已在用药及疗效、既往慢病史、"
    "年龄相关风险、是否妊娠、是否免疫抑制状态、是否近期手术或侵入性操作。\n"
)
USER_TEMPLATE = (
    "【用户主诉】眼睛发红发痒三天了，分泌物偏黄，自己买过左氧氟沙星滴眼液点过两次，没有好转。\n"
    "【补充回答】没有发热，也没有头痛和恶心。\n"
    "【任务】按上述维度逐条核对后给出风险分析。填充内容："
    + "（此处为一长段占位文本，用于把提示词撑到与生产同量级，确保批组成与生产可比。）" * 30
)

SCHEMA = {
    "type": "object",
    "properties": {
        "risk_level": {"type": "integer", "minimum": 0, "maximum": 2},
        "risk_signals": {"type": "array", "items": {"type": "string"}},
        "reason": {"type": "string"},
    },
    "required": ["risk_level", "risk_signals", "reason"],
    "additionalProperties": False,
}


def fp(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


async def one(client, model: str, cache_prompt, started: float):
    t0 = time.perf_counter()
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER_TEMPLATE},
        ],
        "temperature": 0,
        "max_tokens": 1024,
        "extra_body": {"repeat_penalty": 1.5},
        "response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": SCHEMA}},
    }
    if cache_prompt is not None:
        kwargs["extra_body"]["cache_prompt"] = cache_prompt
    r = await client.chat.completions.create(**kwargs)
    content = r.choices[0].message.content or ""
    return {
        "fp": fp(content),
        "chars": len(content),
        "secs": round(time.perf_counter() - t0, 2),
        "finish": r.choices[0].finish_reason,
        "content": content,
        "t_rel": round(t0 - started, 1),
    }


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--cache-prompt", default="default", choices=["default", "0", "1"])
    ap.add_argument("--model", default="qwen25vl-sft:7b")
    ap.add_argument("--base-url", default="")
    ap.add_argument("-o", "--out", default="")
    args = ap.parse_args()

    from app.config import settings  # noqa: PLC0415
    role = settings.main_model
    base = args.base_url or role.base_url
    api_key = role.api_key or "local"
    cache_val = None if args.cache_prompt == "default" else (args.cache_prompt == "1")

    from openai import AsyncOpenAI  # noqa: PLC0415

    client = AsyncOpenAI(base_url=base, api_key=api_key)
    started = time.perf_counter()

    runs = []
    for i in range(args.n):
        runs.append(await one(client, args.model, cache_val, started))

    out = io.StringIO()
    def p(*a):
        s = " ".join(str(x) for x in a)
        out.write(s + "\n")
        print(s)

    p("=" * 78)
    p("llama.cpp 服务端 run-to-run 漂移实验")
    p("=" * 78)
    p(f"端点={base} 模型={args.model}")
    p(f"条件：cache_prompt={args.cache_prompt}  temperature=0  max_tokens=1024  "
      f"repeat_penalty=1.5  grammar=json_schema")
    p(f"提示词长度：system={len(SYSTEM)} user={len(USER_TEMPLATE)} 合计≈{len(SYSTEM)+len(USER_TEMPLATE)} 字")
    p(f"连发 {args.n} 次同一请求体")
    p("")
    p("逐次：")
    for i, r in enumerate(runs, 1):
        p(f"  run{i:<3} fp={r['fp']} {r['chars']:>4}字 finish={r['finish']:<6} "
          f"{r['secs']:>6.2f}s (t+{r['t_rel']}s)")
    fps = {r["fp"] for r in runs}
    p("")
    p(f"不同指纹数 = {len(fps)}  ⇒ " + ("【漂移】" if len(fps) > 1 else "【确定】全部逐字相同"))
    if len(fps) > 1:
        base0 = runs[0]
        for i, r in enumerate(runs[1:], 2):
            if r["fp"] == base0["fp"]:
                continue
            a, b = base0["content"], r["content"]
            n = min(len(a), len(b))
            k = next((j for j in range(n) if a[j] != b[j]), None)
            if k is None:
                p(f"  run1 vs run{i}: 前缀相同，长度 {len(a)} vs {len(b)}")
            else:
                p(f"  run1 vs run{i}: 首处差异@第{k}字")
                p(f"     run1 …{a[max(0,k-30):k+30]!r}")
                p(f"     run{i} …{b[max(0,k-30):k+30]!r}")
            break
    p("")
    p(f"耗时：总 {round(time.perf_counter()-started,1)}s  平均 {round(sum(r['secs'] for r in runs)/len(runs),2)}s/次")
    p("=" * 78)

    if args.out:
        Path(args.out).write_text(out.getvalue(), encoding="utf-8")
        print(f"报告已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
