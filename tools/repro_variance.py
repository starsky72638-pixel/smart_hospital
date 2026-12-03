#!/usr/bin/env python
r"""P0 方差度量：同一份输入、同一套参数跑 N 次，判定输出是否逐字相同。

它回答的是一个具体问题（而不是泛指"模型稳不稳定"）：

    在 temperature=0（贪心）下，**同参同文**的两次调用会不会给出不同结果？
    如果会，差异是否与 llama.cpp 的 prompt 缓存有关？

为什么要单独做这个工具
----------------------
2026-09-28 的真实网页链路复跑里，两次跑的提示词版本相同、输入相同，用户可见
正文质量差异极大。当时没有账本，无法判断这是"采样不稳定"还是"编排把参数改过
（重试换 max_tokens、走到了不同分支）"。`repro_variance.py` 把这个问题**降到
模型层**单独测：绕过编排，直接向 `/v1/chat/completions` 发同一份请求体。

用法（**必须在 backend 目录下**跑，且用项目 venv——为了 `import app.*` 取生产 schema）
----------------------------------------------------------------------------------
    cd backend
    ..\.venv\Scripts\python.exe ..\tools\repro_variance.py --n 5 --tag base

    # 关闭 prompt 缓存再测一组（llama.cpp 支持请求级 cache_prompt）
    ..\.venv\Scripts\python.exe ..\tools\repro_variance.py --n 5 --tag nocache --cache-prompt 0

    # 不带 grammar 约束（排除 schema 对解码的影响）
    ..\.venv\Scripts\python.exe ..\tools\repro_variance.py --n 5 --tag noschema --no-schema

判据（预先声明，避免事后挑有利解释）
------------------------------------
  - 全部 N 次指纹相同 ⇒ 推理侧确定，链路若仍有差异，责任在编排（用账本查 attempt）。
  - 出现 ≥2 种指纹   ⇒ 推理侧本身不确定，需结合两组（开/关缓存）对比定位。

输出：`repro_variance_<tag>.txt`（人读）与 `.json`（机读，含全部指纹与首处差异窗口）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT_DIR = Path(r"E:\smart_hospital\tools\acceptance")

#: 与网页端到端脚本用同一段主诉，保证跟「真实链路复跑」是同一输入。
DEFAULT_USER_TEXT = (
    "眼睛发红发痒三天了，分泌物偏黄，自己买过左氧氟沙星滴眼液点过两次，没有好转"
)

#: 生产值（.env 的 MODEL_REPEAT_PENALTY / llama.cpp 预设）：必须与 app 下发一致，
#: 否则测的不是产线条件。
DEFAULT_REPEAT_PENALTY = 1.5
DEFAULT_MAX_TOKENS = 1024


def find_env(start: Path) -> Path:
    """向上找 `.env`。

    本工具必须在 `backend/` 目录下运行（为了 `import app.*` 取生产 schema），
    而 `.env` 在**仓库根**——所以不能只看 cwd，要逐级向上找。
    """
    for d in (start, *start.parents):
        candidate = d / ".env"
        if candidate.is_file():
            return candidate
    return start / ".env"


def read_env(path: Path) -> dict[str, str]:
    """极简 .env 解析（够用即可：KEY=VALUE，忽略注释与引号）。"""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def first_diff_window(a: str, b: str, width: int = 40) -> dict[str, object]:
    """首处差异位置 + 两侧上下文窗口（定位"字符损坏"这类问题的形状）。"""
    limit = min(len(a), len(b))
    idx = next((i for i in range(limit) if a[i] != b[i]), limit)
    lo = max(0, idx - width)
    return {
        "index": idx,
        "len_a": len(a),
        "len_b": len(b),
        "a_window": a[lo : idx + width],
        "b_window": b[lo : idx + width],
    }


def build_schema(task: str) -> dict | None:
    """取与生产**同一份** JSON Schema（复用 gateway 的装配函数）。

    ⚠ 必须先把 cwd 塞进 `sys.path`：本脚本位于 `tools/`，Python 只会把
    **脚本所在目录**加进 `sys.path`，因此直接跑时 `import app.*` 会报
    `No module named 'app'`——而失败被下面的 except 吞掉，会静默退化成
    「不带 grammar」跑，测出来的就不是生产条件了（2026-09-28 首轮实测踩到）。
    """
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    try:
        from app.models.gateway import _schema_payload  # noqa: PLC2701 - 复用生产装配
        from app.schemas.agent_io import (
            FinalAnswer,
            FusionResult,
            SpecialistResult,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[警告] 无法导入生产 schema（{exc}），改为不带 grammar 运行", file=sys.stderr)
        return None

    table = {
        "specialist": SpecialistResult,
        "fusion": FusionResult,
        "final_answer": FinalAnswer,
    }
    model = table.get(task)
    if model is None:
        return None
    return _schema_payload(model)


def build_prompt(task: str, prompt_file: Path, user_text: str) -> tuple[str, str]:
    """system 取真实提示词文件；user 用固定主诉。"""
    if not prompt_file.is_file():
        raise SystemExit(f"提示词文件不存在：{prompt_file}")
    system = prompt_file.read_text(encoding="utf-8", errors="replace")
    return system, user_text


def post_chat(base_url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer llamacpp"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - 本机端点
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="P0 同参同文方差度量")
    ap.add_argument("--n", type=int, default=5, help="重复次数（默认 5）")
    ap.add_argument("--tag", default="base", help="本次实验标签，进文件名")
    ap.add_argument("--task", default="specialist", choices=["specialist", "fusion", "final_answer"])
    ap.add_argument("--prompt-file", default="app/prompts/specialist/ent_eye.md")
    ap.add_argument("--user-text", default=DEFAULT_USER_TEXT)
    ap.add_argument("--base-url", default="", help="默认取 .env 的 MODEL_BASE_URL")
    ap.add_argument("--model", default="", help="默认取 .env 的 MODEL_NAME")
    ap.add_argument("--env-file", default="", help="默认为从 cwd 向上找到的第一个 .env")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--repeat-penalty", type=float, default=DEFAULT_REPEAT_PENALTY)
    ap.add_argument("--seed", type=int, default=None, help="不下发则不传")
    ap.add_argument(
        "--cache-prompt",
        default="unset",
        choices=["unset", "0", "1"],
        help="unset=不下发（= 产线默认）；0/1=显式下发 cache_prompt",
    )
    ap.add_argument("--no-schema", action="store_true", help="不下发 json_schema（走纯 json_object）")
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args()

    env_path = Path(args.env_file) if args.env_file else find_env(Path.cwd())
    env = read_env(env_path)
    base_url = args.base_url or env.get("MODEL_BASE_URL", "")
    model = args.model or env.get("MODEL_NAME", "") or "qwen25vl-sft:7b"
    if not base_url:
        raise SystemExit(f"未指定 --base-url，且 {env_path} 里没有 MODEL_BASE_URL")
    print(f"配置来源：{env_path}")

    schema = None if args.no_schema else build_schema(args.task)
    system, user = build_prompt(args.task, Path(args.prompt_file), args.user_text)

    body: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "repeat_penalty": args.repeat_penalty,
    }
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": schema},
        }
    else:
        body["response_format"] = {"type": "json_object"}
    if args.seed is not None:
        body["seed"] = args.seed
    if args.cache_prompt != "unset":
        body["cache_prompt"] = args.cache_prompt == "1"

    print(f"端点={base_url} | 模型={model} | 任务={args.task} | N={args.n}")
    print(f"参数：temperature=0 max_tokens={args.max_tokens} repeat_penalty={args.repeat_penalty} "
          f"seed={args.seed} cache_prompt={args.cache_prompt} schema={'有' if schema else '无'}")
    print(f"提示词：{args.prompt_file}（{len(system)} 字） | 主诉：{user[:24]}…")

    runs: list[dict] = []
    for i in range(1, args.n + 1):
        started = time.perf_counter()
        try:
            payload = post_chat(base_url, body, args.timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            print(f"第 {i} 次：HTTP {exc.code} {detail}")
            runs.append({"run": i, "error": f"HTTP {exc.code}: {detail}"})
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"第 {i} 次：失败 {type(exc).__name__}: {exc}")
            runs.append({"run": i, "error": f"{type(exc).__name__}: {exc}"})
            continue
        elapsed = time.perf_counter() - started
        try:
            choice = payload["choices"][0]
            content = (choice["message"]["content"] or "").strip()
            finish = choice.get("finish_reason")
        except Exception as exc:  # noqa: BLE001
            print(f"第 {i} 次：响应结构异常 {exc} | {json.dumps(payload)[:200]}")
            runs.append({"run": i, "error": f"响应结构异常: {exc}"})
            continue
        fp = fingerprint(content)
        runs.append(
            {
                "run": i,
                "fp": fp,
                "chars": len(content),
                "finish_reason": finish,
                "elapsed_s": round(elapsed, 2),
                "content": content,
            }
        )
        print(f"第 {i} 次：指纹={fp} 字数={len(content)} finish={finish} 耗时={elapsed:.1f}s")

    ok = [r for r in runs if "fp" in r]
    fps: list[str] = [r["fp"] for r in ok]
    unique = sorted(set(fps))
    identical = len(unique) == 1

    lines = [
        f"P0 方差度量报告（tag={args.tag}）",
        f"时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"端点：{base_url} | 模型：{model} | 任务：{args.task}",
        f"参数：temperature=0 max_tokens={args.max_tokens} repeat_penalty={args.repeat_penalty} "
        f"seed={args.seed} cache_prompt={args.cache_prompt} schema={'有' if schema else '无'}",
        f"提示词：{args.prompt_file} | user：{user[:40]}",
        "",
        f"成功 {len(ok)}/{args.n} 次；不同指纹数 = {len(unique)}",
        f"判定：{'【推理侧确定】全部指纹相同' if identical else '【推理侧不确定】出现多种输出'}",
        "",
        "逐次指纹：",
    ]
    for r in runs:
        if "fp" in r:
            lines.append(
                f"  run{r['run']}: {r['fp']} | {r['chars']}字 | finish={r['finish_reason']} | {r['elapsed_s']}s"
            )
        else:
            lines.append(f"  run{r['run']}: 失败 {r['error']}")

    diffs = []
    if not identical and len(ok) >= 2:
        base = ok[0]
        lines += ["", f"以 run{base['run']}（{base['fp']}）为基准的首处差异："]
        for r in ok[1:]:
            if r["fp"] == base["fp"]:
                lines.append(f"  run{r['run']}: 与基准逐字相同")
                continue
            win = first_diff_window(base["content"], r["content"])
            lines.append(
                f"  run{r['run']}: 首处差异@第{win['index']}字（长 {win['len_a']} vs {win['len_b']}）"
            )
            lines.append(f"    基准：…{win['a_window']}…")
            lines.append(f"    本次：…{win['b_window']}…")
            diffs.append({"vs_run": base["run"], "run": r["run"], **win})

    text = "\n".join(lines) + "\n"
    report = OUT_DIR / f"repro_variance_{args.tag}.txt"
    report.write_text(text, encoding="utf-8")
    (OUT_DIR / f"repro_variance_{args.tag}.json").write_text(
        json.dumps(
            {
                "tag": args.tag,
                "endpoint": base_url,
                "model": model,
                "task": args.task,
                "params": {
                    "temperature": 0,
                    "max_tokens": args.max_tokens,
                    "repeat_penalty": args.repeat_penalty,
                    "seed": args.seed,
                    "cache_prompt": args.cache_prompt,
                    "schema": bool(schema),
                },
                "n": args.n,
                "ok": len(ok),
                "unique_fingerprints": unique,
                "identical": identical,
                "runs": [{k: v for k, v in r.items() if k != "content"} for r in runs],
                "diffs": diffs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(text)
    print(f"报告：{report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
