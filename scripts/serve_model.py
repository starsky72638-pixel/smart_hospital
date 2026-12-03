#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""启动本地推理引擎 llama-server —— Windows / PyCharm 友好入口。

与 `scripts/serve_model.sh` **等价**（同一批参数、同一份权重、同一个 mmproj），
但用 Python 写成，于是有两个那个 shell 脚本给不了的能力：

  1. **可以在 PyCharm 里直接按绿三角运行**（Python 类型的 Run Configuration）。
     `serve_model.sh` 只能用 Shell Script 配置跑，依赖 Git Bash 在 PATH 上，
     而且它的路径写法是 `/e/smart_hospital/...`（Git Bash 视角），
     在 PyCharm 的默认终端里很容易因为解释器/工作目录不同而失败。
  2. **启动后自动等 /health 并打印自检结果**（权重对不对、mmproj 加载了没有）。
     `serve_model.sh` 是 `exec`，起完就交出去了，脚本无法再说话。

为什么另起一个文件、而不是改 serve_model.sh
------------------------------------------
那个脚本是 Linux/macOS/CI 的入口，`exec "$BIN" ...` 的语义（进程被替换掉、
不残留父进程）在 shell 里是优点。用 Python 复刻同一件事会引入一个多余的父进程，
所以两个入口各留各的：**sh 给 POSIX 用，py 给 Windows/PyCharm 用**，
参数表保持逐项一致 —— 改一个必须同步改另一个。

依赖：**只用标准库**（json / socket / subprocess / urllib），
所以系统 Python 也能跑，不强制用项目 .venv。这一点是刻意的：
模型服务跟后端（要用 .venv 里的 fastapi）是两件事，不该共用解释器这个前置条件。

Usage:
    python scripts/serve_model.py                 # 前台运行，Ctrl-C 停止
    python scripts/serve_model.py --verify        # 只检查「已经在跑的那个」是否真的工作
    PORT=8081 python scripts/serve_model.py       # 换端口（环境变量覆盖）
    python scripts/serve_model.py --port 8081
    python scripts/serve_model.py --no-wait       # 不等就绪，立刻返回（给 CI 用）

参数覆盖优先级：命令行 > 环境变量 > 默认值。环境变量名与 serve_model.sh 完全一致
（LLAMA_DIR / MODEL / MMPROJ / HOST / PORT / CTX / SLOTS / NGL / THREADS / LOG /
NO_CACHE_PROMPT），所以从 sh 切过来时不用重新学。

退出码：
    0  正常（含 Ctrl-C 主动停止）
    1  用法/参数错误
    2  前置检查失败（找不到可执行文件、权重或 mmproj）
    3  端口已被占用
    4  启动了但没能就绪（超时或进程早退）—— 此时会把日志尾部打出来
    5  --verify 有检查项未通过
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: 显式空代理的 opener：本文件所有 HTTP 探测都**直连本机**。
#:
#: 为什么必须显式写：Clash Verge / mihomo 这类工具开着时，urllib 会把系统代理
#: 自动套到 127.0.0.1 上。它只在注册表 ProxyOverride 恰好含 `<local>` 时才豁免，
#: 等于把「服务到底有没有就绪」的判断权交给代理软件的心情 —— 代理连不上本地端口
#: 会回 502，于是「模型没起来」被伪装成「看不懂的 502」。
#: 2026-10-01 实测过这条链：直连失败、经代理 502，而 llama-server 自己的日志里
#: 根本没有那批请求。
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# ---------------------------------------------------------------------------
# 默认值 —— 与 scripts/serve_model.sh 第 44~64 行逐项对齐。
# 每一项的「为什么是这个数」都写在那边的注释里（显存实测、-np 3 的推导过程、
# 缓存策略的勘误），这里不重复，只声明同一份事实。
# ---------------------------------------------------------------------------
DEFAULT_LLAMA_DIRS = (
    "E:/smart_hospital/tools/llama-bin-cuda",   # Windows / Python 视角
    "/e/smart_hospital/tools/llama-bin-cuda",   # Git Bash 视角
)
DEFAULT_MODEL = "E:/smart_hospital/models/gguf/Qwen2.5-VL-7B-SFT-Q4_K_M.gguf"
DEFAULT_MMPROJ = "E:/smart_hospital/models/gguf/mmproj-Qwen2.5-VL-7B-SFT-F16.gguf"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = "8080"
DEFAULT_CTX = "32768"
DEFAULT_SLOTS = "3"
DEFAULT_NGL = "20"
DEFAULT_THREADS = "12"
DEFAULT_NO_CACHE_PROMPT = "1"   # 1 = 禁用前缀缓存（见 sh 脚本的勘误与处置）

#: llama-server 忽略请求里的 model 字段（只服务 -m 那一个权重），
#: 这里仅用于让 --verify 的请求与主程序实际下发的形状一致。
FALLBACK_MODEL_NAME = "qwen25vl-sft:7b"

EXIT_USAGE = 1
EXIT_PREFLIGHT = 2
EXIT_PORT_BUSY = 3
EXIT_NOT_READY = 4
EXIT_VERIFY_FAILED = 5

LINE = "-" * 74


# ---------------------------------------------------------------------------
# 输出：中文横幅在 zh-CN 的 CMD 里是 cp936，写不出来的字符不能让它崩
# ---------------------------------------------------------------------------
def say(msg: str = "") -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(str(msg).encode(enc, "replace").decode(enc, "replace"), flush=True)


def tail_lines(path: Path, n: int = 25) -> str:
    if not path.is_file():
        return f"（日志文件还不存在：{path}）"
    text = path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.splitlines()[-n:])


# ---------------------------------------------------------------------------
# 选项解析
# ---------------------------------------------------------------------------
def env_or(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def resolve_binary(raw_dir: str) -> tuple[Path | None, list[Path]]:
    """按 llama-server.exe → llama-server 的顺序在候选目录里找可执行文件。

    返回 (找到的路径 or None, 找过的路径清单)。清单要能原样打印给用户看，
    否则「找不到 llama-server」这句话是没法处理的 —— 用户不知道去哪找。
    """
    dirs = [Path(raw_dir)] if raw_dir else [Path(p) for p in DEFAULT_LLAMA_DIRS]
    tried: list[Path] = []
    for d in dirs:
        for name in ("llama-server.exe", "llama-server"):
            candidate = d / name
            tried.append(candidate)
            if candidate.is_file():
                return candidate, tried
    return None, tried


def port_holder_pid(port: str) -> str | None:
    """best-effort：从 netstat 里捞出占用该端口的 PID。拿不到就返回 None。

    刻意用 text=True 交给 Python 解码：本机 netstat 输出是 cp936，
    用 bytes 自己 decode("utf-8") 会在这里抛异常（之前踩过）。
    """
    try:
        out = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True,
            errors="replace", timeout=15,
        ).stdout
    except Exception:  # noqa: BLE001 - 纯诊断信息，拿不到就算了
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0].upper() == "TCP" and parts[-2].upper() == "LISTENING":
            if parts[1].endswith(f":{port}"):
                return parts[-1]
    return None


def port_open(host: str, port: str, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def read_env_file(key: str) -> str | None:
    """从项目根的 .env 里读一个键。只做「KEY=VALUE」这一层，够用即可。"""
    path = ROOT / ".env"
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip() == key:
            return v.strip()
    return None


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def http_json(url: str, timeout: float = 5.0) -> tuple[int, dict]:
    with _NO_PROXY_OPENER.open(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", "replace"))


def http_post_json(url: str, payload: dict, timeout: float = 180.0) -> tuple[int, dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", "replace"))


def data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------
def build_command(
    binary: Path, *, model: str, mmproj: str, ctx: str, slots: str, ngl: str,
    threads: str, cache_prompt: bool, host: str, port: str,
) -> list[str]:
    """拼 llama-server 的命令行 —— 开关与顺序都对齐 serve_model.sh 第 169~176 行。"""
    cmd = [
        str(binary),
        "-m", str(model),
        "--mmproj", str(mmproj),
        "-c", str(ctx), "-np", str(slots),
        "-ngl", str(ngl), "-t", str(threads),
        "-ctk", "q8_0", "-ctv", "q8_0",
    ]
    if not cache_prompt:
        cmd.append("--no-cache-prompt")
    cmd += ["--host", host, "--port", str(port)]
    return cmd


def wait_ready(
    proc: subprocess.Popen, host: str, port: str, timeout: float
) -> tuple[str, int | None]:
    """等 /health 返回 ok。

    返回 ("ready", None) / ("exited", 退出码) / ("timeout", None)。
    进程早退要单独识别出来：那种情况下等满超时是纯浪费，
    而且用户真正需要的是「它为什么一起就死了」。
    """
    started = time.time()
    last_tick = 0.0
    while True:
        rc = proc.poll()
        if rc is not None:
            return "exited", rc
        if time.time() - started > timeout:
            return "timeout", None
        try:
            with _NO_PROXY_OPENER.open(f"http://{host}:{port}/health", timeout=3) as resp:
                body = resp.read().decode("utf-8", "replace")
            if '"ok"' in body:
                return "ready", None
        except Exception:  # noqa: BLE001 - 端口还没起 / 500 都算「没就绪」
            pass
        if time.time() - last_tick > 5:
            last_tick = time.time()
            say(f"    等待模型加载 {int(time.time() - started):>3}s ..."
                f"（首次加载本机实测约 20~40s，含 1.35GB mmproj）")
        time.sleep(2)


def report_runtime(host: str, port: str, log_path: Path) -> bool:
    """就绪后立刻报一次「跑的是哪个权重、mmproj 有没有真加载」。

    打印的是服务**自己报**的值（/props 与日志），不是我传进去的参数 ——
    参数对不代表加载对（例如老的实例还占着端口时，参数是新的但服务是旧的）。
    """
    ok = True
    try:
        _, props = http_json(f"http://{host}:{port}/props", timeout=8)
    except Exception as exc:  # noqa: BLE001
        say(f"  [警告] /props 读不到：{type(exc).__name__}: {exc}")
        return False

    model_path = str(props.get("model_path", "?"))
    ftype = str(props.get("model_ftype", "?"))
    slots = props.get("total_slots", "?")
    n_ctx = props.get("default_generation_settings", {}).get("n_ctx", "?")
    vision = props.get("modalities", {}).get("vision")

    say(f"  权重     : {model_path}")
    say(f"  量化     : {ftype}  | slot 数: {slots}  | 每 slot 上下文: {n_ctx}")
    say(f"  视觉能力 : modalities.vision = {vision}")

    expected = Path(env_or("MODEL", DEFAULT_MODEL)).name
    if Path(model_path).name != expected:
        say(f"  [警告] 加载的权重与期望不一致：期望 {expected}")
        ok = False

    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    mmproj_line = next(
        (ln for ln in log_text.splitlines() if "loaded multimodal model" in ln), None
    )
    if mmproj_line:
        say(f"  mmproj   : {mmproj_line.split('model,')[1].strip().strip(chr(39))}"
            if "model," in mmproj_line else f"  mmproj   : {mmproj_line.strip()}")
    else:
        say("  [警告] 日志里没有 'loaded multimodal model' —— mmproj 可能没加载")
        ok = False

    if vision is not True:
        say("  [警告] modalities.vision 不是 True —— 多模态能力不可用")
        ok = False
    return ok


# ---------------------------------------------------------------------------
# --verify：对「已经在跑的服务」做只读核验（不改任何状态）
# ---------------------------------------------------------------------------
def run_verify(args: argparse.Namespace) -> int:
    host, port = args.host, str(args.port)
    log_path = Path(args.log)
    expected_model = Path(args.model).name
    expected_mmproj = Path(args.mmproj).name
    model_name = read_env_file("MAIN_MODEL_NAME") or FALLBACK_MODEL_NAME

    say(LINE)
    say(f" llama-server 运行核验   http://{host}:{port}")
    say(LINE)

    failures: list[str] = []

    # 1) 端口
    listening = port_open(host, port)
    say(f"  [{'OK ' if listening else 'FAIL'}] 1/5 端口监听")
    if not listening:
        failures.append("端口未监听 —— 服务没在跑，或跑在别的端口")

    if not listening:
        say(LINE)
        say(f" 结论：未通过（{len(failures)} 项）")
        return EXIT_VERIFY_FAILED

    # 2) /health
    health_ok = False
    try:
        _, health = http_json(f"http://{host}:{port}/health", timeout=8)
        health_ok = str(health.get("status", "")).lower() == "ok"
        say(f"  [{'OK ' if health_ok else 'FAIL'}] 2/5 /health -> {health}")
    except Exception as exc:  # noqa: BLE001
        say(f"  [FAIL] 2/5 /health 异常：{type(exc).__name__}: {exc}")
    if not health_ok:
        failures.append("/health 未返回 ok")

    # 3) 权重身份（服务自报）
    props: dict = {}
    try:
        _, props = http_json(f"http://{host}:{port}/props", timeout=8)
    except Exception as exc:  # noqa: BLE001
        say(f"  [FAIL] 3/5 /props 异常：{type(exc).__name__}: {exc}")
        failures.append("/props 读不到，无法确认加载的权重")
    if props:
        actual_model = Path(str(props.get("model_path", ""))).name
        match = actual_model == expected_model
        say(f"  [{'OK ' if match else 'FAIL'}] 3/5 权重 = {actual_model}")
        say(f"         量化 = {props.get('model_ftype')} | slot = {props.get('total_slots')}"
            f" | 每 slot 上下文 = {props.get('default_generation_settings', {}).get('n_ctx')}")
        if not match:
            failures.append(f"权重不符：实际 {actual_model} / 期望 {expected_model}")

        # 4) mmproj（两个独立证据：日志行 + modalities.vision）
        vision = props.get("modalities", {}).get("vision")
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        mmproj_lines = [ln for ln in log_text.splitlines() if "loaded multimodal model" in ln]
        mmproj_actual = (
            mmproj_lines[-1].split("model,")[1].strip().strip("'\"") if mmproj_lines else None
        )
        mmproj_match = bool(mmproj_actual) and Path(mmproj_actual).name == expected_mmproj
        ok4 = mmproj_match and vision is True
        say(f"  [{'OK ' if ok4 else 'FAIL'}] 4/5 mmproj = {mmproj_actual or '（日志中未找到）'}")
        say(f"         期望 {expected_mmproj} | modalities.vision = {vision}")
        if not mmproj_match:
            failures.append(f"mmproj 不符或未加载：{mmproj_actual}")
        if vision is not True:
            failures.append("modalities.vision 不是 True")

    # 5) 真实推理
    if not args.no_infer:
        if args.image:
            image_path = Path(args.image)
            if not image_path.is_file():
                say(f"  [FAIL] 5/5 测试图不存在：{image_path}")
                failures.append(f"测试图不存在：{image_path}")
            else:
                content = [
                    {"type": "text", "text": "这张图主要是什么颜色？只回答颜色。"},
                    {"type": "image_url", "image_url": {"url": data_uri(image_path)}},
                ]
                _infer_once(host, port, model_name, content, failures,
                            label=f"5/5 真实推理（带图 {image_path.name}）")
        else:
            _infer_once(
                host, port, model_name,
                "请只回答一个词：你好。",
                failures, label="5/5 真实推理（纯文本）",
            )
    else:
        say("  [SKIP] 5/5 真实推理（--no-infer）")

    say(LINE)
    if failures:
        say(f" 结论：**未通过**（{len(failures)} 项）")
        for item in failures:
            say(f"   - {item}")
        return EXIT_VERIFY_FAILED
    say(" 结论：**通过** —— 推理引擎与主程序的接口可用")
    return 0


def _infer_once(
    host: str, port: str, model_name: str, content, failures: list[str], *, label: str
) -> None:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 32,
        "temperature": 0,
    }
    started = time.perf_counter()
    try:
        _, data = http_post_json(
            f"http://{host}:{port}/v1/chat/completions", payload, timeout=300
        )
    except Exception as exc:  # noqa: BLE001
        say(f"  [FAIL] {label}：{type(exc).__name__}: {exc}")
        failures.append(f"{label} 请求失败：{type(exc).__name__}")
        return
    elapsed = time.perf_counter() - started
    try:
        text = data["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001
        text = json.dumps(data, ensure_ascii=False)[:300]
    usage = data.get("usage", {})
    say(f"  [OK ] {label}")
    say(f"         用时 {elapsed:.2f}s | 输入 {usage.get('prompt_tokens')} token"
        f" | 输出 {usage.get('completion_tokens')} token")
    say(f"         回复：{text.strip()[:120]!r}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="serve_model.py",
        description="启动 llama-server（与 scripts/serve_model.sh 等价，Windows/PyCharm 友好）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="环境变量覆盖名与 serve_model.sh 一致："
               "LLAMA_DIR / MODEL / MMPROJ / HOST / PORT / CTX / SLOTS / NGL / THREADS /"
               " LOG / NO_CACHE_PROMPT",
    )
    ap.add_argument("--llama-dir", default=env_or("LLAMA_DIR", ""),
                    help="llama-server 所在目录（默认自动在 E:/smart_hospital/tools/llama-bin-cuda 找）")
    ap.add_argument("-m", "--model", default=env_or("MODEL", DEFAULT_MODEL))
    ap.add_argument("--mmproj", default=env_or("MMPROJ", DEFAULT_MMPROJ))
    ap.add_argument("--host", default=env_or("HOST", DEFAULT_HOST))
    ap.add_argument("--port", default=env_or("PORT", DEFAULT_PORT))
    ap.add_argument("-c", "--ctx", default=env_or("CTX", DEFAULT_CTX))
    ap.add_argument("-np", "--slots", default=env_or("SLOTS", DEFAULT_SLOTS))
    ap.add_argument("-ngl", "--ngl", default=env_or("NGL", DEFAULT_NGL))
    ap.add_argument("-t", "--threads", default=env_or("THREADS", DEFAULT_THREADS))
    ap.add_argument("--log", default=env_or("LOG", str(ROOT / "logs" / "llama-server.log")))
    ap.add_argument("--ready-timeout", type=float, default=300.0,
                    help="启动后等待 /health 的秒数上限（默认 300）")
    ap.add_argument("--no-wait", action="store_true",
                    help="不等就绪就返回（CI 用；仍会打印 PID）")

    cache = ap.add_mutually_exclusive_group()
    cache.add_argument("--cache-prompt", dest="cache_prompt", action="store_true",
                       help="启用提示词前缀缓存（默认关闭，见 serve_model.sh 的勘误）")
    cache.add_argument("--no-cache-prompt", dest="cache_prompt", action="store_false",
                       help="禁用提示词前缀缓存（默认）")
    ap.set_defaults(cache_prompt=None)

    ap.add_argument("--verify", action="store_true",
                    help="只做只读核验（不改任何状态）：端口 / /health / 权重 / mmproj / 真实推理")
    ap.add_argument("--no-infer", action="store_true",
                    help="--verify 时跳过真实推理那一步")
    ap.add_argument("--image", default=None,
                    help="--verify 时改用这张图做一次多模态推理（验证视觉通路）")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cache_prompt is None:
        args.cache_prompt = env_or("NO_CACHE_PROMPT", DEFAULT_NO_CACHE_PROMPT) != "1"

    if args.verify:
        return run_verify(args)

    # ---- 前置检查：三个文件都得在，缺哪个说哪个 ----
    binary, tried = resolve_binary(args.llama_dir)
    if binary is None:
        say("[错误] 找不到 llama-server 可执行文件")
        say("       找过：")
        for p in tried:
            say(f"         {p}")
        say("       处理：LLAMA_DIR=<你的 llama.cpp 目录> 重新运行")
        return EXIT_PREFLIGHT

    # 端口来源要写清楚。这里踩过一次：PyCharm 的 main 运行配置勾了 EnvFile 加载
    # `.env`，而 `.env` 里的 `PORT=8000` 是 **FastAPI 的**端口 —— 环境变量优先级
    # 高于默认值，于是 llama-server 会跑去抢 8000。本脚本与 serve_model.sh 一样
    # 把 PORT 当可覆盖项（这是"为了兼容而保留"的行为），所以只能显式告警。
    argv_used = list(sys.argv[1:] if argv is None else argv)
    if "--port" in argv_used:
        port_source = "命令行 --port"
    elif os.environ.get("PORT"):
        port_source = "环境变量 PORT（**注意它不是给本脚本的**，见下方告警）"
    else:
        port_source = f"脚本默认值 {DEFAULT_PORT}"
    app_port = read_env_file("PORT")
    if app_port and str(args.port) == app_port:
        say(f"[警告] 目标端口 {args.port} 与 .env 里的 PORT 相同 —— 那是 FastAPI 的端口，"
            f"llama-server 不该和主程序抢同一个端口。")
        say("       处理：去掉运行配置里的 EnvFile/.env，或用 --port 8080 显式指定。")

    model_path = Path(args.model)
    if not model_path.is_file():
        say(f"[错误] 找不到权重文件：{model_path}")
        say("       处理：MODEL=<gguf 路径> 重新运行")
        return EXIT_PREFLIGHT

    mmproj_path = Path(args.mmproj)
    if not mmproj_path.is_file():
        say(f"[错误] 找不到 mmproj（视觉塔）：{mmproj_path}")
        say("       处理：MMPROJ=<mmproj 路径> 重新运行。")
        say("       注意：没有它不是「少个功能」，是主 Agent 的识图能力直接不可用。")
        return EXIT_PREFLIGHT

    # ---- 端口占用：先挡住，别让第二个实例报一句难懂的 bind 失败 ----
    if port_open(args.host, str(args.port)):
        pid = port_holder_pid(str(args.port))
        say(f"[错误] 端口 {args.port} 已被占用"
            + (f"（PID {pid}）" if pid else "")
            + " —— 先停掉旧进程，或 PORT=8081 换端口")
        say("       提示：确认那个进程是不是 llama-server 再动手；"
            "本机上 ollama 自带的 llama-server.exe 也在跑（监听随机端口，不是 8080）。")
        return EXIT_PORT_BUSY

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(
        binary,
        model=str(model_path), mmproj=str(mmproj_path),
        ctx=args.ctx, slots=args.slots, ngl=args.ngl, threads=args.threads,
        cache_prompt=args.cache_prompt, host=args.host, port=str(args.port),
    )

    say(LINE)
    say(" 启动 llama-server")
    say(f"  可执行   : {binary}")
    say(f"  权重     : {model_path}")
    say(f"  mmproj   : {mmproj_path}")
    say(f"  监听     : http://{args.host}:{args.port}  (OpenAI 兼容: /v1)  ← 端口来源: {port_source}")
    say(f"  上下文   : 共 {args.ctx} token / {args.slots} slot"
        f" = 每 slot {int(args.ctx) // int(args.slots)} token")
    say(f"  显卡层数 : {args.ngl}  |  线程: {args.threads}"
        f"  |  缓存: {'关闭' if not args.cache_prompt else '开启'}")
    say(f"  日志     : {log_path}")
    say(LINE)

    # 日志按 serve_model.sh 的口径**覆盖写**（`>` 语义），保持两个入口行为一致。
    # 用 with 打开后交给 Popen，父进程持着句柄直到退出，子进程一直能写。
    log_fh = log_path.open("w", encoding="utf-8", errors="replace")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(binary.parent),      # 让 Windows 从 exe 所在目录找 CUDA 的 dll
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
    except Exception as exc:  # noqa: BLE001
        log_fh.close()
        say(f"[错误] 启动失败：{type(exc).__name__}: {exc}")
        return EXIT_NOT_READY

    say(f"  PID = {proc.pid}（记下它：停止用 taskkill /F /PID {proc.pid}）")

    if args.no_wait:
        say("  已按 --no-wait 直接返回，服务仍在后台加载。")
        return 0

    try:
        status, rc = wait_ready(proc, args.host, str(args.port), args.ready_timeout)
        if status == "exited":
            say(f"[错误] 进程启动后立刻退出（退出码 {rc}）——日志尾部：")
            say(LINE)
            say(tail_lines(log_path, 30))
            say(LINE)
            return EXIT_NOT_READY
        if status == "timeout":
            say(f"[错误] 等了 {args.ready_timeout:.0f}s 仍未就绪 —— 日志尾部：")
            say(LINE)
            say(tail_lines(log_path, 30))
            say(LINE)
            say("       常见原因：显存不足（先关掉别的占显存程序）、"
                "权重/mmproj 路径不对、端口被别的进程先绑走。")
            return EXIT_NOT_READY

        say(f"  就绪（/health = ok）")
        say(LINE)
        say(" 服务自检（以下数值来自服务自身，不是启动参数）")
        report_runtime(args.host, str(args.port), log_path)
        say(LINE)
        say(" llama-server 已在运行。停止：Ctrl-C，或 taskkill /F /PID "
            f"{proc.pid}")
        say(LINE)

        try:
            proc.wait()
        except KeyboardInterrupt:
            say("收到 Ctrl-C，正在停止 llama-server ...")
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            say("已停止。")
        return 0
    finally:
        log_fh.close()


if __name__ == "__main__":
    sys.exit(main())
