#!/usr/bin/env python3
"""llama-server 槽位挂死看门狗（2026-10-01，现场故障驱动）。

为什么需要它
------------
2026-09-30 20:18:40 的一次追问里，routing 请求（提示词 4120 字）在劣化态
（decode 1.95 tok/s）跑不完 120 秒，客户端超时取消。llama-server 只打印了
`srv stop: cancel task, id_task = 13280`，**没有中断在跑的生成**
（上游 ggml-org/llama.cpp#11414：cancel 只是收到并打印，生成继续到自然结束），
该槽位被一直占着。实测此后连续 8 个请求（2 次 routing 重试 + 3 个专科 +
MCP 重试）**一个都没被 launch**（日志里 `launch_slot_` 计数停在 179 不动），
逐个耗光自己的超时 ⇒ 用户看到「完全卡住」10 分 43 秒后手动停掉。

挂死判据（三条同时成立，全部来自日志，不做任何主动探测）
--------------------------------------------------------
1. 存在某个 task：出现过 `cancel task`，且此后**没有**它的 `release:`；
2. 从它的 cancel 到现在已超过 `--grace` 秒（默认 120，等于客户端超时）；
3. cancel 之后**没有任何** `launch_slot_`（= 服务端再没服务过任何请求）。

单独任一条都会误报：
- 只有 1 ⇒ 正常取消（服务端会紧接着 release）；
- 只有 3 ⇒ 只是空闲；
- 只有 2 ⇒ 与挂死无关。
健康的空闲服务端三条都不成立（所有 task 都有 release）。

用法
----
    # 只体检、不动手（默认；退出码 0=健康 1=发现挂死 2=服务未运行）
    python scripts/llama_watchdog.py

    # 守护：发现挂死就重启 llama-server（推荐放到单独窗口常驻）
    python scripts/llama_watchdog.py --loop 20 --apply

    # 服务没起来时也顺手拉起（默认不动，避免打断「我就是要它停着」的意图）
    python scripts/llama_watchdog.py --apply --start-if-down

安全边界
--------
- 只认监听 `--port` 的进程，并用命令行（拿得到时）或映像名（拿不到时）确认它确实是
  我们自己的 llama-server；别人的进程一律不碰。识别不到就报「无法判定」而不是
  「服务没起」，避免误起第二个实例。
- 只有显式 `--apply` 才会 kill / 启动；不带 `--apply` 永远只报告。
- 两次重启之间有 `--cooldown` 秒冷却（默认 300），避免重启风暴。
- 动作全部追加写入 `logs/llama-watchdog.log`，可事后对账。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG = ROOT / "logs" / "llama-server.log"
ACTION_LOG = ROOT / "logs" / "llama-watchdog.log"

# llama.cpp 的日志时间戳是相对服务器启动的 `分.秒.毫秒.微秒`。
RE_LAUNCH = re.compile(r"^([\d.]+) .*launch_slot_: id\s+(\d+) \| task (\d+)")
RE_RELEASE = re.compile(r"^([\d.]+) .*release: id\s+(\d+) \| task (\d+)")
RE_CANCEL = re.compile(r"^([\d.]+) .*cancel task, id_task = (\d+)")


def _to_rel_minutes(ts: str) -> float:
    """把日志时间戳 `分.秒.毫秒[.微秒]` 转成「相对启动的分钟数」。"""
    parts = ts.split(".")
    minutes = int(parts[0])
    seconds = int(parts[1]) if len(parts) > 1 else 0
    millis = int(parts[2]) if len(parts) > 2 else 0
    return minutes + (seconds + millis / 1000.0) / 60.0


@dataclass
class Events:
    """一次解析的产物（纯数据，便于单测）。"""

    launched: dict[str, float] = field(default_factory=dict)   # task -> rel 分钟
    released: dict[str, float] = field(default_factory=dict)
    cancelled: dict[str, float] = field(default_factory=dict)
    last_ts: float = 0.0        # 日志最后一行的时间戳（rel 分钟）
    n_launch: int = 0


def parse_events(text: str) -> Events:
    """从日志文本里抽出 task 生命周期事件（纯函数，无 IO）。"""
    ev = Events()
    for line in text.splitlines():
        m = RE_LAUNCH.match(line)
        if m:
            ev.launched[m.group(3)] = _to_rel_minutes(m.group(1))
            ev.last_ts = max(ev.last_ts, _to_rel_minutes(m.group(1)))
            ev.n_launch += 1
            continue
        m = RE_RELEASE.match(line)
        if m:
            ev.released[m.group(3)] = _to_rel_minutes(m.group(1))
            ev.last_ts = max(ev.last_ts, _to_rel_minutes(m.group(1)))
            continue
        m = RE_CANCEL.match(line)
        if m:
            ev.cancelled[m.group(2)] = _to_rel_minutes(m.group(1))
            ev.last_ts = max(ev.last_ts, _to_rel_minutes(m.group(1)))
    return ev


def detect_stuck(ev: Events, now_rel: float, grace_seconds: float) -> dict | None:
    """挂死判据（见模块 docstring）。命中返回明细，否则 None。"""
    grace_min = grace_seconds / 60.0
    for task, cancel_ts in ev.cancelled.items():
        if task in ev.released:
            continue                      # 已正常释放 ⇒ 不是它
        if now_rel - cancel_ts < grace_min:
            continue                      # 还没超过宽限期 ⇒ 可能只是慢
        launched_after = [
            t for t, ts in ev.launched.items() if ts > cancel_ts and t != task
        ]
        if launched_after:
            continue                      # cancel 之后仍有请求被服务 ⇒ 服务端没死
        return {
            "task": task,
            "cancelled_at_rel_min": round(cancel_ts, 3),
            "stuck_seconds": round((now_rel - cancel_ts) * 60.0, 1),
            "grace_seconds": grace_seconds,
            "launches_total": ev.n_launch,
            "reason": (
                f"task {task} 在 {round((now_rel - cancel_ts) * 60.0)} 秒前被客户端取消，"
                "此后既没有它的 release，也没有任何新的 launch —— 槽位未释放，服务端已停止服务"
            ),
        }
    return None


# ---------------------------------------------------------------------------
# 进程 / 端口
# ---------------------------------------------------------------------------

def _run_capture(cmd: list[str], timeout: float) -> str:
    """跑外部命令并按**字节**取回输出再容错解码。

    为什么不能用 `text=True`：本机控制台代码页是 GBK（936），`netstat`/`wmic`
    的输出不是 UTF-8；用 `text=True` 会走 UTF-8 解码，抛
    `UnicodeDecodeError: byte 0xbb ...`，且该异常发生在 subprocess 的读取线程里
    ——主线程只会看到 `stdout = None`，然后在下游崩成
    `AttributeError: 'NoneType' object has no attribute 'splitlines'`（2026-10-01 实测）。
    """
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=timeout).stdout or b""
    except Exception:
        return ""
    return raw.decode("utf-8", errors="replace")


def listening_pids(port: int) -> list[int]:
    """返回监听 host:port 的 PID（Windows netstat；无匹配返回空）。"""
    out = _run_capture(["netstat", "-ano"], timeout=20)
    pids: list[int] = []
    for line in out.splitlines():
        if "LISTENING" not in line:
            continue
        parts = line.split()
        if len(parts) >= 5 and parts[1].endswith(f":{port}"):
            try:
                pids.append(int(parts[-1]))
            except ValueError:
                pass
    return sorted(set(pids))


def process_cmdline(pid: int) -> str:
    """取 PID 的命令行（用于确认「这确实是我们自己的 llama-server」）。

    ⚠ Windows 11 24H2（本机 build 26200）**已经移除 wmic**，调用会以
    `FileNotFoundError` 失败，`_run_capture` 吞掉异常后返回空串。
    2026-10-01 实测：`command -v wmic` 为空、`wmic process ...` 报
    `command not found`。所以「命令行取不到」是**正常情形**，不是异常，
    调用方必须走 `process_image_name` 降级 —— 否则本工具会恒定输出
    `verdict=server-not-running`，而 `--apply` 也永远不重启（纯摆设）。
    """
    out = _run_capture(
        ["wmic", "process", "where", f"ProcessId={pid}", "get", "CommandLine", "/value"],
        timeout=25,
    )
    return out.replace("\r", " ").replace("\n", " ").strip()


def process_image_name(pid: int) -> str:
    """取 PID 的映像名（tasklist）。命令行拿不到时的降级证据。

    tasklist 在 Win11 24H2 上仍然可用（实测），且 `llama-server.exe` 是 ASCII，
    即使控制台是 GBK 也不会被 `_run_capture` 的容错解码破坏。
    """
    out = _run_capture(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], timeout=20)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    if not lines:
        return ""
    return lines[0].split(",")[0].strip().strip('"').strip()


def looks_like_llama_server(cmdline: str, image_name: str) -> bool:
    """纯函数：命令行优先；没有命令行时退回映像名。

    为什么这里分两档而不是一刀切看映像名：**ollama 自带的推理 runner 也叫
    `llama-server.exe`**（路径在 `...\\Ollama\\lib\\ollama\\`，监听随机高位端口）。
    只看映像名会把别人的进程认成我们的。命令行里带得到完整路径时以它为准；
    退化到映像名时，「这个 PID 正监听我们配置的那个端口」这条事实仍然成立
    （调用方 `check_once` 的 pids 就是这么来的），所以两档合计是可靠的。
    """
    if cmdline:
        return "llama-server" in cmdline.lower()
    return image_name.strip().lower() in {"llama-server.exe", "llama-server"}


def process_identity(pid: int) -> tuple[bool, str]:
    """返回 (是否本项目的 llama-server, 证据来源)。证据来源会写进报告，便于排查。"""
    cmdline = process_cmdline(pid)
    image = process_image_name(pid)
    if cmdline:
        return looks_like_llama_server(cmdline, image), "cmdline"
    return looks_like_llama_server("", image), "image-name"


def is_llama_server(pid: int) -> bool:
    return process_identity(pid)[0]


def log_action(payload: dict) -> None:
    ACTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    payload = {"wall_time": time.strftime("%Y-%m-%d %H:%M:%S"), **payload}
    with ACTION_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def restart_server(args: argparse.Namespace, pids: list[int]) -> dict:
    """kill 掉旧进程并按项目的启动入口重新拉起。

    启动入口按扩展名分流，默认用 `scripts/serve_model.py`（**跨平台**、
    不依赖 Git Bash；Windows 上 `sh` 不一定在 PATH 上，用 .sh 会让重启静默失败）。
    传 `--serve-script .../serve_model.sh` 仍可按老方式走 shell。
    """
    killed: list[int] = []
    for pid in pids:
        if not is_llama_server(pid):
            continue
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, text=True, timeout=30)
            killed.append(pid)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"kill {pid} 失败：{exc}", "killed": killed}
    time.sleep(3)

    env = {**os.environ, "LOG": str(args.log)}
    if args.serve_script.suffix.lower() == ".py":
        cmd = [sys.executable, str(args.serve_script)]
    else:
        cmd = [args.shell, str(args.serve_script)]
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT), env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
        )
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"启动失败：{exc}", "killed": killed}
    return {"ok": True, "killed": killed, "launcher_pid": proc.pid}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="llama-server 槽位挂死看门狗（只读判据 + 可选重启）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--log", type=Path, default=DEFAULT_LOG, help="llama-server 日志路径")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--grace", type=float, default=120.0,
                   help="cancel 之后多久没 release 才算挂死（秒，默认 120）")
    p.add_argument("--tail-bytes", type=int, default=400_000, help="只解析日志尾部这么多字节")
    p.add_argument("--max-log-age", type=float, default=1800.0,
                   help="日志超过这么久没更新则跳过判定（秒）")
    p.add_argument("--apply", action="store_true", help="命中后真的重启（默认只报告）")
    p.add_argument("--start-if-down", action="store_true",
                   help="服务未运行也拉起（默认不动）")
    p.add_argument("--cooldown", type=float, default=300.0, help="两次重启的最小间隔（秒）")
    p.add_argument("--loop", type=float, default=0.0, help="守护间隔秒数；0=只体检一次")
    p.add_argument("--serve-script", type=Path, default=ROOT / "scripts" / "serve_model.py",
                   help="重启时用哪个入口（.py 走当前解释器，.sh 走 --shell）")
    p.add_argument("--shell", default=os.environ.get("SHELL_BIN", "sh"))
    p.add_argument("--json", action="store_true", help="以 JSON 输出体检结果")
    return p


def check_once(args: argparse.Namespace) -> tuple[int, dict]:
    """返回 (退出码, 报告)。0=健康 1=命中挂死 2=服务未运行 3=无法判定"""
    report: dict = {"port": args.port}

    pids = listening_pids(args.port)
    our_pids: list[int] = []
    evidence: dict[str, str] = {}
    for pid in pids:
        ok, source = process_identity(pid)
        if ok:
            our_pids.append(pid)
            evidence[str(pid)] = source
    report["listening_pids"] = pids
    report["llama_server_pids"] = our_pids
    report["identity_evidence"] = evidence

    if not our_pids:
        if pids:
            # 端口被占着，但不是我们认得出来的 llama-server —— **不能**当成
            # 「服务没起」去拉起第二个实例（会撞端口，症状更难查）。
            # 这条路径在 wmic 被移除、tasklist 又拿不到映像名时才会走到。
            report["verdict"] = "port-held-by-unidentified-process"
            report["pids_on_port"] = pids
            return 3, report
        report["verdict"] = "server-not-running"
        if args.apply and args.start_if_down:
            report["action"] = restart_server(args, [])
            log_action({"event": "start", **report["action"]})
            return 2, report
        return 2, report

    if not args.log.exists():
        report["verdict"] = "log-missing"
        return 3, report

    age = time.time() - args.log.stat().st_mtime
    report["log_age_seconds"] = round(age, 1)
    if age > args.max_log_age:
        report["verdict"] = "log-stale"
        return 3, report

    with args.log.open("rb") as fh:
        fh.seek(max(0, args.log.stat().st_size - args.tail_bytes))
        text = fh.read().decode("utf-8", errors="replace")

    ev = parse_events(text)
    # 锚定：假设「日志最后一行写在文件 mtime 那一刻」，据此把相对分钟换成墙钟。
    now_rel = ev.last_ts + age / 60.0
    report["launches_total"] = ev.n_launch
    report["unreleased_cancels"] = sorted(
        t for t in ev.cancelled if t not in ev.released
    )

    stuck = detect_stuck(ev, now_rel, args.grace)
    if not stuck:
        report["verdict"] = "healthy"
        return 0, report

    report["verdict"] = "stuck-slot"
    report["stuck"] = stuck

    if not args.apply:
        report["action"] = "report-only"
        log_action({"event": "detected", "mode": "report-only", **stuck})
        return 1, report

    # 冷却：避免重启风暴
    if ACTION_LOG.exists():
        recent = [
            json.loads(l) for l in ACTION_LOG.read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        restarts = [r for r in recent if r.get("event") == "restart" and r.get("ok")]
        if restarts:
            last = restarts[-1]["wall_time"]
            delta = time.time() - time.mktime(time.strptime(last, "%Y-%m-%d %H:%M:%S"))
            if delta < args.cooldown:
                report["action"] = {"ok": False, "skipped": "cooldown",
                                    "remaining_seconds": round(args.cooldown - delta, 1)}
                return 1, report

    result = restart_server(args, our_pids)
    report["action"] = result
    log_action({"event": "restart", **stuck, **result})
    return 1, report


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.loop and args.loop > 0:
        print(f"[watchdog] 守护模式：每 {args.loop:.0f}s 体检一次；"
              f"apply={args.apply} grace={args.grace:.0f}s", flush=True)
        while True:
            code, report = check_once(args)
            if code != 0:
                print(json.dumps(report, ensure_ascii=False), flush=True)
            time.sleep(args.loop)
    code, report = check_once(args)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"[watchdog] verdict={report.get('verdict')} "
              f"launches={report.get('launches_total', '-')} "
              f"unreleased_cancels={report.get('unreleased_cancels', '-')}"
              + (f"\n[watchdog] {report['stuck']['reason']}" if report.get("stuck") else ""))
        if "action" in report:
            print(f"[watchdog] action={json.dumps(report['action'], ensure_ascii=False)}")
    return 0 if code == 0 else code


if __name__ == "__main__":
    sys.exit(main())
