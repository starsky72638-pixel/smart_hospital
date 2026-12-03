"""一键启动：让 `backend/app/main.py` 成为**唯一**正式入口。

目标（用户口径）
----------------
在 PyCharm 里只点一次 `main.py` 的绿三角，系统自己完成：

    main.py
      -> 检查基础服务（MySQL / Ollama / Milvus，只读探测，不代管）
      -> 检查 / 启动 llama-server（Windows 本机进程，不走 Docker）
      -> 把**实际**端口写进模型客户端要读的环境变量
      -> 启动 FastAPI
      -> 打印一张 System Ready 横幅

退出时，**只**清理「本进程自己启动的」llama-server；
别人（用户手工起的、Ollama 内部的 runner）一个都不许动。

为什么需要这个文件，而不是把逻辑塞进 main.py
--------------------------------------------
main.py 里那段 `sys.path` 引导必须在 `import app.config` **之前**跑完，
而模型端点（`settings.main_model.base_url`）是在 `app.config` 被导入的那一刻
就固化进冻结 dataclass 的。于是「llama-server 到底跑在哪个端口」必须在
**导入 app.config 之前**就定死，否则端口回退（8080 被占 -> 8090）改了端口
也传不到模型客户端去——那正是本项目最怕的「配置读起来是真的」类缺陷。

所以顺序被刻意设计成：

    main.py 模块级
      -> service_manager.bootstrap()   # 定端口 + 拉起 llama-server + 写环境变量
      -> import app.config             # 此时读到的 BASE_URL 已经是真实端口
      -> 构造 FastAPI app
      -> lifespan: 依赖检查 + 横幅
      -> 退出: 清理自己启动的 llama-server

两个必须守住的边界
------------------
1. **本模块不得导入 `app.config`**。它一被导入，settings 就冻结了，
   环境变量再写也没用。本模块读 .env 用的是自己那份极简解析（与
   `scripts/serve_model.py::read_env_file` 同口径），不碰 settings。
2. **本模块不得导入 `app.services` 包**。`app/services/__init__.py` 会把
   agent_service -> graph -> app.config 整条链拉起来，同样会提前冻结 settings。
   所以它是个**顶层模块**（`app/service_manager.py`），不是 `app/services/x.py`。

llama-server 的启动参数表
------------------------
参数（权重 / mmproj / ctx / slots / ngl / threads / 缓存开关）一律**复用**
`scripts/serve_model.py` 里那份，不在这里复制第二份。原因见那个文件的
docstring：「改一个必须同步改另一个」是已知隐患，import 掉它就没有第二处真相。
`scripts/serve_model.py` 因此保留为底层工具（可单独跑、可 --verify），
但**不再是普通用户启动系统所必须执行的步骤**。

代理
----
本模块所有 HTTP 探测都显式使用**空 ProxyHandler**。理由与
`app/models/providers.py` 里那段注释完全同源：Clash Verge 之类会把系统代理
套到 127.0.0.1 上，代理连不上本地端口就回 502，把「服务没起来」伪装成
「看不懂的 502」。探测必须直连，否则启动阶段的健康检查本身就是不可靠的。
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径（本文件：backend/app/service_manager.py）
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent            # backend/app
BACKEND_DIR = APP_DIR.parent                         # backend/
PROJECT_ROOT = BACKEND_DIR.parent                    # 项目根
ENV_FILE = PROJECT_ROOT / ".env"
SERVE_MODEL_PY = PROJECT_ROOT / "scripts" / "serve_model.py"
LLAMA_LOG = PROJECT_ROOT / "logs" / "llama-server.log"

LINE = "=" * 64
THIN = "-" * 64

# ---------------------------------------------------------------------------
# 端口回退策略
# ---------------------------------------------------------------------------
#: 用户指定的邻近端口搜索顺序（llama-server）。**顺序即优先级**，不要重排：
#: 先 ±10 的小步，再逐步扩大，保证「换到的端口」永远挨着默认端口，好记。
LLAMA_PORT_CANDIDATES: tuple[int, ...] = (8080, 8090, 8070, 8100, 8060, 8110, 8050, 8120)
#: FastAPI 的邻近端口顺序（同样由用户指定）。
FASTAPI_PORT_CANDIDATES: tuple[int, ...] = (8000, 8010, 7990, 8020, 7980, 8030, 7970, 8040)

#: 邻近搜索的通用扩展步长（显式候选穷尽之后的兜底）。
_NEIGHBOUR_STEP = 10
_NEIGHBOUR_SPAN = 12

#: 本进程「自己的」llama-server 记录。None = 没有（或已清理）。
_OWNED: "OwnedLlama | None" = None
#: 启动计划（bootstrap 产出，lifespan 消费）。
_PLAN: "LlamaPlan | None" = None
#: Job Object 句柄。**必须保持存活**：句柄一关，子进程会被系统连带结束。
_JOB_HANDLE: object | None = None
#: FastAPI 最终使用的端口（main() 里决定，横幅里显示）。
_FASTAPI_PORT: int | None = None
#: 退出清理是否已经执行过（避免 lifespan 与 atexit 各报一次）。
_CLEANUP_DONE = False


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def say(msg: str = "") -> None:
    """打印一行启动信息。

    这里不用 `app.logging_config` 的 logger：本模块的执行时机早于日志系统就绪
    （而且导入它会拉进 app.config）。启动横幅是「给人看的控制台 UX」，
    落盘日志由 main.py 在 lifespan 里补一条摘要即可。

    Windows 控制台的 cp936 写不出的字符不能让启动直接炸掉。
    """
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(str(msg).encode(enc, "replace").decode(enc, "replace"), flush=True)


# ---------------------------------------------------------------------------
# 配置读取（不经过 app.config）
# ---------------------------------------------------------------------------
def _env_or_dotenv(key: str, default: str = "") -> str:
    """按 `load_dotenv` 的语义取值：**环境变量优先**，其次 .env，最后默认值。

    必须与 `app.config` 看到的取值一致，否则会出现「bootstrap 按 A 决策、
    settings 按 B 运行」的分裂。`load_dotenv` 默认 `override=False`，
    即已存在的环境变量不会被 .env 覆盖——这里复刻的正是这一条。
    """
    value = os.environ.get(key)
    if value not in (None, ""):
        return value.strip()
    return _read_env_file(key) or default


def _read_env_file(key: str) -> str | None:
    """从项目根 .env 里读一个键（只处理 `KEY=VALUE` 这一层）。"""
    if not ENV_FILE.is_file():
        return None
    for line in ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip() == key:
            return v.strip()
    return None


def _env_flag(key: str, default: bool) -> bool:
    raw = _env_or_dotenv(key, "").lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def resolve_base_url() -> str:
    """解析「主模型实际会用的 base_url」。

    与 `config/__init__.py::_build_model_role` 的优先级保持一致：
    角色级 `*_BASE_URL` > 全局 `MODEL_BASE_URL` > 供应商预设。
    只解析到「主模型」这一层就够——llama-server 是本机唯一的那一个进程，
    两个角色指向同一个端点。
    """
    for key in ("MAIN_MODEL_BASE_URL", "SPECIALIST_MODEL_BASE_URL", "MODEL_BASE_URL"):
        value = _env_or_dotenv(key, "")
        if value:
            return value
    if _env_or_dotenv("MODEL_PROVIDER", "qwen").lower() == "llamacpp":
        return "http://127.0.0.1:8080/v1"
    return ""


def split_base_url(url: str) -> tuple[str, int] | None:
    """把 base_url 拆成 (host, port)。解析不出来就返回 None。

    ⚠ 只在 `MODEL_PROVIDER=llamacpp` 时被调用，所以这里认定「base_url 一定
    指向本机 llama-server」。仍然要防御性解析：用户把 base_url 写成远端地址时
    必须能识别出来并**拒绝代管**，而不是傻乎乎地在本机 8080 起一个。
    """
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if not parts.hostname:
        return None
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return parts.hostname, int(port)


# ---------------------------------------------------------------------------
# 网络探测（全部直连，绕开系统代理）
# ---------------------------------------------------------------------------
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
"""显式空代理的 opener。

等价于「不管系统代理/环境变量怎么写，这些请求都直连」。httpx 不做 localhost
豁免，urllib 也只在注册表 ProxyOverride 恰好含 `<local>` 时才豁免——依赖那种
隐式豁免正是上一轮 502 的成因，这里改成显式。
"""


def no_proxy_opener() -> urllib.request.OpenerDirector:
    """给同进程的其他模块复用（serve_model.py 的 --verify 也走这条腿）。"""
    return _NO_PROXY_OPENER


def http_get_json(url: str, timeout: float = 3.0) -> tuple[int, dict]:
    with _NO_PROXY_OPENER.open(url, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8", "replace"))


def tcp_open(host: str, port: int, timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def port_free(host: str, port: int) -> bool:
    """端口是否「自己还能绑上去」。

    用真正 bind 而不是 `tcp_open`：一个处于 TIME_WAIT 或被独占的端口，
    连不上（tcp_open 说"空闲"）但 uvicorn/llama-server 也绑不上。
    只有 bind 成功才代表这个端口真的可用。

    Windows 上不设 SO_REUSEADDR —— 那会让本函数把别人 LISTENING 的端口
    也判成"可用"（Windows 的 SO_REUSEADDR 语义与 Linux 不同，属于真正的抢占）。

    ⚠ POSIX 上必须设（2026-10-21 线上实测）
    --------------------------------------
    服务重启后，旧连接会在 `8080` 上留下 TIME_WAIT。不带 SO_REUSEADDR 的
    bind 遇到 TIME_WAIT 会直接报 EADDRINUSE，而 asyncio 建监听套接字时是
    **默认打开**这个选项的——于是这里的判定比真正启动更严格，把
    「uvicorn 明明能绑」的端口报成占用，服务静默改用 8090，防火墙却只放通
    8080，外网看到的就是「服务没了」。这里跟着打开，判定才和实际启动一致。
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        if os.name == "posix":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, int(port)))
            return True
        except OSError:
            return False


def pid_owning_port(port: int) -> str | None:
    """从 netstat 里捞出占用该端口的 PID（best-effort，纯诊断用）。

    刻意不依赖 PowerShell/CIM：这台机器上已经踩过两次「工具不存在/权限不足」
    （wmic 在 Win11 24H2 被移除、CIM 查询在部分会话下静默返回空）。
    netstat 是唯一一直在的。
    """
    return listening_ports().get(port)


def _parse_proc_net_tcp(lines) -> set[int]:
    """解析 `/proc/net/tcp` 或 `/proc/net/tcp6` 的行，返回处于 LISTEN 的端口。

    行格式（列以空白分隔）：

        sl  local_address rem_address   st ...
         0: 00000000:1F90 00000000:0000 0A ...

    第 2 列 `local_address` 是 `地址:端口`，端口为**十六进制**；第 4 列 `st`
    为 `0A`（十六进制 10）时表示 LISTEN。抽成纯函数是为了能脱离 Linux
    用固定样例行做单测——线上这条路径一旦判错，表现是「服务静默换端口」，
    排查成本极高，必须能验证。
    """
    ports: set[int] = set()
    for line in lines:
        parts = line.split()
        if len(parts) < 4 or parts[3].upper() != "0A":
            continue
        _, _, port_hex = parts[1].rpartition(":")
        try:
            ports.add(int(port_hex, 16))
        except ValueError:
            continue
    return ports


def _listening_ports_proc() -> dict[int, str]:
    """Linux 下从 `/proc/net/tcp{,6}` 取 LISTEN 端口。

    返回 `{端口: ""}`：`/proc` 里没有 PID，而 PID 只用于日志展示，
    不影响任何判定，留空比去扫 `/proc/*/fd` 更划算。
    """
    ports: set[int] = set()
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, "r", encoding="ascii", errors="replace") as fh:
                next(fh, None)          # 表头
                ports |= _parse_proc_net_tcp(fh)
        except OSError:
            continue
    return {port: "" for port in ports}


def listening_ports() -> dict[int, str]:
    """一次抓全：`{端口: PID}`，只收 LISTENING 状态。

    ⚠ 为什么不能只看 `port_free`（2026-10-01 实测）
    --------------------------------------------
    Windows 允许**同号不同址**并存：docker 的 `com.docker.backend` 占着
    `0.0.0.0:8000`（Milvus 的 attu），而 `127.0.0.1:8000` 仍然能被别人绑上——
    于是同一个端口号上住了两个服务，`http://127.0.0.1:8000` 打到 FastAPI、
    `http://localhost:8000` 解析成 `::1` 打到 attu。
    「能绑上」因此**不等于**「这个端口号是干净的」，必须再叠一层
    「有没有任何人在这个端口号上 LISTENING」。判定顺序见 `port_available`。

    ⚠ Linux 上没有 `LISTENING`（2026-10-21 线上实测）
    ------------------------------------------------
    本函数原先只解析 Windows `netstat -ano` 的 `LISTENING` 行。Ubuntu 上
    状态列写作 `LISTEN`、列数也不同，于是每一行都被跳过、永远返回空 dict——
    等于「有没有人监听」这层判定在 Linux 上完全失效，只剩 bind 兜底。
    现在 POSIX 改读 `/proc/net/tcp{,6}`，零外部依赖、不依赖 netstat 是否存在。
    """
    if os.name == "posix":
        return _listening_ports_proc()

    try:
        out = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True,
            errors="replace", timeout=15,
        ).stdout
    except Exception:  # noqa: BLE001 - 拿不到就退化成"没有别人占"，由 bind 兜底
        return {}
    found: dict[int, str] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        if parts[-2].upper() != "LISTENING":
            continue
        _, _, tail = parts[1].rpartition(":")
        if not tail.isdigit():
            continue
        found.setdefault(int(tail), parts[-1])
    return found


def port_available(host: str, port: int, claimed: dict[int, str] | None = None) -> bool:
    """端口号是否「既没人监听、也还能绑上」。

    两层都要过：
      - 没人监听 -> 排除上面那个「同号不同址」的坑；
      - 能 bind   -> 排除「连不上但绑不上」的独占/TIME_WAIT 情形
                    （只看 netstat 会漏掉这一类）。
    """
    snapshot = listening_ports() if claimed is None else claimed
    if port in snapshot:
        return False
    return port_free(host, port)


@dataclass(frozen=True)
class LlamaProbe:
    """对某个端口上「疑似 llama-server」的探测结论。"""

    healthy: bool
    model: str = ""
    ftype: str = ""
    slots: int | None = None
    vision: bool | None = None

    @property
    def model_name(self) -> str:
        return Path(self.model).name if self.model else ""


def probe_llama(host: str, port: int, timeout: float = 2.5) -> LlamaProbe:
    """判断该端口上是不是一个**健康的** llama-server。

    `tasklist` 里看到 `llama-server.exe` 完全不能证明这一点——本机 Ollama 的
    内部 runner 就叫这个名字，且监听随机端口。唯一可靠的判据是服务自己说话：
    `/health` 返回 ok。`/props` 只是补充信息（权重、量化、视觉），
    拿不到也不影响「它是个活着的 llama-server」这个结论。
    """
    try:
        status, body = http_get_json(f"http://{host}:{port}/health", timeout=timeout)
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return LlamaProbe(healthy=False)
    if status != 200 or str(body.get("status", "")).lower() != "ok":
        return LlamaProbe(healthy=False)

    probe = LlamaProbe(healthy=True)
    try:
        _, props = http_get_json(f"http://{host}:{port}/props", timeout=timeout)
    except Exception:  # noqa: BLE001 - /health 已经是充分证据
        return probe
    return LlamaProbe(
        healthy=True,
        model=str(props.get("model_path", "")),
        ftype=str(props.get("model_ftype", "")),
        slots=props.get("total_slots"),
        vision=(props.get("modalities") or {}).get("vision"),
    )


# ---------------------------------------------------------------------------
# 端口候选
# ---------------------------------------------------------------------------
def candidate_ports(preferred: int, explicit: tuple[int, ...]) -> list[int]:
    """生成端口候选序列：首选 -> 显式邻近表 -> ±10 的通用扩展。

    显式表只在 `preferred` 命中它的首项时生效（8080 的表不该被用在 8000 上，
    否则「FastAPI 端口回退」会跑出一串跟 llama-server 抢位置的候选）。
    """
    out: list[int] = [preferred]
    if explicit and explicit[0] == preferred:
        for port in explicit[1:]:
            if port not in out:
                out.append(port)
    for step in range(1, _NEIGHBOUR_SPAN + 1):
        for port in (preferred + _NEIGHBOUR_STEP * step, preferred - _NEIGHBOUR_STEP * step):
            if 1024 < port < 65536 and port not in out:
                out.append(port)
    return out


# ---------------------------------------------------------------------------
# 计划
# ---------------------------------------------------------------------------
class LlamaStartupError(RuntimeError):
    """llama-server 没能就绪。启动阶段抛出 = FastAPI 拒绝提供「看起来正常」的服务。"""


@dataclass
class LlamaPlan:
    """启动计划：llama-server 该不该管、管到哪个端口。"""

    #: "started" 自己拉起来的 / "reused" 复用已在跑的 / "skipped" 不需要管
    #: / "failed" 想做但没做成（error 里有原因）
    status: str = "skipped"
    reason: str = ""
    error: str = ""
    host: str = "127.0.0.1"
    requested_port: int | None = None
    actual_port: int | None = None
    port_changed: bool = False
    occupied_note: str = ""
    model: Path | None = None
    mmproj: Path | None = None
    binary: Path | None = None
    probe: LlamaProbe | None = None
    detail: list[str] = field(default_factory=list)

    @property
    def base_url(self) -> str | None:
        if self.actual_port is None:
            return None
        return f"http://{self.host}:{self.actual_port}/v1"

    @property
    def managed(self) -> bool:
        return self.status in {"started", "reused"}


# ---------------------------------------------------------------------------
# 复用 scripts/serve_model.py 的参数表（不复制第二份默认值）
# ---------------------------------------------------------------------------
def load_serve_model():
    """按文件路径加载 `scripts/serve_model.py`，拿到权重/参数默认值。

    不走 `import serve_model`（scripts/ 不在 sys.path 上），也不把它变成包：
    这个文件同时是「命令行工具」和「参数表来源」，按路径加载最不打扰它的身份。
    """
    if not SERVE_MODEL_PY.is_file():
        raise LlamaStartupError(
            f"找不到 {SERVE_MODEL_PY}。它提供 llama-server 的权重与启动参数默认值，"
            f"是启动链路的必要组件（不要删）。"
        )
    spec = importlib.util.spec_from_file_location("_smart_hospital_serve_model", SERVE_MODEL_PY)
    if spec is None or spec.loader is None:
        raise LlamaStartupError(f"无法加载 {SERVE_MODEL_PY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _select_llama_port(
    host: str, requested: int, *, force: int | None = None
) -> tuple[int | None, str, LlamaProbe | None]:
    """挑一个能给 llama-server 用的端口。

    返回 (端口, 说明, 命中复用时那个端口的探测结果)。端口为 None 表示全都被占。

    判定顺序对每个候选端口都一样：
      1. **没人监听且能绑上** -> 就用它（意味着需要自己拉起一个）
      2. 有人占着，但 `/health` = ok -> 上面是一个**活着的** llama-server，复用它
         （绝不起第二个：本机 6GB 显存，两份 7B 权重必然 OOM，
          而且「重复启动 main.py 会多出一个模型服务」正是要禁止的行为）
      3. 有人占着且不是活的 llama-server -> 是个不相干的占用者，换下一个候选
    """
    explicit = LLAMA_PORT_CANDIDATES
    candidates = candidate_ports(requested, explicit)
    if force is not None and force not in candidates:
        candidates.insert(0, force)

    claimed = listening_ports()
    skipped: list[str] = []
    for port in candidates:
        if port_available(host, port, claimed):
            note = ""
            if port != requested:
                note = "；已被占用而跳过的端口：" + ", ".join(skipped)
            return port, note, None

        probe = probe_llama(host, port)
        if probe.healthy:
            return port, "", probe

        skipped.append(f"{port}(PID {claimed.get(port, '?')} 非 llama-server)")
    return None, "；".join(skipped), None


# ---------------------------------------------------------------------------
# 子进程生命周期
# ---------------------------------------------------------------------------
@dataclass
class OwnedLlama:
    """本进程启动的 llama-server 句柄。"""

    proc: subprocess.Popen
    pid: int
    host: str
    port: int
    requested_port: int
    log_path: Path
    job_bound: bool = False
    job_note: str = ""


def _bind_child_to_job(pid: int) -> tuple[bool, str]:
    """把子进程挂进一个 `KILL_ON_JOB_CLOSE` 的 Windows Job Object。

    为什么非做不可：PyCharm 的停止按钮（以及 `taskkill /F`）是**直接杀进程**，
    Python 的 `finally` / `atexit` 都不会跑。那样 `main.py` 一被强杀，
    自己拉起来的 llama-server 就成了孤儿，继续占着 6GB 显存——
    用户下次启动会发现 8080 被一个"不知道是谁"的进程占着。

    挂进 Job Object 之后，「父进程以任何方式死亡」都会由内核负责连带结束子进程，
    这条保证不依赖 Python 有机会执行清理代码。

    失败不算致命：会把原因记下来，退回到 `terminate()` + `atexit` 的软保证。
    （失败通常是父进程已在一个受限制的 job 里且不允许 breakaway，
      Windows 8+ 的嵌套 job 通常允许，所以正常情况能成。）
    """
    if os.name != "nt":  # pragma: no cover - 本机是 Windows，保底分支
        return False, "非 Windows 平台，退回 terminate+atexit"
    try:
        import ctypes
        from ctypes import wintypes
    except Exception as exc:  # noqa: BLE001
        return False, f"ctypes 不可用：{exc}"

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _BasicLimit(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
            ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimit(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimit),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    global _JOB_HANDLE

    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # restype 必须显式设成 HANDLE：默认 c_int 会在 64 位下把句柄截断，
        # 之后所有用到句柄的调用都会以「参数无效」失败，而报错完全指不到这里。
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return False, f"CreateJobObject 失败（错误码 {ctypes.get_last_error()}）"

        info = _ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(
            job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(info), ctypes.sizeof(info)
        ):
            err = ctypes.get_last_error()
            kernel32.CloseHandle(job)
            return False, f"SetInformationJobObject 失败（错误码 {err}）"

        handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
        if not handle:
            err = ctypes.get_last_error()
            kernel32.CloseHandle(job)
            return False, f"OpenProcess({pid}) 失败（错误码 {err}）"

        ok = bool(kernel32.AssignProcessToJobObject(job, handle))
        err = ctypes.get_last_error()
        kernel32.CloseHandle(handle)
        if not ok:
            kernel32.CloseHandle(job)
            return False, f"AssignProcessToJobObject 失败（错误码 {err}）"

        # 句柄必须留在全局变量里：一旦被 GC 关掉，内核会立刻按 KILL_ON_JOB_CLOSE 杀掉子进程。
        _JOB_HANDLE = job
        return True, "已加入 Job Object（父进程无论怎样退出都会连带结束它）"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _wait_ready(proc: subprocess.Popen, host: str, port: int, timeout: float) -> tuple[str, int | None]:
    """等 `/health` 返回 ok。返回 ("ready"|"exited"|"timeout", 退出码)。

    与 `serve_model.py::wait_ready` 语义一致，但走**无代理** opener。
    进程早退要单独认出来：那种情况下等满超时是纯浪费，而且用户真正需要的是
    「它为什么一起就死」。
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
            status, body = http_get_json(f"http://{host}:{port}/health", timeout=3.0)
            if status == 200 and str(body.get("status", "")).lower() == "ok":
                return "ready", None
        except Exception:  # noqa: BLE001 - 端口还没起 / 503 都算「没就绪」
            pass
        if time.time() - last_tick > 5:
            last_tick = time.time()
            say(f"    等待模型加载 {int(time.time() - started):>3}s ..."
                f"（本机实测约 20~40s，其中 mmproj 1.35GB 单独要读一会儿）")
        time.sleep(2)


def _spawn_llama(plan: LlamaPlan, serve_model, *, ready_timeout: float) -> OwnedLlama:
    """真正拉起 llama-server 并等它就绪。失败抛 LlamaStartupError。"""
    binary, tried = serve_model.resolve_binary(_env_or_dotenv("LLAMA_DIR", ""))
    if binary is None:
        raise LlamaStartupError(
            "找不到 llama-server 可执行文件。找过：\n"
            + "\n".join(f"           {p}" for p in tried)
            + "\n       处理：LLAMA_DIR=<llama.cpp 目录> 后重新运行 main.py"
        )

    model = Path(plan.model) if plan.model else None
    mmproj = Path(plan.mmproj) if plan.mmproj else None
    if model is None or not model.is_file():
        raise LlamaStartupError(f"找不到权重文件：{model}")
    if mmproj is None or not mmproj.is_file():
        raise LlamaStartupError(
            f"找不到 mmproj（视觉塔）：{mmproj}\n"
            f"       注意：缺它不是「少个功能」，是主 Agent 的识图能力直接不可用。"
        )

    cache_prompt = _env_or_dotenv("NO_CACHE_PROMPT", "1") != "1"
    cmd = serve_model.build_command(
        binary,
        model=str(model), mmproj=str(mmproj),
        ctx=serve_model.env_or("CTX", serve_model.DEFAULT_CTX),
        slots=serve_model.env_or("SLOTS", serve_model.DEFAULT_SLOTS),
        ngl=serve_model.env_or("NGL", serve_model.DEFAULT_NGL),
        threads=serve_model.env_or("THREADS", serve_model.DEFAULT_THREADS),
        cache_prompt=cache_prompt,
        host=plan.host,
        port=str(plan.actual_port),
    )

    LLAMA_LOG.parent.mkdir(parents=True, exist_ok=True)
    # 与 serve_model.sh/py 同口径：**覆盖写**，避免上一轮的日志混进来干扰判读。
    log_fh = LLAMA_LOG.open("w", encoding="utf-8", errors="replace")
    flags = 0
    if os.name == "nt":
        # 不给子进程弹一个黑色控制台窗口；输出全部重定向到日志文件。
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        proc = subprocess.Popen(  # noqa: S603 - 命令由本仓固定拼装，无外部输入
            cmd,
            cwd=str(binary.parent),   # 让 Windows 从 exe 所在目录找 CUDA 的 dll
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
        )
    except Exception as exc:  # noqa: BLE001
        log_fh.close()
        raise LlamaStartupError(f"启动 llama-server 失败：{type(exc).__name__}: {exc}") from exc

    job_ok, job_note = _bind_child_to_job(proc.pid)
    owned = OwnedLlama(
        proc=proc, pid=proc.pid, host=plan.host, port=int(plan.actual_port),
        requested_port=int(plan.requested_port or plan.actual_port),
        log_path=LLAMA_LOG, job_bound=job_ok, job_note=job_note,
    )
    say(f"  [OK] llama-server 进程已创建 | pid={proc.pid}")
    say(f"       生命周期 :: {job_note}")

    try:
        status, rc = _wait_ready(proc, plan.host, int(plan.actual_port), ready_timeout)
    finally:
        log_fh.close()

    if status == "exited":
        _terminate(owned, why=f"进程一起就退出（退出码 {rc}）")
        raise LlamaStartupError(
            f"llama-server 启动后立刻退出（退出码 {rc}）。日志尾部：\n"
            f"{THIN}\n{tail(LLAMA_LOG, 30)}\n{THIN}"
        )
    if status == "timeout":
        _terminate(owned, why=f"等了 {ready_timeout:.0f}s 未就绪")
        raise LlamaStartupError(
            f"等了 {ready_timeout:.0f}s 仍未就绪。日志尾部：\n"
            f"{THIN}\n{tail(LLAMA_LOG, 30)}\n{THIN}\n"
            f"       常见原因：显存不足（先关掉别的占显存程序）、权重/mmproj 路径不对。"
        )
    return owned


def tail(path: Path, n: int = 30) -> str:
    if not path.is_file():
        return f"（日志文件还不存在：{path}）"
    text = path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.splitlines()[-n:])


def _terminate(owned: OwnedLlama, *, why: str) -> bool:
    """结束**本进程自己启动的**那个 llama-server。

    只操作 `owned.proc` 这个 Popen 句柄：Windows 的进程句柄是直指内核对象的，
    不存在「PID 被复用后杀错人」的可能。因此这里**绝不会**误杀同名进程
    （Ollama 内部的 llama-server.exe runner 名字一样，但句柄完全不同）。
    """
    proc = owned.proc
    if proc.poll() is not None:
        say(f"  llama-server(pid={owned.pid}) 已自行退出，无需清理（{why}）")
        return False
    say(f"  停止 llama-server(pid={owned.pid}, port={owned.port}) ...")
    try:
        proc.terminate()
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        say("  15s 内没退出，改用 kill ...")
        proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            say(f"  [警告] pid={owned.pid} 仍未退出，请手工核对")
            return False
    except Exception as exc:  # noqa: BLE001
        say(f"  [警告] 停止时异常：{type(exc).__name__}: {exc}")
        return False
    say(f"  [OK] llama-server(pid={owned.pid}) 已停止（{why}）")
    return True


def shutdown_owned_llama(reason: str, *, announce_noop: bool = True) -> bool:
    """退出清理：**只**清理自己启动的那个。

    `started_by_us` 就是「`_OWNED is not None`」——复用别人的服务时根本不会建
    `_OWNED`，所以「用户自己起的 llama-server」天然落在这个函数的作用域之外。
    这正是硬要求「不能简单杀掉所有 llama-server.exe」的落地方式。

    Args:
        announce_noop: 无进程可清时是否也打印一句。`atexit` 注册的那个用 False：
            正常退出路径上 lifespan 已经报过一次，再报一次只是噪音。
    """
    global _OWNED, _CLEANUP_DONE
    if _CLEANUP_DONE:
        return False
    owned, _OWNED = _OWNED, None
    if owned is None:
        _CLEANUP_DONE = True
        if announce_noop:
            say(f"  退出清理：没有由 main.py 启动的 llama-server 需要停止（{reason}）")
        return False
    ok = _terminate(owned, why=reason)
    if ok or owned.proc.poll() is not None:
        _CLEANUP_DONE = True
    else:
        # 没停掉就把它放回去，让 atexit 还有机会再试一次。
        _OWNED = owned
    return ok


atexit.register(lambda: shutdown_owned_llama("解释器退出（atexit）", announce_noop=False))


# ---------------------------------------------------------------------------
# 对外主流程 1：bootstrap（main.py 模块级调用，必须在 import app.config 之前）
# ---------------------------------------------------------------------------
def bootstrap(*, entry_point: bool, ready_timeout: float | None = None) -> LlamaPlan:
    """决定 llama-server 的端口并把它带到可用状态；随后写模型端点环境变量。

    Args:
        entry_point: 是否把「本文件就是 main.py」这件事当作一键启动的依据。
            只有 `python app/main.py`（PyCharm 绿三角）时为 True。
            `import app.main`（单测、ASGI 服务器装载）时为 False —— 否则跑个单测
            都会顺手拉起一个 7B 模型。

    永不抛异常：所有失败都记进返回的 `LlamaPlan.error`，由 lifespan 决定
    「是拒绝启动（默认）还是降级继续」。这样模块导入永远不会炸出难读的堆栈。
    """
    global _PLAN
    autostart = _env_or_dotenv("SMART_HOSPITAL_AUTOSTART", "")
    if autostart:
        enabled = autostart.strip().lower() in {"1", "true", "yes", "on"}
    else:
        enabled = entry_point

    plan = LlamaPlan()
    _PLAN = plan
    if not enabled:
        plan.reason = (
            "未启用一键启动（非 main.py 直接运行）。"
            "需要时设 SMART_HOSPITAL_AUTOSTART=1。"
        )
        return plan

    provider = _env_or_dotenv("MODEL_PROVIDER", "qwen").lower()
    if provider != "llamacpp":
        plan.reason = (
            f"MODEL_PROVIDER={provider}，模型端点不由本机 llama-server 提供，跳过代管。"
        )
        return plan

    base_url = resolve_base_url()
    parsed = split_base_url(base_url)
    if parsed is None:
        plan.status, plan.reason = "skipped", f"无法解析 MODEL_BASE_URL={base_url!r}，跳过代管。"
        return plan
    host, requested = parsed
    if host not in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}:
        plan.status = "skipped"
        plan.reason = f"MODEL_BASE_URL 指向远端（{host}），本机不该代管 llama-server。"
        return plan

    force_raw = _env_or_dotenv("SMART_HOSPITAL_LLAMA_PORT", "")
    force = int(force_raw) if force_raw.isdigit() else None

    plan.host = "127.0.0.1"     # 绑定地址固定本机：不对外暴露推理端点
    plan.requested_port = requested

    say(LINE)
    say(" Smart Hospital · 一键启动（由 main.py 代管 llama-server）")
    say(LINE)

    try:
        serve_model = load_serve_model()

        # 前置检查先做：文件不全就没必要去占端口，也没必要等 40 秒加载。
        binary, tried = serve_model.resolve_binary(_env_or_dotenv("LLAMA_DIR", ""))
        if binary is None:
            plan.status = "failed"
            plan.error = (
                "找不到 llama-server 可执行文件。找过：\n"
                + "\n".join(f"    {p}" for p in tried)
            )
            say(f"[错误] {plan.error}")
            say("       处理：设置 LLAMA_DIR=<llama.cpp 目录> 后重新运行 main.py")
            return plan
        plan.binary = binary
        plan.model = Path(serve_model.env_or("MODEL", serve_model.DEFAULT_MODEL))
        plan.mmproj = Path(serve_model.env_or("MMPROJ", serve_model.DEFAULT_MMPROJ))
        for label, path in (("权重", plan.model), ("mmproj", plan.mmproj)):
            if not path.is_file():
                plan.status = "failed"
                plan.error = f"找不到{label}文件：{path}"
                say(f"[错误] {plan.error}")
                return plan

        port, occupied_note, probe = _select_llama_port(plan.host, requested, force=force)
        plan.occupied_note = occupied_note
        if port is None:
            plan.status = "failed"
            plan.error = f"从 {requested} 起找不到可用端口（相邻端口都被占）：{occupied_note}"
            say(f"[错误] {plan.error}")
            return plan
        plan.actual_port = port
        plan.port_changed = port != requested

        if probe is not None:
            plan.status, plan.probe = "reused", probe
            plan.detail.append(
                f"复用已在运行的 llama-server：port={port}，权重={probe.model_name or '?'}"
            )
            if probe.model_name and probe.model_name != plan.model.name:
                plan.detail.append(
                    f"[警告] 该实例加载的是 {probe.model_name}，与期望的 {plan.model.name} 不一致"
                    "（仍然复用：本机显存只够一份 7B，再起一个必然 OOM）"
                )
        else:
            owned = _spawn_llama(
                plan, serve_model,
                ready_timeout=ready_timeout if ready_timeout is not None
                else float(_env_or_dotenv("SMART_HOSPITAL_LLAMA_START_TIMEOUT", "300") or 300),
            )
            global _OWNED
            _OWNED = owned
            plan.status = "started"
            plan.probe = probe_llama(plan.host, port)
            plan.detail.append(f"由 main.py 启动：pid={owned.pid}")
            if plan.port_changed:
                plan.detail.append(f"[OK] 请求端口 {requested} 被占用，已改用 {port}")
    except LlamaStartupError as exc:
        plan.status = "failed"
        plan.error = str(exc)
        shutdown_owned_llama("启动失败回滚")
    except Exception as exc:  # noqa: BLE001 - 启动阶段绝不该炸出裸堆栈
        plan.status = "failed"
        plan.error = f"{type(exc).__name__}: {exc}"
        shutdown_owned_llama("启动异常回滚")

    if plan.status == "failed":
        return plan

    # ---- 唯一的关键副作用：把**真实**端口写进模型客户端要读的键 ----
    # 必须在 `import app.config` 之前完成。`_build_model_role` 的优先级是
    # 角色级 > 全局 > 预设，所以三个键一起写，避免 .env 里恰好写了某个角色级
    # 键时被它盖掉、把请求又打回 8080。
    url = plan.base_url
    assert url is not None
    for key in ("MODEL_BASE_URL", "MAIN_MODEL_BASE_URL", "SPECIALIST_MODEL_BASE_URL"):
        os.environ[key] = url
    plan.detail.append(f"模型端点 = {url}（已写入 MODEL_BASE_URL / MAIN_ / SPECIALIST_）")

    say(f"  [OK] llama-server 就绪 | {url}")
    say(f"       requested port : {requested}")
    say(f"       actual port    : {port}" + ("   <-- 自动回退" if plan.port_changed else ""))
    if plan.occupied_note:
        say(f"       被跳过的端口   : {plan.occupied_note}")
    say(LINE)
    return plan


# ---------------------------------------------------------------------------
# 对外主流程 2：就绪校验（lifespan 调用）
# ---------------------------------------------------------------------------
def degraded_start_allowed() -> bool:
    """`SMART_HOSPITAL_REQUIRE_MODEL=0` 时允许「没有推理引擎也把服务起起来」。

    默认**不允许**。理由：本系统所有有价值的路径都要过模型，「服务活着但每次
    问诊都失败」比「启动就明说不行」更难排查——用户会以为是自己输入的问题。
    这个开关只为「只调 /api/health、只想看前端页面」这类场景留个口子。
    """
    return not _env_flag("SMART_HOSPITAL_REQUIRE_MODEL", True)


def ensure_llama_ready() -> str:
    """确认推理引擎可用，返回一句可落日志的摘要；不可用则抛 LlamaStartupError。

    刻意在**这一刻**再探一次 `/health`，而不是相信 bootstrap 的结论：
    从模块导入到 lifespan 之间隔着 FastAPI 装配与 uvicorn 绑定，期间用户完全
    可能把那个 llama-server 关掉。启动阶段的检查必须验的是「现在」，不是「刚才」。
    """
    plan = _PLAN
    if plan is None or plan.status == "skipped":
        reason = plan.reason if plan else "未初始化"
        if plan is not None and plan.status == "skipped" and plan.error:
            raise LlamaStartupError(plan.error)
        return f"llama-server 代管未启用 | {reason}"

    if plan.status == "failed":
        raise LlamaStartupError(
            "推理引擎 llama-server 不可用，拒绝启动「看起来正常」的服务。\n"
            f"原因：{plan.error}"
        )

    probe = probe_llama(plan.host, int(plan.actual_port))
    if not probe.healthy:
        raise LlamaStartupError(
            f"llama-server 在 {plan.host}:{plan.actual_port} 上不再响应 /health"
            "（可能在启动过程中被关闭）。\n"
            f"       日志尾部：\n{THIN}\n{tail(LLAMA_LOG, 20)}\n{THIN}"
        )

    kind = "main.py 启动" if plan.status == "started" else "复用已有实例"
    mismatch = ""
    if plan.model and probe.model_name and probe.model_name != plan.model.name:
        mismatch = f" | [警告] 实际权重={probe.model_name}（期望 {plan.model.name}）"
    return (
        f"推理引擎就绪 | {kind} | {plan.host}:{plan.actual_port}"
        f" | 权重={probe.model_name or '?'} | 量化={probe.ftype or '?'}"
        f" | 视觉={probe.vision}{mismatch}"
    )


# ---------------------------------------------------------------------------
# 对外主流程 3：FastAPI 端口
# ---------------------------------------------------------------------------
def plan_fastapi_port(host: str, preferred: int) -> int:
    """FastAPI 的端口，同样走邻近回退。

    ⚠ 这件事**不能**交给 uvicorn 自己报错重试：uvicorn 绑不上端口时直接抛
    `SystemExit(1)`，用户看到的是「进程没了」。这里先自己挑，挑完再交给它。
    """
    global _FASTAPI_PORT
    claimed = listening_ports()
    for port in candidate_ports(preferred, FASTAPI_PORT_CANDIDATES):
        if port_available(host, port, claimed):
            _FASTAPI_PORT = port
            return port
    _FASTAPI_PORT = preferred     # 全被占：交给 uvicorn 报它自己的错
    return preferred


def current_fastapi_port(fallback: int) -> int:
    return _FASTAPI_PORT if _FASTAPI_PORT is not None else fallback


def plan_of_record() -> LlamaPlan | None:
    return _PLAN


def owned_pid() -> int | None:
    return _OWNED.pid if _OWNED is not None else None


# ---------------------------------------------------------------------------
# 基础服务检查 + 横幅
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Dependency:
    label: str
    host: str
    port: int

    @property
    def ok(self) -> bool:
        return tcp_open(self.host, self.port)

    def render(self) -> str:
        mark = "OK  " if self.ok else "FAIL"
        return f" {self.label:<12} : {mark} ({self.host}:{self.port})"


def dependency_list() -> list[Dependency]:
    """MySQL / Ollama / Milvus 三项。

    从 .env 取端点，取值口径与 `app.config`、`rag/config.py` 一致（环境变量 > .env > 默认）。
    只做 TCP 可达性判断：这是「基础服务在不在」的问题，深探（建库鉴权、
    向量库 schema）留给各自的客户端去做，那些失败有自己的报错，不该在这里重复。
    """
    deps: list[Dependency] = [
        Dependency(
            "MySQL",
            _env_or_dotenv("MYSQL_HOST", "127.0.0.1"),
            int(_env_or_dotenv("MYSQL_PORT", "3306") or 3306),
        )
    ]
    embed = split_base_url(_env_or_dotenv("RAG_EMBED_BASE_URL", "http://127.0.0.1:11434"))
    deps.append(Dependency("Ollama", *(embed or ("127.0.0.1", 11434))))
    deps.append(
        Dependency(
            "Milvus",
            _env_or_dotenv("RAG_MILVUS_HOST", "127.0.0.1"),
            int(_env_or_dotenv("RAG_MILVUS_PORT", "19530") or 19530),
        )
    )
    return deps


def print_banner(
    plan: LlamaPlan | None, *, fastapi_host: str, fastapi_port: int, fastapi_requested: int
) -> None:
    """System Ready 横幅。所有端口都打**实际值**，打了回退就同时说明请求值。"""
    say("")
    say(LINE)
    say(" Smart Hospital · 多模态智能分诊系统")
    say(LINE)
    for dep in dependency_list():
        say(dep.render())

    if plan is None or plan.status == "skipped":
        say(f" {'llama-server':<12} : SKIP ({plan.reason if plan else '未启用代管'})")
        say(f" {'model':<12} : -")
        say(f" {'llama port':<12} : -")
    elif plan.status == "failed":
        say(f" {'llama-server':<12} : FAIL")
        say(f" {'model':<12} : -")
        say(f" {'llama port':<12} : -")
    else:
        tag = "main.py 已启动" if plan.status == "started" else "复用已在运行的实例"
        pid = owned_pid()
        say(f" {'llama-server':<12} : OK   ({tag}" + (f", pid={pid}" if pid else "") + ")")
        say(f" {'model':<12} : {plan.model.name if plan.model else '-'}")
        port_line = f"{plan.actual_port}"
        if plan.port_changed:
            port_line = (
                f"{plan.actual_port}   (requested {plan.requested_port} 被占用，"
                f"自动回退)"
            )
        say(f" {'llama port':<12} : {port_line}")

    say(f" {'FastAPI':<12} : OK")
    api_line = f"{fastapi_port}"
    if fastapi_port != fastapi_requested:
        api_line = f"{fastapi_port}   (requested {fastapi_requested} 被占用，自动回退)"
    say(f" {'API port':<12} : {api_line}")
    say(LINE)
    say(" System Ready")
    say(f" http://{fastapi_host}:{fastapi_port}")
    say(LINE)
    say("")


# ---------------------------------------------------------------------------
# 只读自检入口：python -m app.service_manager
# ---------------------------------------------------------------------------
def _cli() -> int:
    """只读盘点：不启动任何进程，打印「如果现在点 main.py 会发生什么」。"""
    autostart = _env_or_dotenv("SMART_HOSPITAL_AUTOSTART", "")
    enabled = autostart.lower() in {"1", "true", "yes", "on"} if autostart else False
    provider = _env_or_dotenv("MODEL_PROVIDER", "qwen").lower()
    base_url = resolve_base_url()
    parsed = split_base_url(base_url)
    say(LINE)
    say(" service_manager 只读自检（不会启动任何进程）")
    say(LINE)
    say(f" MODEL_PROVIDER : {provider}")
    say(f" MODEL_BASE_URL : {base_url or '-'}")
    say(f" 一键启动开关   : {'开' if enabled else '关'}"
        f"（默认只在 `python app/main.py` 时开）")
    if parsed:
        host, port = parsed
        say(f" 请求端口       : {host}:{port}")
        probe = probe_llama(host, port)
        snapshot = listening_ports()
        if probe.healthy:
            state = "健康 llama-server（会被复用）"
        elif port in snapshot:
            state = f"被别的进程占用（PID {snapshot[port]}）"
        elif not port_free(host, port):
            state = "绑不上但没人在听（独占/TIME_WAIT，会跳过）"
        else:
            state = "空闲"
        say(f" 当前状态       : {state}")
        if probe.healthy:
            say(f" 其权重         : {probe.model_name or '?'} ({probe.ftype})")
        sel, note, _probe = _select_llama_port(host, port)
        say(f" 将选用端口     : {sel}（{note or '无需回退'}）")
    fastapi_preferred = int(_env_or_dotenv("PORT", "8000") or 8000)
    fastapi_host = _env_or_dotenv("HOST", "127.0.0.1")
    fastapi_actual = plan_fastapi_port(fastapi_host, fastapi_preferred)
    say(f" FastAPI 端口   : 请求 {fastapi_preferred} -> 实际 {fastapi_actual}"
        + ("（已回退）" if fastapi_actual != fastapi_preferred else ""))
    _FASTAPI_PORT = None
    for dep in dependency_list():
        say(dep.render())
    say(LINE)
    return 0


if __name__ == "__main__":  # pragma: no cover - 手工诊断用
    raise SystemExit(_cli())
