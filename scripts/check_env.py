"""环境自检脚本：一条命令确认开发环境是否可用。

运行：  python scripts/check_env.py
退出码：0 = 全部通过，1 = 存在致命问题
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Windows 控制台默认 GBK，显式切到 UTF-8，避免输出中文时崩溃
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent

# 以 `python scripts/check_env.py` 运行时 sys.path[0] 是 scripts/ 而非项目根目录，
# 会导致 `import app` 失败。显式把项目根目录加进来。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OK = "[ OK ]"
FAIL = "[FAIL]"
WARN = "[WARN]"

# (显示名, pip 包名, 是否致命)
#
# ⚠ 判断「能不能卸载」别看这张表，也别只看 `pip show`：这里列的是**直接依赖**，
# 而真正会绊人的往往是隐式依赖（`colorama` 就是活例子，见下）。
REQUIRED_PACKAGES = [
    # ---- 编排核心 ----
    ("LangGraph", "langgraph", True),
    ("LangChain", "langchain", True),
    ("LangChain Core", "langchain-core", True),
    ("LangGraph CLI", "langgraph-cli", True),
    # ---- 服务 ----
    ("FastAPI", "fastapi", True),
    ("Uvicorn", "uvicorn", True),
    ("python-multipart", "python-multipart", True),
    ("python-dotenv", "python-dotenv", True),
    # ---- 模型 ----
    ("OpenAI SDK", "openai", True),
    # ---- MCP 能力层（第 25-29 节）----
    ("MCP", "mcp", True),
    # ---- 持久化（第 44、45 节）----
    ("SQLAlchemy", "sqlalchemy", True),
    ("aiomysql", "aiomysql", True),
    # MySQL 8 的 caching_sha2_password 认证必需；缺了报的是
    # 「RuntimeError: 'cryptography' package is required」，指向性还算清楚
    ("cryptography", "cryptography", True),
    # ---- 图片 / 报告预处理 ----
    ("Pillow", "pillow", True),
    ("pypdf", "pypdf", False),  # 只影响 PDF 报告，不影响图片报告
    # ---- 测试（第 58 节）----
    ("pytest", "pytest", True),
    ("pytest-asyncio", "pytest-asyncio", True),
    ("grandalf", "grandalf", False),
    # 看似 pytest 的附带依赖，实为 Windows 上 langgraph dev 的硬性要求。
    # 缺了它 langgraph_api.logging 无法导入，dev 会报误导性的 AttributeError。
    # 详见 requirements.txt 中的说明。
    ("colorama", "colorama", True),
]

MIN_PYTHON = (3, 10)


class Report:
    def __init__(self) -> None:
        self.failed = False

    def ok(self, label: str, detail: str = "") -> None:
        print(f"{OK} {label}" + (f"  ({detail})" if detail else ""))

    def warn(self, label: str, detail: str = "") -> None:
        print(f"{WARN} {label}" + (f"  ({detail})" if detail else ""))

    def fail(self, label: str, detail: str = "") -> None:
        self.failed = True
        print(f"{FAIL} {label}" + (f"  ({detail})" if detail else ""))


def check_python(r: Report) -> None:
    print("\n-- Python 解释器 --")
    major, minor = sys.version_info[:2]
    if (major, minor) >= MIN_PYTHON:
        r.ok("Python 版本", f"{major}.{minor}.{sys.version_info[2]}")
    else:
        r.fail("Python 版本过低", f"{major}.{minor}，需要 >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}")

    in_venv = sys.prefix != sys.base_prefix
    if in_venv:
        r.ok("虚拟环境", Path(sys.prefix).name)
    else:
        r.warn("未在虚拟环境中运行", "建议先激活 .venv")

    if sys.flags.utf8_mode:
        r.ok("UTF-8 模式已启用", "PYTHONUTF8=1")
    else:
        r.warn(
            "UTF-8 模式未启用",
            "langgraph dev 将因 GBK 解码崩溃，请用 scripts/dev.cmd 或 scripts/dev.sh",
        )


def check_packages(r: Report) -> None:
    print("\n-- 依赖包 --")
    for label, pkg, critical in REQUIRED_PACKAGES:
        try:
            r.ok(label, version(pkg))
        except PackageNotFoundError:
            (r.fail if critical else r.warn)(f"{label} 未安装", f"pip install {pkg}")


def check_project_files(r: Report) -> None:
    print("\n-- 项目文件 --")
    required = (
        "requirements.txt",
        ".env.example",
        # 后端入口与图装配。`graph/workflow.py` 是 LangGraph 的装配点：
        # langgraph.json 指向它，`langgraph dev` 与 uvicorn 用的是同一个对象。
        "backend/app/main.py",
        "backend/app/graph/workflow.py",
        "backend/app/graph/state.py",
        # MCP 能力层
        "backend/app/mcp/server.py",
        # 四个前端页面（第 4、5 节）
        "frontend/index.html",
        "frontend/consult.html",
        "frontend/result.html",
        "frontend/history.html",
    )
    for name in required:
        path = ROOT / name
        if path.exists():
            r.ok(name)
        else:
            r.fail(f"{name} 缺失")

    # 文档与配置产物：缺了不影响运行，但会让人以为功能不存在
    for name in (
        "docs/ARCHITECTURE.md",
        "docs/API.md",
        "docs/RUNBOOK.md",
        "docs/TESTING.md",
        # 设计文档：这几份是「重构后新增的架构依据」，与 README 的文档索引一一对应。
        # 少任何一份都意味着某项设计（图编排 / Prompt 组织 / MCP 分层 / 安全层）
        # 只存在于代码注释里，后人无从查阅。
        "docs/AGENT_DESIGN.md",
        "docs/PROMPT_DESIGN.md",
        "docs/MCP.md",
        "docs/SAFETY.md",
        "docs/schema.sql",
        "backend/app/config/risk_rules.json",
    ):
        if (ROOT / name).exists():
            r.ok(name)
        else:
            r.warn(f"{name} 缺失", "说明文档或建表脚本未同步")

    if (ROOT / ".env").exists():
        r.ok(".env")
    else:
        r.warn(".env 不存在", "cp .env.example .env 后再填入 API Key")

    _check_langgraph_config(r)
    _check_env_ascii(r)


def _check_langgraph_config(r: Report) -> None:
    backend_dir = ROOT / "backend"
    path = backend_dir / "langgraph.json"
    if not path.exists():
        r.fail("backend/langgraph.json 缺失")
        return
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        r.fail("langgraph.json 解析失败", str(exc))
        return

    graphs = config.get("graphs", {})
    if not graphs:
        r.fail("langgraph.json 未定义任何 graph")
        return

    # 图的模块路径相对于 backend/，导入前需把该目录加入 sys.path
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    for graph_id, spec in graphs.items():
        module_ref, _, attr = spec.partition(":")
        rel = module_ref.removeprefix("./")
        if not (backend_dir / rel).exists():
            r.fail(f"graph '{graph_id}' 入口文件不存在", rel)
            continue
        try:
            import importlib

            module = importlib.import_module(rel.replace("/", ".").removesuffix(".py"))
            getattr(module, attr)
            r.ok(f"graph '{graph_id}' 可导入", spec)
        except Exception as exc:  # noqa: BLE001 - 自检脚本需捕获一切
            r.fail(f"graph '{graph_id}' 导入失败", f"{type(exc).__name__}: {exc}")


def _check_env_ascii(r: Report) -> None:
    """中文 .env 在 zh-CN Windows 上会因 GBK 解码使 dotenv 崩溃。"""
    path = ROOT / ".env"
    if not path.exists():
        return
    raw = path.read_bytes()
    try:
        raw.decode("ascii")
    except UnicodeDecodeError:
        r.warn(".env 含非 ASCII 字符", "中文注释可能导致 dotenv 解码失败，建议改用英文注释")
    else:
        r.ok(".env 为纯 ASCII", "zh-CN Windows 下安全")


def check_database(r: Report) -> None:
    """MySQL 连通性（第 44、45 节）。

    这是本项目唯一一个**外部**依赖，也是新手最常卡住的地方：
    报错信息（`Access denied` / `Can't connect to MySQL server`）
    本身挺好懂，难的是不知道要去改 `.env` 里的哪几个键。
    所以这里把「连的哪个地址、用的什么配置」一并打出来。
    """
    print("\n-- 数据库 --")
    backend_dir = ROOT / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    try:
        from app.config import settings
    except Exception as exc:  # noqa: BLE001 - 自检脚本需捕获一切
        r.fail("配置模块导入失败", f"{type(exc).__name__}: {exc}")
        return

    target = f"{settings.mysql_user}@{settings.mysql_host}:{settings.mysql_port}"
    if not settings.mysql_password:
        r.warn("MYSQL_PASSWORD 为空", f"{target} —— 请在 .env 中填写")
        return

    try:
        asyncio.run(_ping_mysql(r, target, settings.mysql_database))
    except Exception as exc:  # noqa: BLE001
        r.fail("MySQL 连接失败", f"{target} / {settings.mysql_database} —— {type(exc).__name__}: {exc}")


async def _ping_mysql(r: Report, target: str, database: str) -> None:
    from sqlalchemy import text

    from app.config import settings
    from app.db.engine import dispose_engine, get_engine, init_database

    engine = get_engine()
    try:
        if settings.mysql_auto_create:
            # `init_database()` 就是服务启动时跑的那条路径（建库 + 建表），
            # 所以自检通过 == 服务启动时不会在数据层炸掉。
            await init_database()
        else:
            r.warn(
                "未开启自动建表",
                "MYSQL_AUTO_CREATE=false，需先手动执行 docs/schema.sql",
            )

        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
            tables = (
                await conn.execute(
                    text(
                        "SELECT COUNT(*) FROM information_schema.tables "
                        "WHERE table_schema = :db"
                    ),
                    {"db": database},
                )
            ).scalar_one()

        if tables:
            r.ok("MySQL 连接正常", f"{target} / {database} / {tables} 张表")
        else:
            r.warn("MySQL 已连接但库为空", f"{target} / {database} —— 启动服务时会自动建表")
    finally:
        await dispose_engine()


def check_gpu(r: Report) -> None:
    print("\n-- 硬件（多模态相关）--")
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        r.warn("未检测到 NVIDIA GPU", "本地多模态模型将不可用，建议走 API")
        return

    if out.returncode != 0 or not out.stdout.strip():
        r.warn("nvidia-smi 执行失败", out.stderr.strip()[:120])
        return

    for line in out.stdout.strip().splitlines():
        name, _, mem = line.partition(",")
        mem = mem.strip()
        r.ok("GPU", f"{name.strip()} / {mem}")
        try:
            vram_mb = int("".join(c for c in mem if c.isdigit()))
        except ValueError:
            continue
        if vram_mb < 12_000:
            r.warn(
                "显存偏小",
                f"{vram_mb}MiB — 本地跑 7B 级视觉模型会 OOM，建议视觉理解走 API",
            )


def main() -> int:
    print("=" * 60)
    print("智慧医院项目 · 环境自检")
    print(f"项目根目录: {ROOT}")
    print("=" * 60)

    report = Report()
    check_python(report)
    check_packages(report)
    check_project_files(report)
    check_database(report)
    check_gpu(report)

    print("\n" + "=" * 60)
    if report.failed:
        print("结论：存在致命问题，请先修复上面标记 [FAIL] 的项。")
        return 1
    print("结论：环境可用（详见上方 WARN 项）。")
    print("      启动服务:  ./scripts/serve.sh   或  scripts\\serve.cmd")
    print("      跑单测:    cd backend && ../.venv/Scripts/python.exe -m pytest -q")
    print("      跑冒烟:    cd backend && ../.venv/Scripts/python.exe scripts/smoke_test.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
