"""FastAPI 应用入口 —— **本系统的唯一正式启动方式**。

在 PyCharm 里点一次本文件的绿色运行按钮，整条启动链自动完成：

    main.py
      -> 检查 / 启动 llama-server（Windows 本机进程，**不经 Docker**）
      -> 把实际端口写进模型端点（端口被占会自动换到邻近端口）
      -> 建库建表 -> 起 MCP -> 预热 RAG
      -> 启动 FastAPI（端口被占同样会自动换）
      -> 打印 System Ready 横幅

退出时（停止按钮 / Ctrl-C / 强杀）**只**清理本进程自己启动的 llama-server；
用户自己起的、以及 Ollama 内部的同名 runner 一个都不动。详细设计与边界见
`app/service_manager.py`。

仍然可用的其他方式（都不是正式入口，仅供开发/诊断）：

1. 脚本（**开发用**，带热重载）：
       ./scripts/serve.sh          或    scripts\\serve.cmd
   注意：脚本走 `uvicorn app.main:app`，此时 `entry_point` 为假，
   一键启动**默认不生效**；需要它生效就加 `SMART_HOSPITAL_AUTOSTART=1`。

2. 只启 FastAPI、不碰模型服务（诊断用）：
       cd backend
       python -m uvicorn app.main:app --reload --port 8000

3. 只想看「现在点 main.py 会发生什么」（只读、不启动任何进程）：
       cd backend
       python -m app.service_manager

前端由本服务一并托管在 "/"，因此浏览器访问同源，不存在跨域问题。
（仍保留 CORS 配置，方便将来把前端独立部署到其他端口。）
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

# ---------------------------------------------------------------------------
# 让本文件可以被直接运行（IDE 绿色三角）。
#
# 直接运行 main.py 时 sys.path[0] 是 backend/app/ 而不是 backend/，
# 这会引发**两个**问题，而只把 backend/ 插到前面只能解决第一个：
#
#   ① `import app.xxx` 抛 ModuleNotFoundError: No module named 'app'
#      —— 插入 backend/ 即可解决。
#
#   ② `import mcp`（第三方 MCP SDK）被解析成 `backend/app/mcp/`
#      这个**同名本地包** —— 必须把 backend/app/ 从 sys.path 上**摘掉**
#      才能解决，光插入是不够的：backend/ 下面没有 mcp/，Python 会继续
#      往后找，下一站就是还留在 sys.path 上的 backend/app/。
#
# ② 的表现极具误导性：报的是
#   ImportError: cannot import name 'SpecialistAgentAdapter' from partially
#   initialized module 'app.mcp.adapter' (most likely due to a circular import)
# 说的是"循环导入"，真因却是"同名遮蔽"。顺着 app.mcp 的导入链去查
# 只会越查越远 —— 真正被重新执行的是 app/mcp/__init__.py，只不过
# 这一次它的模块名是顶层的 `mcp`。
#
# 必须在 `from app.* import ...` 之前执行。
# ---------------------------------------------------------------------------
_APP_DIR = Path(__file__).resolve().parent          # backend/app
_BACKEND_DIR = _APP_DIR.parent                      # backend/


def _shadows_local_package(entry: str) -> bool:
    """sys.path 里的这一项是否就是 backend/app/。

    空串代表"当前工作目录"，**不动它**：从 backend/ 执行 `-m app.main`
    时它就是 backend/ 本身，摘掉反而会让 `import app` 失效。
    """
    if not entry:
        return False
    try:
        return Path(entry).resolve() == _APP_DIR
    except OSError:  # 路径非法（含空字节等）——当它不存在即可
        return False


sys.path[:] = [p for p in sys.path if not _shadows_local_package(p)]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

# ---------------------------------------------------------------------------
# 一键启动（2026-10-01）：本文件现在是**唯一**正式入口。
#
# ⚠ 这段必须在 `from app.config import ...` **之前**执行，位置不能挪。
#   模型端点（`settings.main_model.base_url`）是在 app.config 被导入的那一刻
#   就固化进冻结 dataclass 的。而 llama-server 到底跑在哪个端口，要看启动时
#   有没有端口冲突（8080 被占就退到 8090）。所以必须：
#       先定端口 -> 拉起 llama-server -> 写好 MODEL_BASE_URL -> 再导入 app.config
#   顺序反了的话，应用会照着 .env 里的 8080 去敲，而模型实际在 8090 ——
#   这正是本项目最忌讳的「配置读起来是真的」类缺陷。
#
# `entry_point` 传 `__name__ == "__main__"`：只有 `python app/main.py`
# （PyCharm 绿三角 / 调试）才算正式启动。`import app.main` 的场景（单测、
# uvicorn 装载）不会顺手拉起一个 7B 模型；需要时用 SMART_HOSPITAL_AUTOSTART=1。
# ---------------------------------------------------------------------------
from app.service_manager import (  # noqa: E402
    LlamaStartupError,
    bootstrap as _bootstrap_runtime,
    current_fastapi_port,
    degraded_start_allowed,
    ensure_llama_ready,
    plan_fastapi_port,
    plan_of_record,
    print_banner,
    shutdown_owned_llama,
)

_RUNTIME = _bootstrap_runtime(entry_point=__name__ == "__main__")

import asyncio  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app.config import APP_TITLE, APP_VERSION, PROJECT_ROOT, settings  # noqa: E402
from app.logging_config import get_logger, request_id_var, setup_logging  # noqa: E402

setup_logging()
logger = get_logger(__name__)

FRONTEND_DIR = PROJECT_ROOT / "frontend"

#: 后台 RAG 预热任务句柄（lifespan 启动时创建，退出时取消）。
_rag_warmup_task: asyncio.Task | None = None

#: 后台语料 stamp 自愈任务句柄（P1-D1-d；同上生命周期）。
_stamp_heal_task: asyncio.Task | None = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """应用生命周期：确保模型服务可用 + 建库建表 + 建立 MCP 会话，退出时逐项释放。

    第 45 节把 MySQL 定为永久化存储，且要求「启动时自动建库建表」，
    这样部署时不需要人工执行 SQL（`docs/schema.sql` 仍然导出，供 DBA 审阅）。

    第 25-29 节的 MCP 会话是**长生命周期**的：一次问诊要并发调 4 个专科工具，
    每个工具都重连一次既慢又会重复初始化服务端。所以在这里建立一次，
    全程复用（`mcp/client.py` 的 `start_mcp_client`）。

    ★ 一键启动（2026-10-01）
    ----------------------
    llama-server 的**启动**发生在模块级（`app/service_manager.bootstrap`，
    因为端口必须在 settings 冻结前定下来），这里做的第 2 步是**校验它此刻
    真的可用**，并打印 System Ready 横幅。

    校验不过就拒绝启动（`LlamaStartupError` 抛出 -> uvicorn 启动失败）。
    这是有意的：「服务活着但每个模型请求都失败」比「启动就明说不行」难排查得多。
    只在显式设置 `SMART_HOSPITAL_REQUIRE_MODEL=0` 时才降级继续。

    退出路径上，**自己启动的 llama-server** 由 `finally` 里的
    `shutdown_owned_llama` 停掉；被强杀（PyCharm 停止按钮）时则由 Windows
    Job Object 兜底（见 `service_manager._bind_child_to_job`）。
    复用别人实例时不会有任何动作。

    ⚠ MCP 起不来**不阻止服务启动**，只记一条 error
    --------------------------------------------------
    这是有意的降级：MCP 挂了只影响专科分析能力，而输入安检、急症短路、
    追问这些**不依赖 MCP** 的路径仍然可用——恰恰是风险最高的用户
    最需要那几条路径能用。整个服务因为一个可选组件起不来而拒绝启动，
    等于把可用性赌在依赖最脆弱的一环上。

    代价是「服务活着但专科分析全失败」，所以这条 error 日志必须显眼，
    且 `/api/health` 会把它报成 `mcp.ok = false`。
    """
    from app.db import dispose_engine, init_database

    try:
        if settings.mysql_auto_create:
            await init_database()
        else:
            logger.info("已跳过自动建库建表（MYSQL_AUTO_CREATE=false）")

        # 一键启动第 2 步：确认推理引擎此刻真的可用。
        # 排在对外提供服务之前是有意的 —— 「FastAPI 看着一切正常，直到第一个
        # 模型请求才报 502/连接失败」是明确要禁止的失败形态，那种错误既难归因，
        # 也让人以为是自己输入的问题。这里失败就直接拒绝启动。
        try:
            logger.info("%s", ensure_llama_ready())
        except LlamaStartupError as exc:
            if not degraded_start_allowed():
                logger.error("启动中止：%s", exc)
                raise
            # SMART_HOSPITAL_REQUIRE_MODEL=0：显式降级，只给「看页面/探活」用。
            logger.error("%s", exc)
            logger.error("按 SMART_HOSPITAL_REQUIRE_MODEL=0 继续启动，"
                         "本轮所有模型相关能力都将失败。")

        # 数据库建好之后再起 MCP：专科工具会读 Prompt 与模型配置，
        # 顺序反过来的话，MCP 起飞的日志会夹在建表日志中间，排查时很难读。
        await _start_mcp()

        # RAG 工程加速：后台非阻塞预热 BM25 常驻索引（设计 §3.5）。
        # 用 create_task 包住，启动不被拖慢；任务内部自带兜底，失败不影响服务。
        global _rag_warmup_task
        _rag_warmup_task = asyncio.create_task(_warmup_rag())

        # P1-D1-d：启动自愈语料 stamp（与 RAG_MODE 解耦，见该函数 docstring）。
        # 同样后台非阻塞；只读库 + 落一个小 JSON，不重算向量、不写 Milvus。
        global _stamp_heal_task
        _stamp_heal_task = asyncio.create_task(_heal_corpus_stamp())

        _announce_ready()
    except BaseException:
        # 启动阶段任何一步失败都要把自己拉起的 llama-server 收掉。否则解释器退出
        # 后它就成了孤儿，继续占着 6GB 显存，而用户只会看到「8080 被一个不认识
        # 的进程占着」。这里用 BaseException 是为了连 Ctrl-C 也覆盖到。
        shutdown_owned_llama("启动阶段失败，回滚")
        await dispose_engine()
        raise

    try:
        yield
    finally:
        # 取消可能仍在跑的 RAG 预热任务（后台任务，不能留到事件循环关闭）。
        if _rag_warmup_task is not None and not _rag_warmup_task.done():
            _rag_warmup_task.cancel()
        if _stamp_heal_task is not None and not _stamp_heal_task.done():
            _stamp_heal_task.cancel()
        # 释放顺序与启动顺序相反：先关 MCP（它的调用可能还在用模型客户端），
        # 再关模型客户端与数据库连接池，最后才停自己拉起的 llama-server
        # （此时不可能再有请求打过去了）。
        await _stop_mcp()

        from app.models import close_gateway

        await close_gateway()
        await dispose_engine()
        # 只管自己启动的那一个。复用别人实例时 _OWNED 为空，这里天然是空操作，
        # 不会误杀用户手工起的 llama-server，也不会误杀 Ollama 内部同名 runner。
        shutdown_owned_llama("main.py 退出")
        logger.info("资源已释放，服务退出")


async def _start_mcp() -> None:
    """建立 MCP 会话；失败只记录不中断启动（理由见 `lifespan`）。"""
    from app.mcp import start_mcp_client

    try:
        client = await start_mcp_client()
        logger.info("MCP 能力层就绪 | 工具=%s", client.tool_names())
    except Exception as exc:  # noqa: BLE001 - 见 lifespan 的说明
        logger.error(
            "MCP 能力层启动失败，本次运行将不具备专科分析能力 | %s: %s",
            type(exc).__name__,
            exc,
        )


async def _stop_mcp() -> None:
    """关闭 MCP 会话。关闭失败同样只记录——进程要退出了。"""
    from app.mcp import stop_mcp_client

    try:
        await stop_mcp_client()
    except Exception as exc:  # noqa: BLE001
        logger.warning("MCP 会话关闭异常 | %s", exc)


async def _warmup_rag() -> None:
    """后台预热 BM25 常驻索引（设计 §3.5）。

    背景：`retrieve_hybrid` 首次访问某专科库要 `list_units` + 重建 BM25
    （routing 库实测约 1s）。启动时预热可以把这份冷建成本挪出首个问诊请求。

    设计要求「**非阻塞 + 失败静默**」：

    - 非阻塞：`warmup` 内含同步 Milvus 调用，用 `asyncio.to_thread` 丢到线程池，
      不占用事件循环、也不拖慢启动。
    - 失败静默：这里 `try/except` 全兜底——预热失败最坏就是回到「首请求冷建」
      的旧行为，绝不能因为可选优化没跑成而让服务起不来。
    - 范围由 `RAG_BM25_WARMUP` 决定：`routing`（默认）/ `all` / `none`；
      仅 `RAG_MODE=hybrid` 时需要（其余模式不走 BM25）。
    """
    try:
        from app.rag.bm25_cache import bm25_cache
        from app.rag.config import config as rag_config
        from app.rag.schema import ROUTING_SPECIALTY

        if rag_config.mode != "hybrid":
            return
        scope = rag_config.bm25_warmup
        if scope == "none":
            return
        names = (
            list(rag_config.collections)
            if scope == "all"
            else [ROUTING_SPECIALTY]
        )
        # heal=True（默认）：warmup 会在构建前先补齐缺失的 .corpus_stamp.json
        # （P1-D1-d），使「条数变更」重新变为可察觉。只读库、不重算向量。
        await asyncio.to_thread(bm25_cache.warmup, names)
        logger.info("RAG BM25 常驻索引预热完成 | %s", names)
    except Exception as exc:  # noqa: BLE001 - 预热失败不影响服务
        logger.warning("RAG BM25 预热失败（未命中会自然回退重建）| %s", exc)


async def _heal_corpus_stamp() -> None:
    """启动时补齐缺失的语料 stamp（P1-D1-d），**与 RAG_MODE 解耦**。

    为什么单独起一个任务、而不是挂在 `_warmup_rag` 里
    ------------------------------------------------
    `_warmup_rag` 有 `if rag_config.mode != "hybrid": return` 这道闸 —— 而
    当前生产配置是 `RAG_MODE=vector`，BM25 通道根本没被启用，预热直接 return，
    自愈也就永远不跑。但 stamp 缺失的危害不止于 BM25：它让「语料变更」在
    *任何*依赖指纹的路径上都不可察觉，且将来把 mode 切到 `hybrid` 时会立刻
    继承一个「指纹不可靠」的缓存。故自愈**必须独立于 mode**。

    边界（严守 P1-D1 授权范围）
    --------------------------
    - **不重算 Embedding、不写 Milvus**：只 `count()` 读条数 + 落一个小 JSON；
    - **不覆盖已有真实指纹**（`selfheal_stamp` 内部对已存在条目直接跳过）；
    - **失败静默**：最坏回到「stamp 缺失」的现状，不影响服务启动与检索。
    """
    try:
        from app.rag.bm25_cache import bm25_cache

        healed = await asyncio.to_thread(bm25_cache.selfheal_stamp)
        if healed:
            logger.info("语料 stamp 启动自愈完成 | %s", healed)
        else:
            logger.info("语料 stamp 已就绪（无需自愈）")
    except Exception as exc:  # noqa: BLE001 - 自愈失败不影响服务
        logger.warning("语料 stamp 启动自愈失败（不影响检索）| %s", exc)


def _announce_ready() -> None:
    """打印 System Ready 横幅，并往 app.log 补一条可检索的摘要。

    横幅是给「点绿三角的人」看的，所以走 print（此时日志系统已就绪，但横幅需要
    在控制台对齐显示）；日志是给排障用的，两边内容不重复太多，各取所需。
    端口一律打印**实际值**，发生回退时同时写出请求值，避免用户按 8000 去访问
    一个实际跑在 8010 的服务。
    """
    port = current_fastapi_port(settings.port)
    plan = plan_of_record()
    print_banner(
        plan,
        fastapi_host=settings.host,
        fastapi_port=port,
        fastapi_requested=settings.port,
    )
    logger.info(
        "%s 启动完成 | 版本=%s | 访问=http://%s:%d | 模型端点=%s | 数据库=%s",
        APP_TITLE,
        APP_VERSION,
        settings.host,
        port,
        settings.main_model.base_url,
        settings.mysql_database,
    )


app = FastAPI(
    title=APP_TITLE,
    description=(
        "基于 LangGraph 的多 Agent 智能分诊服务。"
        "接收用户症状描述、图片与检查报告，"
        "经主 Agent 编排与专科子 Agent 分析后返回结构化分诊建议。"
        "**本服务仅供健康信息参考，不构成医疗诊断。**"
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """为每个请求分配关联 ID，并记录起止与耗时。"""
    request_id = uuid.uuid4().hex[:12]
    token = request_id_var.set(request_id)
    started = time.perf_counter()

    # 同时记在 `request.state` 上。原因：兜底异常处理器（下面的
    # `unhandled_exception_handler`）跑在 Starlette 的 ServerErrorMiddleware
    # 里，位置在**本中间件之外**——那时 contextvar 已经被 reset 回默认值，
    # 处理器拿到的 request_id 永远是 "-"，用户报障时给不出可查的编号。
    request.state.request_id = request_id

    logger.info("--> %s %s", request.method, request.url.path)

    try:
        response = await call_next(request)
    except Exception:
        # 注意：必须在重置 contextvar 之前记日志，否则会丢失 request_id
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.exception(
            "<-- 请求处理异常 | %s %s | 耗时=%dms",
            request.method,
            request.url.path,
            elapsed_ms,
        )
        request_id_var.reset(token)
        raise

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "<-- %s %s | 状态=%d | 耗时=%dms",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    response.headers["X-Request-ID"] = request_id
    request_id_var.reset(token)
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """兜底异常处理，避免把堆栈泄漏给客户端。

    `exc` 不参与组装响应，但**必须留在签名里**：Starlette 按参数类型
    注入异常对象，少一个参数就会把 handler 当成签名不匹配而跳过，
    结果是一个没有任何提示的 500。
    """
    # 从 request.state 取而不是从 contextvar：处理器跑在本中间件之外，
    # 那时 contextvar 已经还原了（详见中间件里的注释）。
    request_id = getattr(request.state, "request_id", "-")
    logger.exception("未捕获异常 | %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"服务内部错误，请稍后重试。（request_id={request_id}）",
            "status": "error",
        },
    )


from app.api import api_router, register_exception_handlers  # noqa: E402

# 领域异常 → HTTP 状态码的映射。必须在挂载静态资源之前注册：
# 静态资源挂在 "/"，后注册的处理器会接不到那些请求。
register_exception_handlers(app)
app.include_router(api_router)

# 前端静态资源挂在根路径。必须在路由注册之后挂载，
# 否则 "/" 会吞掉所有 API 请求。
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    logger.info("前端静态资源已挂载 | %s", FRONTEND_DIR)
else:
    logger.warning("未找到前端目录，仅提供 API | %s", FRONTEND_DIR)


def main() -> None:
    """唯一正式启动入口（PyCharm 绿色三角 / `python app/main.py`）。

    ⚠ 这里**刻意不开 `reload`**，并且直接传 `app` 对象而不是
    `"app.main:app"` 字符串。三个原因：

    1. **断点会失效**。`reload=True` 时 uvicorn 把真正的服务跑在一个
       子进程里，IDE 的调试器挂在父进程上，于是断点被静默跳过——
       这是 PyCharm + uvicorn 最经典的坑，现象不像报错那样好查，
       只会让人以为"断点没生效，可能是缓存问题"。

    2. **脚本会被执行两遍**。`reload=True` + 直接执行脚本文件时，
       reloader 会重新执行一次本文件，日志里出现三次
       「前端静态资源已挂载」（模块名分别是 `__main__` / `__mp_main__`
       / `app.main`），并多构造一个根本没人用的 FastAPI 实例。
       功能上无害，但会让启动日志看起来像出了问题。

    3. **一键启动会跑两遍**。本文件的模块级会拉起 llama-server；
       reload 的父进程与子进程各执行一次，就会出现「两个进程抢着管模型服务」
       的荒唐局面。要热重载请用 `./scripts/serve.sh`（`SMART_HOSPITAL_AUTOSTART`
       默认关闭，它只起 FastAPI）。

    端口在这里回退：uvicorn 绑不上端口会直接 `SystemExit(1)`，用户只会看到
    「进程没了」。所以先自己挑一个能绑的端口（8000 -> 8010 -> 7990 ...），
    再交给它。本机实测 8000 长期被 Milvus 的 attu 占着，这条回退是必需的。
    """
    import uvicorn

    port = plan_fastapi_port(settings.host, settings.port)
    if port != settings.port:
        logger.warning(
            "端口 %d 已被占用，FastAPI 自动改用 %d | 访问地址 http://%s:%d",
            settings.port, port, settings.host, port,
        )
    uvicorn.run(app, host=settings.host, port=port)


if __name__ == "__main__":
    main()
