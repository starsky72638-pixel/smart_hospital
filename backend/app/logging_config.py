"""日志配置（对应完善程序文档第 55 节可观测性）。

设计要点
--------
1. 控制台 + 滚动文件双输出。文件始终以 UTF-8 写入，滚动策略按大小。
2. 每条日志自动携带两个关联 ID：

   request_id —— HTTP 请求级，由 FastAPI 中间件分配（第 46/48 节的 API 层）。
   trace_id   —— **一次问诊级**，由问诊开始处分配（第 56 节要求「每次用户问诊
                 应该拥有一个完整 Trace」）。一次问诊可能横跨多个 HTTP 请求
                 （多轮对话），所以 trace_id 生命周期比 request_id 长。

   两者同时出现在日志里，才能回答第 55 节那些问题：为什么调用皮肤科、
   哪个 Agent 出错、用了哪个 Prompt 版本、最终风险等级是谁决定的。

3. **Windows 中文环境**：控制台默认编码是 GBK，而模型返回的分析结果几乎
   必然包含中文。若直接写入会抛 UnicodeEncodeError，让日志本身变成故障源。
   因此这里显式把标准流切到 UTF-8 并设置 errors="replace"——宁可个别字符
   显示为占位符，也绝不让日志把主流程带崩。
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from contextvars import ContextVar

from app.config import settings

# 当前 HTTP 请求的关联 ID。由 FastAPI 中间件在每个请求开始时设置。
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

# 当前问诊 Trace 的 ID。由 Service 层在开始一轮问诊时设置，
# 同一次问诊的所有节点、MCP 调用、模型调用日志都会自动携带。
trace_id_var: ContextVar[str] = ContextVar("trace_id", default="-")

# 当前会话 ID。便于按会话检索日志（第 55 节「按会话排查」）。
session_id_var: ContextVar[str] = ContextVar("session_id", default="-")

LOG_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(request_id)s | %(trace_id)s | "
    "%(session_id)s | %(name)-30s | %(message)s"
)
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

#: 模型调用账本的 logger 名（`models/repro.py` 往它写）。
#: 单独一个 logger 名 + 单独文件，是为了让账本行**只**落 JSONL：
#: 账本是给「跨两次跑 diff」用的机器可读数据，混进 app.log 就没法直接比对了。
LEDGER_LOGGER_NAME = "model_ledger"

#: 账本文件（相对 `settings.log_dir`）。滚动策略与 app.log 共用配置。
LEDGER_FILENAME = "model_calls.jsonl"

_configured = False


class ContextFilter(logging.Filter):
    """把 contextvar 中的关联 ID 注入每条日志记录。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        record.trace_id = trace_id_var.get()
        record.session_id = session_id_var.get()
        return True


def _force_utf8_std_streams() -> None:
    """把标准输出/错误流切到 UTF-8，避免 GBK 编码崩溃。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):  # 流不可重配（如已被重定向）
                pass


def setup_logging() -> None:
    """初始化根日志器。重复调用安全（幂等）。"""
    global _configured
    if _configured:
        return

    _force_utf8_std_streams()
    settings.log_dir.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    context_filter = ContextFilter()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    console.addFilter(context_filter)

    # 显式指定 encoding="utf-8"：Windows 下默认会用 GBK 写文件
    file_handler = logging.handlers.RotatingFileHandler(
        settings.log_dir / "app.log",
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(context_filter)

    root = logging.getLogger()
    root.setLevel(settings.log_level)
    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(file_handler)

    # 模型调用账本（P0）：一行一条 JSON，写入 logs/model_calls.jsonl。
    # propagate=False 是刻意的——账本行不应该重复出现在控制台与 app.log 里，
    # 否则每次调用会写三份。格式只用 %(message)s：账本行本身就是完整 JSON。
    ledger = logging.getLogger(LEDGER_LOGGER_NAME)
    ledger.setLevel(logging.INFO)
    ledger.propagate = False
    ledger.handlers.clear()
    ledger_handler = logging.handlers.RotatingFileHandler(
        settings.log_dir / LEDGER_FILENAME,
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    ledger_handler.setFormatter(logging.Formatter("%(message)s"))
    ledger.addHandler(ledger_handler)

    # 第三方库的 INFO 噪声较大，单独降级。
    # 新增 SDK（如 mcp / sqlalchemy）时在此追加，避免刷屏。
    for noisy in (
        "httpx",
        "httpcore",
        "openai",
        "urllib3",
        "asyncio",
        "watchfiles",
        "sqlalchemy.engine",
        "aiomysql",
        "mcp",
        "pymysql",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
    logging.getLogger(__name__).info(
        "日志系统就绪 | 级别=%s | 控制台 + 文件=%s",
        settings.log_level,
        settings.log_dir / "app.log",
    )


def get_logger(name: str) -> logging.Logger:
    """获取模块级 logger。"""
    return logging.getLogger(name)


__all__ = [
    "ContextFilter",
    "LEDGER_FILENAME",
    "LEDGER_LOGGER_NAME",
    "get_logger",
    "request_id_var",
    "session_id_var",
    "setup_logging",
    "trace_id_var",
]
