"""API 层入口（对应完善程序文档第 7.1、48 节）。

职责边界：只做**参数校验 → 调 Service → 组装响应**。
API 层不得包含任何业务逻辑、不得直接访问数据库、不得直接调用模型——
那是 `services/` 的职责（第 7.2 节）。

第 7.1 节把路由分为五组，对应本包下的五个模块：

    health.py    健康检查与自检
    session.py   轻量会话用户与历史会话
    chat.py      一轮问诊（含 SSE 阶段推送）
    files.py     图片 / 报告上传与读取
    results.py   最终结果查询

`deps.py` 不在五组里，它是鉴权依赖——第 66 节的权限检查**只有那一处实现**。

领域异常 → HTTP 状态码的映射写在这里
------------------------------------
`services/errors.py` 里的异常带 `status_code` 类属性，本模块用**一个**
异常处理器统一转换，而不是在每个路由里 `try/except`：

- 写一次，全部路由都受保护。新增路由时忘了捕获某个异常，
  得到的是一句「服务内部错误」，而不是一个泄漏堆栈的 500。
- Service 层因此可以只描述业务事实（「这个会话不存在」），
  不必知道 HTTP 的存在。将来接 CLI 或第 57 节的评估脚本时，
  同一套 Service 可以直接用。
"""

from __future__ import annotations

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.chat import router as chat_router
from app.api.files import router as files_router
from app.api.health import router as health_router
from app.api.results import router as results_router
from app.api.session import router as session_router
from app.logging_config import get_logger, request_id_var
from app.services.errors import ServiceError

logger = get_logger(__name__)

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(session_router)
api_router.include_router(chat_router)
api_router.include_router(files_router)
api_router.include_router(results_router)


def register_exception_handlers(app: FastAPI) -> None:
    """把 `ServiceError` 统一映射成 HTTP 响应。"""

    @app.exception_handler(ServiceError)
    async def _service_error_handler(_: Request, exc: ServiceError) -> JSONResponse:
        request_id = request_id_var.get()
        # 4xx 是调用方的问题，5xx 是我们的问题，日志级别分开：
        # 全是 error 的话，用户输错一个 id 就会在错误日志里制造一条噪音，
        # 真正需要报警的那条反而被淹掉。
        level = logger.warning if exc.status_code < 500 else logger.error
        level(
            "业务异常 | %s | 状态=%d | %s",
            type(exc).__name__,
            exc.status_code,
            exc.message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.message,
                "status": "error",
                "request_id": request_id,
            },
        )


__all__ = ["api_router", "register_exception_handlers"]
