"""Service 层的领域异常（对应完善程序文档第 7.2、48 节）。

为什么 Service 层不直接抛 `HTTPException`
----------------------------------------
那样做的问题不是「不好看」，而是**方向反了**：Service 层描述的是业务事实
（「这个会话不存在」「这不属于你」），HTTP 状态码是 API 层对事实的一种
表达方式。真抛 `HTTPException` 之后，将来接 CLI、定时任务或第 57 节的
评估脚本时，就会在非 HTTP 上下文里抛出一个 `fastapi` 的异常类。

API 层用一个异常处理器把本模块的异常统一映射成状态码，
映射关系只写一次，在这里是 `app/api/__init__.py`。
"""

from __future__ import annotations


class ServiceError(Exception):
    """Service 层异常的基类。"""

    #: 默认 HTTP 状态码，API 层据此映射。
    status_code: int = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(ServiceError):
    """请求的对象不存在。"""

    status_code = 404


class ForbiddenError(ServiceError):
    """对象存在，但不属于当前用户。

    ⚠ 与 `NotFoundError` 分开，是为了能区分「打错了 id」与「在翻别人的记录」。
    对外一律返回 404（不告诉调用方「这个 id 存在但不是你的」，那本身就是
    一次信息泄露），但日志里必须分得清——否则排查异常访问时会毫无头绪。
    """

    status_code = 404


class ValidationError(ServiceError):
    """参数在业务上不合法（大小超限、格式不支持等）。"""

    status_code = 400


class UpstreamError(ServiceError):
    """依赖的外部服务失败（模型、数据库、MCP）。"""

    status_code = 503


__all__ = [
    "ForbiddenError",
    "NotFoundError",
    "ServiceError",
    "UpstreamError",
    "ValidationError",
]
