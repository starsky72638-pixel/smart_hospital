"""健康检查与自检接口（对应完善程序文档第 48 节 `/api/health`）。

职责边界：只做**只读探测**，不修改任何状态。

这个接口的存在意义是部署后一眼看出「服务是活的，但某个依赖没配好」，
所以每一项探测都自己吞掉异常并转成结果字段，绝不因为某个依赖挂了而返回 500。
"""

from __future__ import annotations

from fastapi import APIRouter

from app.config import APP_VERSION, settings
from app.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["system"])


async def _check_database() -> dict[str, object]:
    """探测 MySQL 连通性并返回版本号。"""
    from sqlalchemy import text

    from app.db import session_scope

    try:
        async with session_scope() as session:
            result = await session.execute(text("select version()"))
            version = result.scalar_one()
        return {"ok": True, "version": str(version), "database": settings.mysql_database}
    except Exception as exc:  # noqa: BLE001 - 健康检查不应抛错
        logger.warning("数据库自检失败 | %s", exc)
        return {"ok": False, "error": str(exc)}


def _check_prompts() -> dict[str, object]:
    """确认 Prompt 层能加载全部模板及其版本号（第 33 节）。"""
    from app.prompts import get_prompt_manager

    try:
        templates = get_prompt_manager().list_prompts()
        return {
            "ok": bool(templates),
            "templates": len(templates),
            "versions": {t.id: t.version for t in templates},
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Prompt 层自检失败 | %s", exc)
        return {"ok": False, "error": str(exc)}


@router.get("/api/health", summary="健康检查")
async def health() -> dict:
    """返回服务、模型、数据库、Prompt 与 MCP 的当前状态。"""
    from app.models import get_gateway
    from app.models.gateway import timeout_circuit_snapshot

    return {
        "status": "ok",
        "version": APP_VERSION,
        "model": {
            "provider": settings.model_provider,
            "using_mock": settings.uses_mock,
            "api_key_configured": settings.has_api_key,
            **get_gateway().describe(),
            # A2（2026-10-01）：连续超时熔断状态。为什么要暴露：熔断命中时
            # 每一次模型调用都会直接失败（不碰服务端），运营侧必须能一眼分辨
            # 「服务端挂了」与「我们自己熔断了、拒绝再发」——否则会误判为服务端故障。
            "timeout_circuit": timeout_circuit_snapshot(),
        },
        "database": await _check_database(),
        "prompts": _check_prompts(),
        "mcp": _check_mcp(),
    }


def _check_mcp() -> dict[str, object]:
    """探测 MCP 能力层是否**真的可用**（第 25-29 节）。

    ⚠ 判据是 `client.is_running`（会话已建立），不是「对象构造出来了」。
    `get_mcp_client()` 是个懒加载单例，不启动服务也能拿到实例，
    但它的 `call_tool` 会抛「MCP 会话尚未建立」。只看对象存在就报
    `ok=True`，等于把「服务是活的，但依赖没接上」这个**唯一**需要
    健康检查来说明的场景给盖住了——运维看到全绿，而每一次专科调用
    都在失败，日志里只有 `MCP 专科调用失败 | 第2/2次`。
    """
    try:
        from app.mcp import get_mcp_client
    except ImportError as exc:
        return {"ok": False, "error": f"MCP 能力层未装配：{exc}"}

    try:
        client = get_mcp_client()
    except Exception as exc:  # noqa: BLE001
        logger.warning("MCP 自检失败 | %s", exc)
        return {"ok": False, "error": str(exc)}

    info: dict[str, object] = {
        "server": client.server_name,
        "transport": settings.mcp_transport,
        "tools": client.tool_names(),
    }
    if not client.is_running:
        # 应用没走到 lifespan 的启动钩子（比如被直接 import 当脚本跑），
        # 或者启动时 `start()` 失败了——两种都要如实报出来。
        return {**info, "ok": False, "error": "MCP 会话未建立（lifespan 未启动或启动失败）"}
    return {**info, "ok": True}


__all__ = ["router"]
