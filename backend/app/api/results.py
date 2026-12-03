"""结果查询接口（对应完善程序文档第 39、48、57 节）。

    GET /api/results/{session_id}   本轮/历史最终结果
    GET /api/results/{session_id}/specialties   各专科的原始意见

第 39 节的九段式回答是给用户看的；专科原始意见单独一个接口，
是给第 57 节的评估体系与人工复核用的——把四个专科的结构化输出
全塞进一个响应里，用户端的响应会大出一个数量级，而 99% 的用户不看它。

第 57 节的评估体系只留接口不实现（第 70 节的 MVP 范围），
但「结果 + 专科意见 + Trace」这三样东西现在就必须落库且可查，
否则将来做评估时要回头补的数据已经丢了。
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from app.api.deps import CurrentUserDep
from app.db import repository as repo
from app.db.engine import session_scope
from app.graph.answer import risk_advice, risk_badge
from app.logging_config import get_logger
from app.schemas.common import RiskLevel
from app.schemas.result import ResultOut, ResultSections, RiskInfo
from app.services.errors import NotFoundError
from app.services.session_service import session_service

logger = get_logger(__name__)

router = APIRouter(tags=["results"])


@router.get(
    "/api/results/{session_id}", response_model=ResultOut, summary="取最终结果"
)
async def get_result(
    session_id: str,
    user: CurrentUserDep,
    index: int = Query(
        default=-1,
        description="第几次结果，-1 表示最新一次（多轮问诊会有多条）",
    ),
) -> ResultOut:
    """取会话的最终九段式结果（第 39、48 节）。

    一次问诊可能产生多条结果：用户补充信息后系统会再分析一轮，
    每轮都有一条。默认给最新的那条，历史轮次可以按 `index` 取。
    """
    await session_service.require_owned(session_id, user_id=user.id)

    async with session_scope() as session:
        rows = await repo.list_results(session, session_id=session_id)
        # 急症信号记在医疗上下文里（`emergency_signals`），不在结果行上。
        # 它是**会话级累积**的：某个信号可能来自更早的一轮，
        # 而结果行只保存当轮的风险等级。前端用它来解释「为什么是高风险」，
        # 所以要如实带上，并在契约注释里说清这是累积值。
        session_row = await repo.get_session(session, session_id)
        signals = list((session_row.medical_context or {}).get("emergency_signals") or [])

    if not rows:
        raise NotFoundError("这个会话还没有生成分析结果。")

    if index < 0:
        index = len(rows) + index
    if not (0 <= index < len(rows)):
        raise NotFoundError(f"结果序号超出范围：{index}（共 {len(rows)} 条）")

    row = rows[index]
    level = int(row.risk_level or 0)
    # 不可用专科在 `fused` 里（第 64 节：调用失败的专科要如实列出来）。
    # 空列表与「没查过」是两回事，"查询失败" 不能就这样变成 "都成功了"。
    fused = dict(row.fused or {})

    return ResultOut(
        id=row.id,
        session_id=row.session_id,
        trace_id=row.trace_id,
        risk=RiskInfo(
            level=level,
            label=risk_badge(level),
            advice=risk_advice(level),
            is_emergency=level >= int(RiskLevel.EMERGENCY),
            signals=signals,
        ),
        answer=row.answer or "",
        sections=ResultSections.model_validate(row.sections or {}),
        unavailable_specialties=list(fused.get("unavailable_specialties") or []),
        created_at=row.created_at,
    )


@router.get(
    "/api/results/{session_id}/specialties",
    summary="取各专科的原始意见",
)
async def get_specialty_results(
    session_id: str, user: CurrentUserDep
) -> dict[str, Any]:
    """返回四个专科（含失败的）的结构化输出（第 20、64 节）。

    失败的专科**照原样返回**，`status` 字段说明是哪种失败
    （`unavailable` = 调用失败，第 64 节要求如实告知）。
    把它们过滤掉会让调用方以为「这个专科没被分析过」，
    而事实是「分析过但没成功」——这两件事对排查完全不同。
    """
    await session_service.require_owned(session_id, user_id=user.id)

    async with session_scope() as session:
        rows = await repo.list_specialty_analyses(session, session_id=session_id)

    return {
        "session_id": session_id,
        "total": len(rows),
        "items": [
            {
                "specialty": row.specialty,
                "status": row.status,
                "error": row.error,
                "risk_level": row.risk_level,
                "model": row.model,
                "prompt_id": row.prompt_id,
                "prompt_version": row.prompt_version,
                "latency_ms": row.latency_ms,
                "created_at": row.created_at,
                "result": row.payload,
            }
            for row in rows
        ],
    }


__all__ = ["router"]
