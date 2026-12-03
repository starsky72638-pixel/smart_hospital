"""医疗上下文记忆（对应完善程序文档第 11、42、43 节）。

职责边界：**把 `MedicalContext` 在数据库与图之间搬运，并定义两轮之间怎么合并。**

第 42 节要求记忆里保存「用户基本信息、当前症状、已确认症状、时长、变化、
已完成专科分析」。这些落在 `sessions.medical_context` 这一列 JSON 里，
本模块负责它 ↔ `MedicalContext` 对象的转换。

为什么是一个 JSON 列而不是一张宽表
---------------------------------
第 11 节的上下文还在演进（将来要加 CT / MRI / 病理图片、既往史、用药史）。
如果每个字段一列，每加一个字段就要一次 DDL 迁移，而本阶段的表结构是
`create_all` 自动建的——`create_all` **只建不存在的表，不会改已存在的表**，
也就是说加了列在老库上根本不生效，只会得到一堆 `Unknown column` 报错。
JSON 列让上下文的形状跟着 Pydantic 模型走，模型改了，存储自动跟上。

代价是**不能按症状字段建索引查询**。本阶段没有这个需求（历史检索是按
用户和会话查的，那两个都有索引）；真要做「按症状聚合统计」时，
应当另建宽表由 `symptom_records` 支撑，而不是把这一列拆开。

合并规则（`absorb`）
--------------------
一轮问诊结束后，把图产出合并进旧上下文。规则分三类：

| 字段 | 合并方式 | 理由 |
|---|---|---|
| `current_symptom` | 逐字段增量补齐 | 本轮没提到的字段不该被抹掉（第 43 节） |
| `media` | 按 `file_id` 覆盖 | 同一张图重新解析后，新的观察结果要替换旧的 |
| `completed_specialties` / `asked_*` | 并集 | 「发生过的事」只增不减 |
| `risk_level` | 取历史最高 | 已经提示过急症，后续轮次不能悄悄降回低风险 |

`risk_level` 取最高而不是取最新，是**故意的保守**：一旦某轮识别出 4 级信号，
后续轮次开局就带着这个等级，`routing.after_input_guardrail()` 会继续短路到
紧急响应。用户想「重新开始」应当新建会话，而不是在同一会话里让系统把
已经报警过的信号忘掉。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from app.db import repository as repo
from app.logging_config import get_logger
from app.schemas.symptom import MedicalContext, MediaAsset

logger = get_logger(__name__)


def _dedup(items: Sequence[str]) -> list[str]:
    """去重并保持顺序。"""
    return list(dict.fromkeys(str(item) for item in items if str(item)))


def _merge_media(
    prior: Sequence[MediaAsset], incoming: Sequence[MediaAsset]
) -> list[MediaAsset]:
    """按 `file_id` 合并附件，本轮解析结果覆盖历史。

    不按顺序合并：历史附件与本轮附件是两批不同的东西，顺序合并会让
    同一张图在列表里出现两次，而专科 Agent 看到「两张报告」会当成
    「做了两次检查」——这是会直接改变医疗判断的错误。
    """
    by_id: dict[str, MediaAsset] = {asset.file_id: asset for asset in prior}
    for asset in incoming:
        old = by_id.get(asset.file_id)
        if old is None:
            by_id[asset.file_id] = asset
        else:
            # 只在本轮解析出了内容时覆盖，否则保留历史观察结果
            by_id[asset.file_id] = old if not asset.observation else asset
    return list(by_id.values())


class MedicalContextMemory:
    """结构化医疗上下文的读写与跨轮合并。

    与 `ConversationMemory` 一样是无状态的，事务由调用方控制。
    """

    async def load(self, session: AsyncSession, session_id: str) -> MedicalContext:
        """读出一个会话的医疗上下文。

        上下文损坏（模型加了必填字段、手工改库改坏了）时**返回空上下文而不是抛错**：
        读不出记忆最多是「这一轮少一点背景」，而抛错会让这个会话永远打不开。
        """
        row = await repo.get_session(session, session_id)
        if row is None:
            return MedicalContext()

        raw = row.medical_context or {}
        try:
            return MedicalContext.model_validate(raw)
        except Exception as exc:  # noqa: BLE001 - 详见上方 docstring
            logger.warning(
                "医疗上下文解析失败，本轮按空上下文处理 | 会话=%s | %s", session_id, exc
            )
            return MedicalContext()

    async def save(
        self,
        session: AsyncSession,
        session_id: str,
        context: MedicalContext,
        *,
        risk_level: int | None = None,
        specialty_keys: Sequence[str] | None = None,
    ) -> None:
        """写回上下文，并同步会话表上的几个冗余列。

        `risk_level` / `specialty_keys` 是为了让历史列表能不解析 JSON 就
        显示出「这次是高风险的皮肤科咨询」，属于展示用的冗余，
        真相仍在 `medical_context` 里。
        """
        await repo.update_session_context(
            session,
            session_id,
            medical_context=context.model_dump(mode="json"),
            risk_level=risk_level,
            specialty_keys=list(specialty_keys) if specialty_keys is not None else None,
        )

    def absorb(
        self, context: MedicalContext, state: Mapping[str, Any]
    ) -> MedicalContext:
        """把一轮问诊的产出合并进上下文（第 42 节）。

        Args:
            context: 已有的上下文（`load()` 读出来的）。
            state: 图的输出状态（`MedicalState`）。缺失的键按「本轮没这条
                信息」处理，而不是按空值覆盖——第一轮问诊结束时
                `completed_specialties` 就是空的，那不该清掉历史记录。
        """
        # ---- 症状：增量补齐，本轮没提到的字段保持原样 ----
        symptom = state.get("symptom") or {}
        if symptom:
            from app.schemas.symptom import SymptomProfile

            context.merge_symptom(SymptomProfile.model_validate(symptom))

        # ---- 附件：按 file_id 覆盖合并 ----
        incoming = [
            MediaAsset.model_validate(item) for item in state.get("media") or []
        ]
        if incoming:
            context.media = _merge_media(context.media, incoming)

        # ---- 累积集合：并集 ----
        context.completed_specialties = _dedup(
            [*context.completed_specialties, *(state.get("completed_specialties") or [])]
        )
        context.asked_questions = _dedup(
            [*context.asked_questions, *(state.get("asked_questions") or [])]
        )
        context.asked_fields = _dedup(
            [*context.asked_fields, *(state.get("asked_fields") or [])]
        )
        context.emergency_signals = _dedup(
            [*context.emergency_signals, *(state.get("emergency_signals") or [])]
        )

        # ---- 风险：只升不降（保守方向，见模块文档）----
        merged_risk = int((state.get("risk") or {}).get("level", 0) or 0)
        context.risk_level = max(int(context.risk_level), merged_risk)

        # ---- 用户信息 ----
        nickname = str(state.get("user_nickname") or "")
        if nickname:
            context.user_nickname = nickname
        age_group = str(state.get("age_group") or "")
        if age_group:
            context.age_group = age_group

        return context

    async def load_media(
        self, session: AsyncSession, file_ids: Sequence[str]
    ) -> list[MediaAsset]:
        """按 id 取历史附件，用于把上一轮的资料带进本轮上下文（第 43 节）。

        只带「有哪些资料」与已解析出的观察结果，不重新解析一遍：
        重新解析要多花一次视觉模型调用，而内容根本没变。
        """
        if not file_ids:
            return []
        rows = await repo.list_files(session, file_ids)
        return [
            MediaAsset(
                file_id=row.id,
                kind=row.kind,
                name=row.original_name,
                observation=row.parsed_text or "",
            )
            for row in rows
        ]


#: 无状态，共用一个实例即可。
medical_context_memory = MedicalContextMemory()

__all__ = ["MedicalContextMemory", "medical_context_memory"]
