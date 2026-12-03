"""LangGraph State 定义（对应完善程序文档第 13 节）。

职责边界：只定义状态形状与读写辅助函数，不含节点逻辑。

第 13 节要求状态覆盖六类：
    用户状态 / 对话状态 / 症状状态 / 多模态状态 / Agent 状态 / 医疗安全状态

为什么状态里存 dict 而不是 Pydantic 对象
---------------------------------------
LangGraph 的 State 会被 `langgraph dev` 的 checkpointer 序列化。
Pydantic 模型不是纯数据，序列化/反序列化容易在不同版本间出问题；
纯 dict/list/str/int 则始终安全。因此状态里统一放**JSON 形状的数据**，
在节点边界用 `app.schemas` 里的模型做校验与业务操作。

`as_symptom()` / `as_risk()` 等辅助函数就是这层「形状 ↔ 模型」的转换点，
放在本模块是为了让各节点不必各自重复 `SymptomProfile(**state["symptom"])`。

⚠ 并行写入的字段必须带 reducer
--------------------------------
主图会把 0~4 个专科节点并行分发。LangGraph 1.x 规定：**同一个超步内被
多个节点写入的 key，必须用 `Annotated` 声明合并函数**，否则抛
`InvalidUpdateError: Can receive only one value per step`。

被多个并行专科节点写入的 key 一共有三个，都必须声明 reducer：

| key | reducer | 为什么 |
|---|---|---|
| `specialist_results` | `merge_dict` | 每个专科写自己那一条 |
| `completed_specialties` | `merge_unique` | 每个专科追加自己的 key |
| `current_stage` | `last_value` | 每个专科都写进度，值相同，谁最后写都行 |

漏掉任何一个，第一个「命中多个专科」的用户就会撞上
`InvalidUpdateError: Can receive only one value per step`。
单专科的用例不会暴露这个问题——它只在并行分支真正同时返回时才出现。
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from app.schemas.agent_io import InputAnalysis, RiskAssessment, RoutingDecision
from app.schemas.symptom import MedicalContext, MediaAsset, SymptomProfile


def merge_dict(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """按 key 合并两个字典，右侧优先。

    用作并行专科节点的 reducer。刻意按 key 合并而不是列表追加：
    专科结果的到达顺序由 LangGraph 决定（既非声明顺序也非完成顺序），
    按 key 归并后，融合节点读到的结构才是确定的。
    """
    return {**left, **right}


def merge_unique(left: list[str], right: list[str]) -> list[str]:
    """合并两个字符串列表并去重，保持左侧优先的顺序。

    用于 `completed_specialties` / `asked_questions` 这类**累积集合**：
    它们表达的是「已经发生过的事」，重复记录没有意义，
    而并行分支各自追加时顺序本来就不确定。
    """
    return list(dict.fromkeys([*left, *right]))


def last_value(left: Any, right: Any) -> Any:
    """右侧覆盖左侧。

    用于 `current_stage` 这类**状态显示字段**：并行专科节点都会写它，
    写进去的值又完全相同（都是「正在进行专科评估」），
    所以「谁最后写的」不影响语义，只是 LangGraph 要求并发写必须有 reducer。
    """
    return right


class MedicalState(TypedDict, total=False):
    """多模态问诊的共享状态（第 13 节六类状态）。

    使用 `total=False`：多轮问诊是逐步补齐信息的，状态字段在不同阶段
    本来就允许缺失（例如第一轮还没有 `fused`）。
    """

    # ---- 用户状态（第 13 节）----
    session_id: str
    user_id: str
    user_nickname: str
    age_group: str
    trace_id: str

    # ---- 对话状态（第 13 节）----
    user_text: str
    """本轮用户输入。"""

    attachment_ids: list[str]
    """本轮附带的文件引用（第 44 节：只传引用，不传二进制）。"""

    round_index: int
    """当前是第几轮对话。"""

    prior_summary: str
    """上一轮的结论摘要。

    第 43 节明确反对把完整聊天历史塞进上下文（Token 增长、信息混乱、
    旧症状影响当前判断），所以历史以**结构化摘要**形式带入，而不是原文。
    """

    # ---- 症状状态（第 13 节）----
    symptom: dict[str, Any]
    """`SymptomProfile` 的 dict 形状。"""

    # ---- 多模态状态（第 13 节）----
    media_files: list[dict[str, Any]]
    """**本轮**附件的待解析清单，每项为 `{file_id, kind, name, path}`。

    由 Service 层填充。刻意只放**文件路径**而不是字节或 data URL：

    第 44 节要求 State 只保存文件引用，而这里还有一层现实原因——
    图片的 data URL 有几百 KB，进了 State 就会在每个超步被 checkpointer
    序列化一遍（一轮问诊十几个超步）。读盘与编码在 `multimodal_analysis`
    节点内部完成，用完即弃，State 里始终只有路径。
    """

    media: list[dict[str, Any]]
    """`MediaAsset` 的 dict 列表（**累计**，含历史轮次的资料）。

    `initial_state()` 用医疗上下文记忆里的历史资料初始化它；
    `multimodal_analysis` 再把本轮解析结果并入，而不是覆盖。
    专科 Agent 因此既看得到这次的化验单，也看得到上次的。
    """

    image_observations: list[dict[str, Any]]
    """`MediaObservation` 的 dict 列表，由多模态节点产出。"""

    multimodal_summary: str
    """多模态信息汇总。"""

    # ---- Agent 状态（第 13 节）----
    intent: str
    """`IntentType` 的值。"""

    current_stage: Annotated[str, last_value]
    """当前阶段，用于第 47 节的前端状态展示。

    ⚠ 带 reducer：并行的专科节点每个都会写它（写的是同一个值）。
    """

    routing: dict[str, Any]
    """`RoutingDecision` 的 dict 形状。"""

    completed_specialties: Annotated[list[str], merge_unique]
    """历史轮次里已经分析过的专科 key（第 42 节 Medical Context Memory）。

    ⚠ 带 reducer：并行的专科节点每个都会追加自己的 key。
    没有它会在第一个多专科问题上抛 `InvalidUpdateError:
    At key 'completed_specialties': Can receive only one value per step`。
    """

    asked_questions: list[str]
    """历史轮次里已经问过用户的问题（第 13 节「已询问信息」）。

    追问节点据此去重（第 12 节「生成追问」）：同一件事反复问，
    用户会直接放弃问诊。只保留「问过什么」，不保留用户的回答——
    回答已经被抽取进 `symptom` 了，这里再存一份就有两个真相来源。
    """

    asked_fields: list[str]
    """已经追问过的**信息字段**（`duration` / `triggers` 等）。

    与 `asked_questions` 并列而不是合并：那是「问过哪句话」，这是「要过哪类
    信息」。`asked_questions` 只能做字面去重，挡不住「持续多久了」和
    「大概几天了」被当成两个问题；而决定该不该再问一轮的是后者。
    """

    specialist_requests: dict[str, dict[str, Any]]
    """专科 key → `SpecialistRequest` 的 dict。由 dispatch 节点单点写入。"""

    specialist_results: Annotated[dict[str, dict[str, Any]], merge_dict]
    """专科 key → `SpecialistResult` 的 dict。

    ⚠ 由多个并行专科节点写入，**必须**带 reducer。
    """

    # ---- 医疗安全状态（第 13 节）----
    risk: dict[str, Any]
    """`RiskAssessment` 的 dict 形状。"""

    emergency_signals: list[str]
    """命中过的急症信号 id（规则层，第 41 节）。"""

    rule_signals: list[str]
    """命中过的急症信号**中文名**（规则层，第 41 节）。

    与 `emergency_signals` 的区别是 id 与展示名的区别：
    id 用于去重与统计，中文名用于直接说给用户听
    （`safety.emergency_response_text()` 就是拿它逐条列出的）。
    """

    rule_risk_level: int
    """规则层给出的风险等级 0-4。

    与 `risk`（模型层 + 合并后的结论）分开存，是为了让「规则说了什么」
    在 Trace 和测试里可见。合并后的结论只能看到最大值，
    定位不出「是规则抬上去的还是模型识别到的」。
    """

    fused: dict[str, Any]
    """`FusionResult` 的 dict 形状。"""

    final_answer: str
    """第 39 节九段式最终回答（Markdown）。"""

    result_sections: dict[str, Any]
    """九段式结果的结构化版本，落库供第 57 节评估使用。"""

    followup_questions: list[str]
    """需要用户补充信息时的问题列表。"""

    needs_followup: bool
    """本轮是否需要用户补充信息（决定前端是否展示追问）。"""

    safety_flags: list[str]
    """输出安全校验发现的问题（第 41 节）。"""

    finished: bool
    """本轮是否产出了最终结果。"""


# ---------------------------------------------------------------------------
# 形状 ↔ 模型 的转换辅助
# ---------------------------------------------------------------------------


def as_symptom(state: MedicalState) -> SymptomProfile:
    """从状态取结构化症状（缺失时返回空对象）。"""
    return SymptomProfile.model_validate(state.get("symptom") or {})


def as_medical_context(state: MedicalState) -> MedicalContext:
    """从状态组装多模态医疗上下文（第 11 节）。

    把散落在状态里的用户信息 / 症状 / 媒体 / 已完成专科 / 风险
    聚合成第 11 节要求的统一对象，供专科 Agent 消费。
    """
    ctx = MedicalContext(
        user_nickname=state.get("user_nickname", ""),
        age_group=state.get("age_group", ""),
        current_symptom=as_symptom(state),
        media=[MediaAsset.model_validate(item) for item in state.get("media") or []],
        completed_specialties=list(state.get("completed_specialties") or []),
        asked_questions=list(state.get("asked_questions") or []),
        asked_fields=list(state.get("asked_fields") or []),
        risk_level=int((state.get("risk") or {}).get("level", 0)),
        emergency_signals=list(state.get("emergency_signals") or []),
    )
    return ctx


def as_input_analysis(state: MedicalState) -> InputAnalysis:
    """从状态取意图分析结果。"""
    return InputAnalysis.model_validate(
        {
            "intent": state.get("intent", ""),
            "has_symptom": bool(state.get("symptom")),
            "has_image": any(
                item.get("kind") == "image" for item in state.get("media") or []
            ),
            "has_report": any(
                item.get("kind") == "report" for item in state.get("media") or []
            ),
        }
    )


def as_risk(state: MedicalState) -> RiskAssessment:
    """从状态取风险评估。"""
    return RiskAssessment.model_validate(state.get("risk") or {})


def as_routing(state: MedicalState) -> RoutingDecision:
    """从状态取路由决策。"""
    return RoutingDecision.model_validate(state.get("routing") or {})


def initial_state(
    *,
    session_id: str,
    user_id: str,
    user_nickname: str,
    trace_id: str,
    user_text: str,
    attachment_ids: list[str] | None = None,
    media_files: list[dict[str, Any]] | None = None,
    medical_context: MedicalContext | None = None,
    round_index: int = 1,
    prior_summary: str = "",
) -> MedicalState:
    """构造一次问诊的初始状态。

    由 Service 层调用（`app/services/agent_service.py`）。把「从数据库
    恢复的记忆」转换成「图的输入状态」这一动作集中在这里，
    避免 API/Service 层各自拼装出一致性不同的状态。

    Args:
        media_files: 本轮附件的待解析清单 `{file_id, kind, name, path}`。
            与 `medical_context.media` 是两回事：后者是**已经解析过**的
            历史资料，前者是**这一轮要现场解析**的文件。
    """
    ctx = medical_context or MedicalContext()
    return MedicalState(
        session_id=session_id,
        user_id=user_id,
        user_nickname=user_nickname,
        # 必须从医疗上下文搬过来：`safety.screen_input()` 靠它给老人 / 儿童 /
        # 孕妇的规则命中**加一级**（第 14.4 节）。漏了这一行，那条低位阈值
        # 就永远不生效，而且不会报错——只是所有易感人群都被按普通成人处理。
        age_group=ctx.age_group,
        trace_id=trace_id,
        user_text=user_text,
        attachment_ids=list(attachment_ids or []),
        media_files=list(media_files or []),
        round_index=round_index,
        prior_summary=prior_summary,
        symptom=ctx.current_symptom.model_dump(),
        media=[asset.model_dump() for asset in ctx.media],
        completed_specialties=list(ctx.completed_specialties),
        asked_questions=list(ctx.asked_questions),
        asked_fields=list(ctx.asked_fields),
        specialist_results={},
        specialist_requests={},
        image_observations=[],
        emergency_signals=list(ctx.emergency_signals),
        rule_signals=[],
        rule_risk_level=int(ctx.risk_level),
        followup_questions=[],
        safety_flags=[],
        needs_followup=False,
        finished=False,
    )


__all__ = [
    "MedicalState",
    "as_input_analysis",
    "as_medical_context",
    "as_risk",
    "as_routing",
    "as_symptom",
    "initial_state",
    "last_value",
    "merge_dict",
    "merge_unique",
]
