"""主图的条件边与分支策略（对应完善程序文档第 12、15、16、42、62 节）。

职责边界：**只做「下一步去哪」的决定**，不含任何模型调用与状态写回。

为什么单独一个模块
------------------
条件边在主图里是**安全性的一部分**，不是实现细节：

- 第 15 节「Safety First」要求高风险短路发生在专科分析**之前**。
  短路点的判断写在这里，它就该和节点逻辑分开放——
  混在节点文件里，这条硬要求会淹没在十几个函数的实现细节中。
- 条件边是纯函数（状态进、字符串出），因此可以脱离图直接单测。
  第 58 节的「Graph 层测试」主要就是这个文件的测试。

本模块的所有函数都是**纯函数**：不改状态、不调模型、不看时钟。

⚠ 依赖方向
-----------
`nodes.py` 依赖本模块，本模块**不依赖** `nodes.py`。所以节点名常量
（`SPECIALTY_NODE` / `NO_SPECIALTY_NODE`）、追问轮数上限
（`MAX_FOLLOWUP_ROUND`）与「哪些字段算核心信息」（`CORE_FIELDS`）
都定义在这里——它们既是节点要知道的事实，也是分支要用的判据，
放在分叉发生的地方。
"""

from __future__ import annotations

from langgraph.types import Send

from app.config import settings
from app.config.agent_config import SPECIALTIES
from app.graph.state import MedicalState, as_risk, as_routing, as_symptom
from app.logging_config import get_logger
from app.schemas.common import RiskLevel
from app.schemas.symptom import FIELD_LABELS

logger = get_logger(__name__)

#: 专科分析的图节点名。所有专科共用这一个节点，靠 `Send` 载荷区分——
#: 理由见 `route_specialties()`。
SPECIALTY_NODE = "specialty_analysis"

#: 没有专科可路由时的承接节点名。
NO_SPECIALTY_NODE = "no_specialty"

#: 追问最多进行到第几轮（第 12 节「信息是否足够」）。
#:
#: 超过就直接进专科分析。信息不足可以追问，但不能把用户困在追问循环里——
#: 那比基于残缺信息给建议更让人放弃使用。
MAX_FOLLOWUP_ROUND = 3

#: 单轮最多调用几个专科。防止路由「为了全面」把所有专科都选上，
#: 那会让一次问诊的耗时和成本成倍增长。
MAX_SPECIALISTS_PER_ROUND = 4

#: 判定「信息是否足够」时关心的字段（第 12 节「信息是否足够」）。
#:
#: 只收这三个，刻意不是越多越好：部位决定该找哪个专科，主要症状决定该找它看什么，
#: 持续时间决定该多急。其余字段（诱因、缓解因素、时间特点）要么专科自己会在
#: `focus_questions` 里问，要么对分诊结论影响很小。
#:
#: 每多要一个字段，就多一轮追问，而用户在追问线上的流失是陡峭的——
#: 问一个「不影响去哪看」的信息，代价是一次真实的风险。
CORE_FIELDS: tuple[str, ...] = ("body_part", "symptoms", "duration")


# ---------------------------------------------------------------------------
# 各分叉点
# ---------------------------------------------------------------------------


def after_input_guardrail(state: MedicalState) -> str:
    """输入安检之后：规则命中 4 级则短路到紧急响应（第 15、41 节）。

    这是全图**最早**的短路点，发生在任何模型调用之前。存在的意义不是省钱，
    而是：模型服务全部不可用时，胸痛的用户依然立刻拿到「去急诊」的提示。

    只看 `rule_risk_level`，不看模型结论——这时候模型还没跑过。

    第三条分支 `input_analysis`（P1-A1，2026-10-02）
    ------------------------------------------------
    `input_analysis` 已改为**不调模型的纯代码节点**，默认路径直接跳过它
    以省一次节点调度（见 `workflow._add_edges`）。本函数保留一条通往它的
    分支，用途只有一个：**给运维留一个不重启就能把该节点接回链路的开关**
    （`INTENT_NODE_ENABLED=1`），用于排查「某次问诊的 intent 为什么是空串」。
    正常生产不打开。

    Returns:
        目标节点名。默认 `input_analysis` 分支返回 `multimodal_analysis`。
    """
    if int(state.get("rule_risk_level") or 0) >= int(RiskLevel.EMERGENCY):
        logger.warning(
            "输入安检命中 4 级，短路至紧急响应 | 信号=%s", state.get("rule_signals")
        )
        return "emergency_response"
    if intent_node_enabled():
        return "input_analysis"
    return "multimodal_analysis"


def intent_node_enabled() -> bool:
    """是否把 `input_analysis` 接回主链路（排查用，默认关）。

    ⚠ 这是**默认关的排查开关**，不是性能开关。打开它不会让结果更准
    （该节点的产物 `intent` 全仓无人消费），只会让每次请求多一次节点跳转。
    """
    return bool(getattr(settings, "intent_node_enabled", False))


def after_risk_screening(state: MedicalState) -> str:
    """风险初筛之后：急症短路，否则决定要不要先追问（第 12、15 节）。

    三路：

    - `emergency_response` —— 初筛（模型 + 规则合并后）达到 4 级。
      第 15 节硬要求：高风险不进入专科分析，直接给就医指引。
    - `followup_ask` —— 信息不足以支撑专科路由，且还没问够轮数。
    - `dispatch` —— 其余情况，直接进专科分析。

    ⚠ 短路用的是**合并后**的 `risk.level`，不是模型那一路的结论。
    规则层识别出急症而模型没识别到时（这正是独立安全层的存在意义），
    这里同样必须短路。
    """
    risk = as_risk(state)
    if int(risk.level) >= int(RiskLevel.EMERGENCY):
        logger.warning("风险初筛达到 4 级，短路至紧急响应 | 来源=%s", risk.source)
        return "emergency_response"
    if should_ask_followup(state):
        return "followup_ask"
    return "dispatch"


def should_ask_followup(state: MedicalState) -> bool:
    """信息是否不足以支撑一次专科分析（第 12 节「信息是否足够」）。

    这是一个**代码层的门槛**，不是最终判断——真正的「问什么」由
    `followup_ask` 节点里的模型决定，模型随时可以回答「不需要补充」。

    代码只管三件模型判断不了的事：

    1. **轮数上限**。`round_index` 是图的事实，模型看不到。
       追问不能无限进行——把用户困在追问循环里，比基于残缺信息给建议更糟。
    2. **这个字段是不是已经要过了**。看 `asked_fields` 而不是
       `asked_questions`：后者只能做字面比对，挡不住「持续多久了」被
       改写成「大概几天了」再问一遍。用户没回答就说明他不愿意答或不知道，
       换个说法再问一次只会显得系统没在听。
    3. **是不是已经出过结果了**（`finished`）。已经给了完整回答的一轮，
       不该再回头追问。
    """
    if state.get("finished"):
        return False

    if int(state.get("round_index") or 1) >= MAX_FOLLOWUP_ROUND:
        logger.info("已达到追问轮数上限 %d，直接进入专科分析", MAX_FOLLOWUP_ROUND)
        return False

    pending = missing_core_fields(state)
    if not pending:
        return False

    already_asked = set(state.get("asked_fields") or [])
    fresh = [field for field in pending if field not in already_asked]
    if not fresh:
        logger.info("核心字段 %s 都已经追问过但用户没有补充，不再重复追问", pending)
        return False

    logger.info("信息不足，追问字段=%s", fresh)
    return True


def missing_core_fields(state: MedicalState) -> list[str]:
    """`CORE_FIELDS` 里还没有值的字段（保持 `CORE_FIELDS` 的顺序）。"""
    symptom = as_symptom(state)
    return [field for field in CORE_FIELDS if not getattr(symptom, field, None)]


def after_followup(state: MedicalState) -> str:
    """追问之后：要追问就结束本轮，否则继续去专科分析（第 12 节）。

    `followup_ask` 节点会再问一次模型「到底要不要追问」（模型可能判断
    信息已经够了）。所以这里是看**节点的结论**而不是直接结束：
    模型说不用问了，主图就照常往下走，而不是白等用户一轮。
    """
    return "followup_ask" if state.get("needs_followup") else "dispatch"


def route_specialties(state: MedicalState) -> list[Send]:
    """分派之后：派发本轮要跑的专科（第 16、62 节）。

    返回 `Send` 列表而不是节点名列表。这个选择看起来像绕远路，
    但它是被 LangGraph 的实际语义逼出来的：

    ❌ **「每个专科一个节点 + 条件边选子集 + `add_edge([四个], 汇聚)`」不成立。**
    `add_edge` 的文档原话是「会等待**全部** start 节点完成」。路由只选中两个
    专科时，另外两个永远不运行，汇聚节点永远等不到 → 图静默终止：
    没有 `fused`、没有 `final_answer`，用户界面一片空白。
    这个错误在 mock 模式下**看不见**，因为 mock 路由默认返回全部四个专科，
    正好凑齐等待条件；真实模型路由到一两个专科时才会暴露。

    ✅ `Send` 的语义正是这里需要的（已实测验证）：同一个节点被派发 N 次、
    在同一个超步并行执行，下游 `result_fusion` **恰好运行一次**，
    各次返回值按 reducer 合并回父状态。N = 1 与 N = 4 都成立。

    并行的调度因此仍由图的超步机制负责（第 62 节），而不是在 `dispatch`
    节点里自己 `asyncio.gather` —— 后者会绕开超步，每个专科的 Trace span
    与前端的阶段推送都会丢掉。

    **绝不能返回空列表**：空列表 = 一个分支都不激活 = 图提前结束。
    没有匹配到专科时派发 `no_specialty`，见 `nodes.no_specialty()`。

    专科 key 会先与注册表求交集：模型偶尔会返回目录里没有的 key
    （幻觉或旧版目录残留），直接 `Send` 过去会抛 `Unknown node`，
    把一次问诊变成 500。
    """
    decision = as_routing(state)
    requests = dict(state.get("specialist_requests") or {})
    known = {spec.key for spec in SPECIALTIES}
    selected = [key for key in decision.specialties if key in known]

    unknown = [key for key in decision.specialties if key not in known]
    if unknown:
        logger.error("路由返回了未注册的专科，已忽略 | %s", unknown)

    sends = [
        # P1-B4：把本轮附件一起递给专科节点。`specialty_analysis` 只拿 Send 载荷、
        # 看不到整张 state，而"本轮到底有没有图"是清洗脑补图片的必要条件
        # （有图时"看不清"是合法观察，不能删）。
        Send(
            SPECIALTY_NODE,
            {
                "specialty": key,
                "request": requests[key],
                "has_media": bool(state.get("media") or []),
            },
        )
        for key in selected
        if key in requests
    ]

    if not sends:
        logger.info("本轮没有匹配到任何专科，派发 no_specialty 分支")
        return [Send(NO_SPECIALTY_NODE, {})]

    logger.info("派发专科分析 | %s", [item for item in selected])
    return sends


__all__ = [
    "CORE_FIELDS",
    "MAX_FOLLOWUP_ROUND",
    "MAX_SPECIALISTS_PER_ROUND",
    "NO_SPECIALTY_NODE",
    "SPECIALTY_NODE",
    "after_followup",
    "after_input_guardrail",
    "after_risk_screening",
    "missing_core_fields",
    "route_specialties",
    "should_ask_followup",
]
