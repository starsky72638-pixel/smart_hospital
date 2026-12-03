"""LangGraph 主图装配（对应完善程序文档第 12、15、62 节）。

职责边界：**只负责把节点和边连起来**。节点逻辑在 `nodes.py`，
分叉判断在 `routing.py`，状态形状在 `state.py`。本模块是唯一
「能看到整张图的形状」的地方——想搞清楚一次问诊怎么走，读这一个文件。

第 12 节的流程图
----------------

```text
START ─→ input_guardrail ─→ input_analysis ─→ multimodal_analysis
      ─→ symptom_extraction ─→ risk_screening
                                    │
                     ┌──────────────┴──────────────┐
              高风险 │                              │ 普通
                     ↓                              ↓
          emergency_response              should_ask_followup?
                     │                    ┌─────────┴─────────┐
                     │                  是 │                   │ 否
                     │                    ↓                   ↓
                     │             followup_ask ──→(不用问)──→ dispatch
                     │                    │                   │
                     │                 (要问)          ┌──────┴──────┐
                     │                    │            ↓             ↓
                     │                    │   specialty_analysis  no_specialty
                     │                    │     （Send × N 并行）   （无专科可派）
                     │                    │            └──────┬──────┘
                     │                    │                   ↓
                     │                    │            result_fusion
                     │                    │                   ↓
                     │                    │            risk_review
                     │                    │                   ↓
                     │                    │              finalize
                     │                    │                   ↓
                     └────────────────────┴────────→ output_guardrail ─→ END
```

图中的 `specialty_analysis` 是一个节点，不是四个。`dispatch` 之后由 `Send`
把它并行派发 0~4 次（每次携带一个专科 key），详见第 2 点。

## 三个必须点明的装配决定

**1. 高风险短路的落点是 `END`，不是继续跑完再屏蔽。**
第 15 节「Safety First」要求高风险不进入专科分析。这里做成了**真的不进入**：
`emergency_response` 直接连 `END`。让图跑完再在前端把结果藏起来，
等于把「多花了四次模型调用」和「万一哪里漏了展示出来」两个问题都留着。
紧急提示的文案由安全层写死（`safety/emergency_response_text`），全程零模型调用。

**2. 专科并行由 `Send` + 图的超步机制负责，不用「四个节点 + 等待全部」。**
`dispatch` 的条件边返回 `list[Send]`，每个 `Send` 把同一个
`specialty_analysis` 节点连同一个专科 key 派发一次；LangGraph 在同一个超步内
并行执行这 N 次，下游 `result_fusion` **恰好运行一次**（第 62 节）。

⚠ 为什么不是「每个专科一个节点 + `add_edge([四个…], 'result_fusion')`」：
`add_edge` 的多起点语义是等待**全部**起点完成。路由只选中两个专科时，
另外两个节点永远不运行、汇聚永远等不到，**图会静默终止**——没有结果、
没有报错、前端一片空白。mock 模式看不出这个错，因为 mock 路由默认返回
全部四个专科，正好凑齐等待条件。详见 `routing.route_specialties()`。

这样做的收益不只是性能：

- 每个专科实例有自己的 Trace span 与阶段推送，用户能看到「正在进行眼科分析」；
- 哪个专科失败、失败在什么地方，在 Trace 里是分开的。

如果在 `dispatch` 里 `gather` 完再返回，上面两点全部消失——图上只有
一个名叫 dispatch 的节点，跑了 3 秒，然后什么也说不出来。

**3. 编译时不挂 checkpointer。**
第 42/43 节的记忆是**结构化医疗上下文**，落在 MySQL（`sessions` 表的
`medical_context` JSON 列），由 Service 层在每轮开始时读出来、
`initial_state()` 转成图输入。再挂一个 LangGraph checkpointer 就有了
第二个真相来源：两份状态会分叉，而且分叉的时刻恰好是「用户补充了症状
但落库失败」这种最需要一致的时候。

图的单轮执行本身是纯的：给定输入状态，产出输出状态。
跨轮的状态由 Service 层负责搬运。
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.config.agent_config import SPECIALTIES
from app.graph import nodes as N
from app.graph import routing as R
from app.graph.state import MedicalState
from app.logging_config import get_logger

logger = get_logger(__name__)

#: 图的名字。会出现在 `langgraph dev` 的界面与 Trace 里。
GRAPH_NAME = "smart_hospital"


def build_graph() -> StateGraph:
    """构造**未编译**的主图。

    分成 `build_graph()` / `get_graph()` 两层，是为了让测试能拿到
    未编译的对象做结构断言（节点集合、边集合），而不必先编译。
    """
    builder = StateGraph(MedicalState)

    _add_nodes(builder)
    _add_edges(builder)

    logger.info(
        "主图已装配 | 节点=%d | 专科=%s",
        len(builder.nodes),
        [spec.key for spec in SPECIALTIES],
    )
    return builder


def _add_nodes(builder: StateGraph) -> None:
    """注册全部节点。

    专科**不在这里逐个注册**——不论注册表里有几个科室，都只有
    `specialty_analysis` 这一个节点，靠 `Send` 载荷区分是哪个科室。
    新增一个科室只需在 `config/agent_config.py` 加一条 `SpecialtySpec`
    与一份 Prompt 模板，本函数不用改（第 26、73 节）。
    """
    builder.add_node("input_guardrail", N.input_guardrail)
    builder.add_node("input_analysis", N.input_analysis)
    builder.add_node("multimodal_analysis", N.multimodal_analysis)
    builder.add_node("symptom_extraction", N.symptom_extraction)
    builder.add_node("risk_screening", N.risk_screening)
    builder.add_node("emergency_response", N.emergency_response)
    builder.add_node("followup_ask", N.followup_ask)
    builder.add_node("dispatch", N.dispatch)
    # 所有专科共用这一个节点：`dispatch` 之后由 `Send` 按选中的专科
    # 并行派发 N 次。不要拆成「一个专科一个节点」，理由见
    # `routing.route_specialties()`（`add_edge` 的多起点语义会咬人）。
    builder.add_node(R.SPECIALTY_NODE, N.specialty_analysis)
    # 没有专科可路由时的承接节点。空分支列表会让图静默终止，
    # 详见 `routing.route_specialties()` 与 `nodes.no_specialty()`。
    builder.add_node(R.NO_SPECIALTY_NODE, N.no_specialty)
    builder.add_node("result_fusion", N.result_fusion)
    builder.add_node("risk_review", N.risk_review)
    builder.add_node("finalize", N.finalize)
    builder.add_node("output_guardrail", N.output_guardrail)


def _add_edges(builder: StateGraph) -> None:
    """连接全部边。

    路径映射（`path_map`）一律显式写出来，不用「返回目标节点名」的简写。
    代价是多几个字符串，收益是**图的结构在编译期就被校验**：
    映射里写错一个节点名，`add_conditional_edges()` 立刻抛错，
    而不是等某条分支第一次被走到时才在运行时炸掉。
    """
    # ---- 前段：安检 → 理解 → 抽取 → 初筛（第 12 节线性骨架）----
    builder.add_edge(START, "input_guardrail")

    # 最早的短路点：规则命中 4 级时，连意图识别都不做（第 15、41 节）
    #
    # ⚠ 条件边的 `path_map` 仍然显式写明两条路（`emergency_response` 与
    # `input_analysis`），只是**图上的默认落点改成了 `multimodal_analysis`**：
    # 既然 `input_analysis` 已经成为不调模型的纯代码节点（P1-A1），
    # 还要把每个请求都绕它一次，除了多一次节点调度与一次状态合并之外
    # 没有任何产出。改成直连后：
    #   - 正常路径（绝大多数）：guardrail → multimodal_analysis，省一次节点跳转；
    #   - 急症路径：guardrail → emergency_response，与改动前完全一致；
    #   - `input_analysis` 节点本身**保留已注册、可单独调用**，
    #     由 `routing.after_input_guardrail` 的第三条分支 `input_analysis`
    #     按需进入（`INTENT_NODE_ENABLED=1` 时可打开，见该函数的说明）。
    #
    # 这样做的边界是明确的：`intent` 字段在默认路径下不再被赋值（保持空串），
    # 与文档原方案 A1 的语义一致——它本来就无人消费（全仓只写不读）。
    builder.add_conditional_edges(
        "input_guardrail",
        R.after_input_guardrail,
        {
            "emergency_response": "emergency_response",
            "multimodal_analysis": "multimodal_analysis",
            "input_analysis": "input_analysis",
        },
    )
    # `input_analysis` 保留为可选节点：一旦被进入，仍然接回主链
    builder.add_edge("input_analysis", "multimodal_analysis")
    builder.add_edge("multimodal_analysis", "symptom_extraction")
    builder.add_edge("symptom_extraction", "risk_screening")

    # ---- 分叉点：急症短路 / 追问 / 分派（第 12、15 节）----
    builder.add_conditional_edges(
        "risk_screening",
        R.after_risk_screening,
        {
            "emergency_response": "emergency_response",
            "followup_ask": "followup_ask",
            "dispatch": "dispatch",
        },
    )

    # 高风险的终点：给完紧急提示就结束，不进入专科分析（第 15 节）
    builder.add_edge("emergency_response", END)

    # 追问的两个出口：要问就本轮到此为止，不用问就直接去专科分析
    builder.add_conditional_edges(
        "followup_ask",
        R.after_followup,
        {"followup_ask": END, "dispatch": "dispatch"},
    )

    # ---- 专科并行（第 16、62 节）----
    #
    # `route_specialties` 返回的是 `Send` 对象，每个 `Send` 派发一次
    # `specialty_analysis`；这个节点在同一个超步里被并行执行 N 次
    # （N = 本轮选中的专科数，0~4），随后 fusion 恰好运行一次。
    #
    # ⚠ 不要改成「每个专科一个节点 + add_edge([…], 'result_fusion')」。
    # `add_edge` 的多起点语义是等**全部**起点完成，选中的专科不足四个时
    # 汇聚永远等不到，图会静默终止。详见 `routing.route_specialties()`。
    builder.add_conditional_edges(
        "dispatch",
        R.route_specialties,
        [R.SPECIALTY_NODE, R.NO_SPECIALTY_NODE],
    )
    # 等待全部专科返回再融合，而不是谁先回来谁先进融合（第 37 节：
    # 融合要看到全部专科意见才能做冲突检测）。一个都不选时走 no_specialty，
    # 也只是为了让图有个地方可去——它什么都不做。
    builder.add_edge(R.SPECIALTY_NODE, "result_fusion")
    builder.add_edge(R.NO_SPECIALTY_NODE, "result_fusion")

    # ---- 后段：融合 → 复核 → 成文 → 输出安检 ----
    builder.add_edge("result_fusion", "risk_review")
    builder.add_edge("risk_review", "finalize")
    builder.add_edge("finalize", "output_guardrail")
    builder.add_edge("output_guardrail", END)


@lru_cache(maxsize=1)
def get_graph():
    """编译并缓存主图。

    进程内单例。编译本身很快，但每次都编译会让 LangGraph 的节点缓存失效，
    从而丢掉「同一个节点函数被调用时复用」的优化。

    不挂 checkpointer，理由见模块文档第 3 点。
    """
    return build_graph().compile(name=GRAPH_NAME)


def reset_graph() -> None:
    """清空编译缓存，供测试与配置热更新使用。"""
    get_graph.cache_clear()
    N.reset_nodes()


def describe_graph() -> dict[str, Any]:
    """图的结构自描述，供 `/api/health` 与排查使用（第 50 节）。"""
    graph = get_graph()
    return {
        "name": GRAPH_NAME,
        "nodes": sorted(graph.nodes),
        "specialties": [spec.key for spec in SPECIALTIES],
        "max_followup_round": R.MAX_FOLLOWUP_ROUND,
        "max_specialists_per_round": R.MAX_SPECIALISTS_PER_ROUND,
        "checkpointer": False,
    }


# `langgraph.json` 里 `graphs` 段引用的对象。必须是模块级已编译的图。
graph = get_graph()


__all__ = [
    "GRAPH_NAME",
    "build_graph",
    "describe_graph",
    "get_graph",
    "graph",
    "reset_graph",
]
