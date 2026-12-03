# Agent 编排设计（第 12、14–20、50、60–64 节）

> 代码入口：`backend/app/graph/`（编排）、`backend/app/agents/`（智能体）、
> `backend/app/mcp/`（能力层，见 [MCP.md](MCP.md)）。
> 测试：`backend/app/tests/test_graph.py`、`test_routing.py`。

---

## 1. 一张图，不是四个 Agent 各跑各的

系统里只有**一张** LangGraph 状态图。四个专科不是四个独立的 Agent 进程，
而是**同一个节点**被派发多次（第 62 节并行执行）。

```
                        ┌──────────────────────────────────────────┐
START ─→ input_guardrail │ 第 15 节：Safety First，模型之前先过一遍规则 │
          │              └──────────────────────────────────────────┘
          ├─ 4 级 ─→ emergency_response ──────────────────────────────→ END
          ↓
      input_analysis → multimodal_analysis → symptom_extraction → risk_screening
                                                                      │
                                          ┌───────────────────────────┤
                                          │ 高风险                    │ 普通
                                          ↓                           ↓
                                  emergency_response          should_ask_followup?
                                          │                     ├─ 是 → followup_ask ─┐
                                          │                     │                     │
                                          │                     │  ├─ 模型说够了 ─────┤
                                          │                     │  ↓                  │
                                          │                     └─ 否 → dispatch      │
                                          │                              │            │
                                          │            ┌─────────────────┴────────┐   │
                                          │            │  Send × N（0~4 个专科）   │   │
                                          │            ↓                          ↓   │
                                          │      specialty_analysis           no_specialty
                                          │            │                          │   │
                                          │            └────────┬─────────────────┘   │
                                          │                     ↓                     │
                                          │              result_fusion                │
                                          │                     ↓                     │
                                          │              risk_review                  │
                                          │                     ↓                     │
                                          │               finalize                    │
                                          │                     ↓                     │
                                          │            output_guardrail ──────────────┘
                                          │                     ↓
                                          └───────────────────→ END
```

### 已实现的 14 个节点

`input_guardrail`、`input_analysis`、`multimodal_analysis`、`symptom_extraction`、
`risk_screening`、`emergency_response`、`followup_ask`、`dispatch`、
`specialty_analysis`、`no_specialty`、`result_fusion`、`risk_review`、
`finalize`、`output_guardrail`。

---

## 2. 四条不能违反的编排约束

### 2.1 高风险短路发生在专科分析**之前**，落点是 `END`

`risk_screening` 判定 4 级后立刻走 `emergency_response`，接着直接 `END`，
**不进入 `dispatch`，模型一次都不调**（第 15 节硬要求）。

> ❌ 「让图跑完，再在前端把结果藏起来」不是同一个东西。
> 那样做的话，胸痛的用户会先看到四个专科各自写的分析，再看到一句急诊建议——
> 而人类读到的第一屏内容就已经形成了判断。

`emergency_response` 的文案在 `safety/guardrail.py::emergency_response_text()`
里写死，并**自己补上免责声明**，因为这条边绕过了 `output_guardrail`
（详见 [SAFETY.md](SAFETY.md) 第 3 节）。

### 2.2 专科并行只能用 `Send`

```python
def route_specialties(state: MedicalState) -> list[Send]
```

**为什么不是「每个专科一个节点 + `add_edge([四个], 'result_fusion')`」**：
`add_edge` 的多起点语义是等待**全部**起点完成。路由只选中两个专科时，
另外两个永远不运行，汇聚节点永远等不到 → 图静默终止：没有 `fused`、
没有 `final_answer`，用户界面一片空白。

⚠ 这个 bug 在 mock 模式下**看不见**，因为 mock 路由默认返回全部四个专科，
正好凑齐等待条件。真实模型路由到一两个专科时才会暴露。

**推理内容**：`Send` 让同一个 `specialty_analysis` 节点在同一个超步里并行执行
N 次，下游 `result_fusion` **恰好运行一次**，各次返回值按 reducer 合并回父状态。
N = 1 与 N = 4 都成立。

并行的调度因此仍由图的超步机制负责，而不是在 `dispatch` 节点里自己
`asyncio.gather`——后者会绕开超步，每个专科的 Trace span 与前端的阶段推送都会丢掉。

### 2.3 绝不能返回空列表

`Send` 列表为空 = 一个分支都不激活 = **图提前结束**。
没有匹配到任何专科时派发 `no_specialty` 兜底节点。

### 2.4 跨专科共享的 state key 必须带 reducer

一个超步里有 4 个并行的 `specialty_analysis` 同时写 `specialist_results`。
没有 reducer 的话，LangGraph 抛
`InvalidUpdateError: At key 'specialist_results': Can receive only one value per step`。

---

## 3. 追问分支：代码管门槛，模型管内容

`should_ask_followup()` 是一个**代码层的门槛**，不是最终判断。

代码只管三件模型判断不了的事：

| 判据 | 为什么代码管 |
|---|---|
| **轮数上限**（`MAX_FOLLOWUP_ROUND = 3`） | `round_index` 是图的事实，模型看不到。把用户困在追问循环里，比基于残缺信息给建议更糟 |
| **这个字段是不是已经要过了** | 看 `asked_fields` 而不是 `asked_questions`：后者只能字面比对，挡不住「持续多久了」被改写成「大概几天了」再问一遍 |
| **是不是已经出过结果了**（`finished`） | 已经给了完整回答的一轮，不该再回头追问 |

`CORE_FIELDS` 只收三个字段：

```python
CORE_FIELDS = ("body_part", "symptoms", "duration")
```

刻意不是越多越好——部位决定该找哪个专科，主要症状决定该找它看什么，
持续时间决定该多急。其余字段（诱因、缓解因素、时间特点）要么专科自己会在
`focus_questions` 里问，要么对分诊结论影响很小。

> 每多要一个字段，就多一轮追问，而用户在追问线上的流失是陡峭的——
> 问一个「不影响去哪看」的信息，代价是一次真实的风险。

`followup_ask` 节点之后走 `after_followup()`，而不是直接结束：
模型可能回答「不需要补充」，那就该照常往下走，别白等用户一轮。

---

## 4. 路由：三层兜底

```
① 模型路由（routing 任务，返回 RoutingDecision）
        ↓ 失败
② 关键词规则路由（_keyword_routing，用 SpecialtySpec.keywords）
        ↓ 仍然没有命中
③ no_specialty 兜底节点
```

第 ③ 层不是可选的：没有它，`Send` 会返回空列表，图提前结束。

**专科 key 会先与注册表求交集**：

```python
known = {spec.key for spec in SPECIALTIES}
selected = [key for key in decision.specialties if key in known]
```

模型偶尔会返回目录里没有的 key（幻觉，或旧版目录残留），直接 `Send` 过去会抛
`Unknown node`，把一次问诊变成 500。`unknown` 会被记一条 `logger.error`。

`MAX_SPECIALISTS_PER_ROUND = 4` 防止路由「为了全面」把所有专科都选上。

---

## 5. 智能体的分层

| 层 | 位置 | 职责 |
|---|---|---|
| `BaseAgent` | `agents/base_agent.py` | 统一抽象：`prompt_ids` / `model_role` / `describe` / 计时 / `AgentUsage` |
| `MainAgent` | `agents/main_agent/agent.py` | 9 个任务的模型调用封装，每个任务一个方法 |
| `SpecialistAgent` | `agents/specialist.py` | 单专科的 Prompt 组装与结果解析 |
| `SpecialistAgentAdapter` | `mcp/adapter.py` | MCP 协议 ↔ Agent 逻辑的隔离层 |
| Registry | `agents/registry.py` | 单例注册表，`get_agent(key)` / `list_agents()` / `capabilities()` |

`MainAgent` 的 9 个方法一一对应图里的模型调用点：

```
analyze_input      analyze_media     extract_symptom   analyze_risk
route              ask_followup      fuse              review_risk     finalize
```

`BaseAgent.prompt_versions` 把这一轮**实际用到的** Prompt 版本收集进
`AgentUsage.prompt_versions`，写进 Trace（第 55 节），支撑第 33 节的
「Prompt Engineering → 测试 → 发布 → 回滚」可追踪性。

### 为什么不把模型调用写进图节点

节点文件负责的是**状态搬运与降级**（`nodes.py` 1300 行里大部分是这类代码），
模型调用一律走 `MainAgent`。这样：

- 换模型 / 换 Prompt 组装方式，改的是 `agents/`，图不动；
- 节点可以脱离真实模型测试（`MODEL_PROVIDER=mock`）；
- 每个任务的 Prompt 来源、版本、耗时记录在**一个**地方。

---

## 6. 失败降级：三条铁律

### 6.1 专科调用失败**不抛异常**

`SpecialistAgentAdapter.call()` 永不抛错，返回
`SpecialistResult.unavailable(spec.key, spec.name, error)`。

> 调用方是并行的图节点，抛异常会把其他专科已经拿到的结果一起丢掉。
> 一次专科失败不该升级成整轮问诊失败。

`call_many()` 因此保证部分失败不影响其余。

### 6.2 融合节点**绝不编造**（第 64 节）

`unavailable` 的结果必须同时满足三件事，少任何一条，融合节点就分不清
「这个专科看过了没问题」和「这个专科没看成」：

1. 结论类字段全空（`possible_directions`、`suggested_exams`、`supporting_symptoms`）；
2. `uncertainties` 里有说明缺口的话（**面向用户**的措辞，不能出现内部错误细节）；
3. `error` 里保留技术细节（**给人排查**用）。

`finalize` 节点里：

```python
unavailable = list(fused.unavailable_specialties)
```

> 不可用专科以**代码层的事实**为准，不看模型说了什么。

并在正文之外单独列出「本次未能提供的专科意见」，附一句
「**系统没有为它们编造结论**」。

### 6.3 模型失败**不能降低风险等级**

`risk_screening` / `risk_review` 的模型调用失败时，降级路径是**退回规则层结论**，
而不是写回一个默认的 `RiskAssessment()`。

> ⚠ 曾经的降级路径会写回默认值，于是规则层判为「需要尽快就医」的用户，
> 在模型服务故障时被降级成「一般咨询」。

详见 [SAFETY.md](SAFETY.md) 第 7 节。

---

## 7. 状态：`MedicalState`

`graph/state.py` 定义六类状态（第 13 节），全部用 `TypedDict` + reducer。
`initial_state()` 是唯一的构造入口：

```python
initial_state(
    *, session_id, user_id, user_nickname, trace_id, user_text,
    attachment_ids=None, media_files=None, medical_context=None,
    round_index=1, prior_summary="",
) -> MedicalState
```

⚠ `age_group` 是从 `medical_context` 搬进状态的。漏掉那一行**不会报错**——
只是所有易感人群（老人 / 儿童 / 孕妇）都被按普通成人处理，
规则层该加的那一级永远不会加上。

`as_symptom()` / `as_risk()` / `as_routing()` 是状态读取的**唯一**入口：
状态里的值可能来自模型输出、可能来自上一轮的 JSON 列，类型不保证。

---

## 8. Agent Registry（第 50 节）

`agents/registry.py` 全是模块级函数，无类：

| 函数 | 用途 |
|---|---|
| `get_agents()` | `@lru_cache(maxsize=1)` 单例字典 |
| `get_agent(key)` | 未注册时抛 `KeyError`，消息里带已注册列表 |
| `list_agents()` | 按 `SPECIALTIES` 声明顺序 |
| `capabilities()` | `[agent.describe() ...]`，供 MCP 能力发现与 `/api/health` |
| `reset_registry()` | 测试用（`cache_clear`） |

> Agent 是无状态的，`ModelGateway` 与 `PromptManager` 本身也是单例；
> 每次调用重建一遍只会重复打日志、重复建连接。

**新增科室要改三处**：`config/agent_config.py` 的 `SPECIALTIES` 追加一项、
`prompts/specialist/` 加一个模板、`mcp/server.py` 注册一个工具。
改注册表，不改编排代码——这正是第 25–29 节要 MCP 的理由。

---

## 9. 阶段二预留（第 71、72 节）

`config/agent_config.py` 里的 `UNSUPPORTED_SPECIALTY_HINTS`：

```python
{"心内科": "心悸、胸闷、血压异常", "神经内科": "头痛、眩晕、肢体麻木",
 "消化内科": "腹痛、腹泻、反酸", "呼吸科": "咳嗽、咳痰、气促"}
```

出现这些症状但没有任何专科命中时，`no_specialty` 节点用它给出兜底提示，
而不是简单说一句「没有匹配到」。

---

## 10. 怎么测

```bash
cd backend && ../.venv/Scripts/python.exe -m pytest app/tests/test_graph.py app/tests/test_routing.py -q
```

`test_routing.py`（42 项）测的是**纯函数**：条件边状态进、字符串出，
可以脱离图直接单测——这是把分支策略单独成模块的主要收益。

`test_graph.py`（28 项）测的是**图的结构与端到端可达性**，断言契约而不是措辞。
两个 fixture 是关键：

- `graph` fixture 显式依赖 `mcp_client`，所以拿到的是**活的 MCP 会话**，
  而不是一个「对象存在但调用必炸」的桩（见 `conftest.py`）；
- `fake_routing` 让路由返回任意子集，这样才能测出 2.2 节那个
  「mock 默认行为下看不见」的 bug。

关键用例：

| 用例 | 防的是什么 |
|---|---|
| `test_specialties_share_one_node` | 有人「顺手」又把专科拆成四个节点 |
| `test_subset_routing_still_reaches_the_end` | 2.2 节的等待条件凑不齐（**本文件最重要的一条**） |
| `test_zero_specialties_does_not_fabricate` | 没匹配到专科时编造结论 |
| `test_risk_model_failure_does_not_lower_the_rule_level` | 6.3 节的降级路径把风险降下去 |
| `test_trace_records_failures_without_swallowing_them` | Trace 记了错误但把异常吞了 |

> ⚠ 写这一层测试最容易踩的坑是**用例本身是空的**：比如用 4 级急症输入去测
> 「模型失败时风险不降级」——4 级在 `input_guardrail` 就短路了，模型一次都不会
> 被叫到，测的其实是短路逻辑。所以那条用例里有一句
> `assert seen == ["risk_analysis", "risk_review"]`，用来证明它真的走到了那条路径。
