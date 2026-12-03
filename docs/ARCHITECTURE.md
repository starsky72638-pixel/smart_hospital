# 架构设计

> 智慧医院 · 多模态多 Agent 智能分诊系统 · 对应 `完善程序文档.md` 第 2、3、11–13 节。
>
> 相关文档：[AGENT_DESIGN.md](AGENT_DESIGN.md)（编排）、[MCP.md](MCP.md)（能力层）、
> [PROMPT_DESIGN.md](PROMPT_DESIGN.md)、[SAFETY.md](SAFETY.md)、[API.md](API.md)。

---

## 1. 总体分层

```
┌───────────────────────────────────────────────────────────────┐
│  前端 (frontend/)                                              │
│  原生 HTML / CSS / JS · 首页 / 问诊页 / 结果页 / 历史页          │
│  职责：输入采集、上传、SSE 阶段状态展示、九段式结果渲染           │
└──────────────────────────┬────────────────────────────────────┘
                           │ HTTP + JSON / multipart / SSE
                           ▼
┌───────────────────────────────────────────────────────────────┐
│  API 层 (app/api/ + app/main.py)                               │
│  职责：参数校验、响应组装、领域异常 → HTTP 状态码               │
│  规则：不碰数据库、不碰模型                                     │
└──────────────────────────┬────────────────────────────────────┘
                           ▼
┌───────────────────────────────────────────────────────────────┐
│  Service 层 (app/services/)                                    │
│  职责：组合「记忆层 / 图 / 仓储」，**持有事务边界**              │
│  ConversationService · SessionService · FileService            │
│  · AgentService                                                │
└──────────────────────────┬────────────────────────────────────┘
                           ▼
┌───────────────────────────────────────────────────────────────┐
│  Graph 层 (app/graph/)                                         │
│  职责：纯计算——给定状态，产出状态，不碰数据库、不调模型 SDK      │
│  state.py · nodes.py · routing.py · workflow.py · answer.py    │
└───────┬───────────────────────────┬───────────────────────────┘
        │                           │
        ▼                           ▼
┌──────────────────┐   ┌───────────────────────────────────────┐
│ Agent 层          │   │ 能力层 (app/mcp/)                      │
│ (app/agents/)     │◀──│ 真实 MCP 协议（JSON-RPC / 内存流）      │
│ MainAgent         │   │ server · client · adapter · schemas   │
│ SpecialistAgent   │   └───────────────────────────────────────┘
│ Registry          │
└───────┬───────────┘
        ▼
┌───────────────────────────────────────────────────────────────┐
│  模型层 (app/models/)                                          │
│  ModelGateway · OpenAICompatModel · MockModel                  │
│  职责：按角色（main / specialist）取模型、重试、结构化输出解析   │
└──────────────────────────┬────────────────────────────────────┘
                           │ HTTPS（OpenAI 兼容协议）
                           ▼
              阿里云百炼 qwen3.5-omni-flash / qwen-plus
```

横切关注点：

| 模块 | 职责 |
|---|---|
| `app/config/` | **全项目唯一**读取环境变量的地方（`os.getenv` 不得散落到其他模块） |
| `app/prompts/` | Prompt 模板加载 / 四层组装 / 版本追踪 |
| `app/safety/` | 独立安全层：输入安检、输出安检、免责声明（[SAFETY.md](SAFETY.md)） |
| `app/memory/` | Conversation Memory + Medical Context Memory |
| `app/multimodal/` | 图片校验/缩放/编码、PDF 抽文本、上下文组装 |
| `app/db/` | SQLAlchemy 异步引擎、8 张表、Repository |
| `app/observability/` | TraceCollector（ContextVar 绑定 + 落库） |
| `app/logging_config.py` | request_id / trace_id / session_id 注入日志行 |

---

## 2. 依赖方向

依赖**单向向下**，每一层都不知道上层的存在：

| 层 | 可以导入 | 禁止导入 |
|---|---|---|
| `api/` | `services/`, `schemas/` | `db/`, `models/`, `graph/` |
| `services/` | `graph/`, `memory/`, `db/`, `models/`, `prompts/` | `fastapi` |
| `graph/` | `agents/`, `mcp/`, `safety/`, `schemas/` | `db/`, `services/` |
| `agents/` | `models/`, `prompts/`, `schemas/` | `graph/`, `api/` |
| `models/` | `config/`, `logging_config` | 以上任何一层 |

三条最关键的边界：

1. **`graph/` 不碰数据库。** 图是纯函数，所以可以脱离 MySQL 单测、
   可以在 `langgraph dev` 里单独跑、可以在 Mock 模式下完整走通。
   落库全部由 `services/` 在一个事务里完成。

2. **`services/` 不导入 `fastapi`。** 换 Web 框架（或加一个 CLI / 定时任务入口）
   时 Service 层零改动。

3. **`graph/` 内部的方向是 `workflow → nodes → routing → state`。**
   `routing.py` 定义了节点名常量（`SPECIALTY_NODE` / `NO_SPECIALTY_NODE`）、
   追问轮数上限、核心字段清单——它们既是节点要知道的事实，也是分支要用的判据，
   放在分叉发生的地方。`routing.py` **不依赖** `nodes.py`。

整个后端的 Python 代码约 **13.4k 行**（含测试 1.9k 行）。

---

## 3. 一次问诊的完整生命周期

```
1.  前端 POST /api/users 拿 token（首次）
2.  POST /api/sessions 建会话 → session_id
3.  POST /api/files 上传患处照片 / 检查报告 → file_id[]
4.  POST /api/chat/stream {session_id, content, attachment_ids}
        │
        ├─ api/chat.py：SSE 响应头先发出去（此后状态码恒为 200）
        ▼
5.  ConversationService.stream()
        ├─ session_service.require_owned()      越权 → 404
        ├─ conversation_memory.history()        读历史
        ├─ medical_context_memory.load()        读医疗上下文
        └─ 写用户消息落库  ← ⚠ 在调模型**之前**
        ▼
6.  AgentService.stream() → graph.astream(state, stream_mode=["custom","values"])
        │
        │   custom ← 每个节点 _emit(NodeStage) 推阶段状态
        │   values ← 只保留最后一个状态
        ▼
    ┌── 图内部（见 AGENT_DESIGN.md 的拓扑图）─────────────────┐
    │  input_guardrail      规则层安检，4 级 → 直接 emergency  │
    │  input_analysis       意图识别                          │
    │  multimodal_analysis  图片 → 视觉模型观察                │
    │  symptom_extraction   症状结构化                        │
    │  risk_screening       模型风险 ∪ 规则风险，取 max        │
    │  dispatch             路由 → Send × N                   │
    │  specialty_analysis   并行 N 个专科（经 MCP）            │
    │  result_fusion        融合（**绝不编造**）               │
    │  risk_review          风险复核（只升不降）               │
    │  finalize             九段式正文                        │
    │  output_guardrail     输出安检 + 补免责声明              │
    └────────────────────────────────────────────────────────┘
        ▼
7.  ConversationService._persist(outcome)   ← **一个事务**
        symptom_records · analyses（含失败项）· analysis_results
        · traces · sessions.medical_context · messages(assistant)
        ▼
8.  事务外：session_service.rename_if_default()
        ▼
9.  前端收到 event: result → 跳结果页 → GET /api/results/{sid}
```

### ⚠ 用户消息为什么在调模型之前落库

> 模型调用要十几秒，中间还可能失败。用户的原话先落库，失败重试或翻历史时
> 才不会看到一段空白对话。

这也是为什么 `POST /api/chat` 返回 503 时，用户的消息其实已经存下来了。

### ⚠ 为什么用同一个 `astream` 同时取 custom + values

> 而不是「先流式拿事件、再 `ainvoke` 拿结果」——后者会把整张图**跑两遍**：
> 两次真实模型调用、两份 Token 账单，而且两次的结论可能不同。

---

## 4. LangGraph 拓扑

完整拓扑图、四条编排约束（高风险短路落点、`Send` 的唯一正确性、
空列表陷阱、reducer）见 **[AGENT_DESIGN.md](AGENT_DESIGN.md)**。

一句话版本：

```
START → input_guardrail → input_analysis → multimodal_analysis → symptom_extraction
      → risk_screening ─┬─ 4 级 → emergency_response ────────────────────────→ END
                        │
                        └─ 普通 → should_ask_followup? ─┬ 是 → followup_ask ─┬→ END
                                                        │                    │
                                                        └ 否 → dispatch ─────┘
                                                                  │
                                          Send × N（0~4 个专科）/  no_specialty 兜底
                                                                  ↓
                              result_fusion → risk_review → finalize → output_guardrail → END
```

---

## 5. State 设计（第 13 节）

`graph/state.py` 的 `MedicalState` 覆盖六类状态：

| 类别 | 关键 key |
|---|---|
| 会话标识 | `session_id` `user_id` `user_nickname` `trace_id` `round_index` |
| 输入 | `user_text` `attachment_ids` `media_files` |
| 记忆 | `medical_context` `prior_summary` |
| 模型产出 | `input_analysis` `multimodal` `symptom` `risk` `routing` |
| 专科结果 | `specialist_requests` `specialist_results` `completed_specialties` |
| 输出 | `fused` `result_sections` `final_answer` `safety_flags` `finished` |

三条规则：

1. **reducer 是必须的，不是优化。** 一个超步里有 4 个并行的
   `specialty_analysis` 同时写 `specialist_results`，没有 reducer 会抛
   `InvalidUpdateError: At key 'specialist_results': Can receive only one value per step`。
2. **`initial_state()` 是唯一的构造入口。** 所有默认值、`age_group` 的搬运、
   `medical_context` 的展开都在一个地方。
3. **读取一律走 `as_symptom()` / `as_risk()` / `as_routing()`。**
   状态里的值可能来自模型输出、可能来自上一轮的 JSON 列，类型不保证。

---

## 6. 记忆层（第 42、43 节）

`app/memory/` 两个类，都是**无状态**的（事务由调用方持有）：

| 类 | 存什么 | 给谁看 |
|---|---|---|
| `ConversationMemory` | `messages` 表：原始对话 | **人**（历史页） |
| `MedicalContextMemory` | `sessions.medical_context` JSON 列：结构化症状、媒体、已完成专科、追问历史、累计风险 | **模型** |

> ⚠ `history()` 给**人**看的，`summary()` 给**模型**看的。
> 把 `history()` 的结果拼进 Prompt 是本项目里最容易犯又最难发现的一类错误：
> Token 线性增长、旧症状污染当前判断、多轮对话里的信息混乱。

`MedicalContext.to_prompt_block()` 刻意**不包含原始聊天记录**（第 43 节）。

### 为什么 `medical_context` 是 JSON 列而不是拆成表

> `create_all` **只建不存在的表，不会改已存在的表**，也就是说加了列在老库上
> 根本不生效，只会得到一堆 `Unknown column` 报错。JSON 列让上下文的形状
> 跟着 Pydantic 模型走——加一个字段不需要 migration，读的时候缺字段就是默认值。

### 合并规则（`MedicalContextMemory.absorb`）

| 字段 | 规则 |
|---|---|
| `current_symptom` | 增量合并（`SymptomProfile.merge`，标量非空覆盖、列表并集去重） |
| `media` | 按 `file_id` 覆盖；incoming 的 `observation` 为空时保留旧的 |
| `completed_specialties` / `asked_questions` / `asked_fields` / `emergency_signals` | 并集去重 |
| `risk_level` | `max(旧, 新)` —— **只升不降**，故意的保守 |
| `user_nickname` / `age_group` | 非空时覆盖 |

> ⚠ media **不按顺序合并**：同一个文件被再次上传时按 `file_id` 覆盖，
> 而不是追加。追加的话专科 Agent 看到「两张报告」会当成「做了两次检查」——
> 这是会直接改变医疗判断的错误。

---

## 7. 多模态输入（第 22、44 节）

`app/multimodal/` 三个模块：

| 模块 | 职责 |
|---|---|
| `image.py` | 校验格式、EXIF 摆正、缩放（最长边 ≤1344）、JPEG q85、base64 data URL |
| `document.py` | PDF 抽文本（`pypdf`，≤20 页 / ≤8000 字），**永不抛错** |
| `context.py` | 把上传记录组装成 `MediaAsset` + 待观察清单 |

### ⚠ 「照片当图片读」与「PDF 抽文本」的分工

用户确认的原则是「报告当图片读」——但那条原则针对的是**照片形式的报告**
（手机拍化验单）。PDF 里的文字用视觉模型去认，是拿一个不精确的工具
做一件精确的事。

所以分工是：**照片 → 视觉模型；PDF → 文本抽取**。

判断依据是**文件内容**（`looks_like_pdf` 查 `b"%PDF-"`），不是扩展名——
用户把 PDF 改名成 `.jpg` 上传是常见操作。

### `apply_observations(assets, observations, *, vision_ids)`

> ⚠ `vision_ids` 是必须的，不是保守起见：PDF 报告的 `observation` 里是
> pypdf 抽出来的**原文**，而 PDF 从来没有发给视觉模型。
> 不带这个参数的话，模型对图片的描述会**覆盖掉** PDF 的原文。
> 宁可多传一个参数，也不要让这种覆盖有机会发生。

图片最多 6 张进入视觉模型（`MAX_VISION_IMAGES`），超出部分降级为提示。

---

## 8. 数据层（第 45、55、56 节）

8 张表，全部带 `session_id` / `trace_id` 便于串联：

```
users ──┬─ sessions ──┬─ messages
        │             ├─ symptom_records
        │             ├─ analyses             （一个专科一行，含失败项）
        │             ├─ analysis_results     （一轮的最终结果）
        │             └─ traces               （每个节点一行）
        └─ files
```

| 表 | 一行是什么 |
|---|---|
| `users` | 一个昵称一个用户（token 是凭证） |
| `sessions` | 一次问诊会话，含 `medical_context` JSON |
| `messages` | 一条对话消息（append-only） |
| `files` | 一个上传文件（落盘路径 + 解析文本） |
| `symptom_records` | 一轮结构化症状（**只在有内容时写**） |
| `analyses` | 一个专科一次调用（成功与失败都写） |
| `analysis_results` | 一轮的九段式结果与融合结果 |
| `traces` | 一个节点的 Trace span |

### 约定

- 主键统一 32 位 uuid hex（`repository.new_id()`）；
- 时间统一**朴素 UTC** `DATETIME`；
- 结构化数据用原生 MySQL `JSON` 列；
- **不使用 `relationship()`** —— async 下的懒加载会抛 `MissingGreenlet`，
  需要关联数据时显式查询。

### ⚠ 事务边界只在 Service 层

`repository.py` 里的函数**不开事务**，调用方持有 `session_scope()`。
`ConversationService._persist()` 把一轮的所有写入放在**一个**事务里：
要么这一轮完整落库，要么什么都不留。

### ⚠ `create_all` 只建不改

> 生产环境的结构变更应走迁移工具（Alembic）。

`docs/schema.sql` 是 `render_schema_sql()` 导出的快照，供 DBA 审阅 /
生产环境手工初始化 / 排查「这一版到底有哪些列」。

---

## 9. Trace 与可观测性（第 55 节）

`TraceCollector` 通过 `ContextVar` 绑定到当前任务：

```python
with trace_context(trace_id, session_id):
    final_state = await graph.ainvoke(state)
```

节点里用上下文管理器记录：

```python
with collector.stage("analyze", "risk_screening", payload_in={...}) as span:
    span.set_output({...})
    span.set_prompt(prompt_id, version)
```

三条设计约束：

1. **`stage()` 不吞异常**——记录 `status="error"` 与 `type: message` 之后**重新抛出**。
2. **`ContextVar` 不能用 `set()` 换一个 collector。** `asyncio.gather` 会复制上下文，
   子任务里的 `set()` 不会传播回父任务——并行的 4 个专科会各写各的、
   最后一个覆盖全部。所以节点只往里**加事件**，不换收集器。
3. **落库由 Service 层在一个事务里统一完成**（`repository.add_traces`），
   图自己不碰数据库。

`max_events=200`，超出的只累加 `_dropped` 计数，不无限增长。

payload 会被 `_shrink` 截断：单字段 1200 字符、列表 40 项、嵌套深度 4 层。
截断位置带 `…（已截断，原长 N）`，**能看出被截了**。

---

## 10. 日志

```
2026-09-11 10:23:41 | INFO     | e49d7800af69 | 7e8f3c... | a1b2d4... | app.graph.nodes | 风险初筛完成 | 等级=2 | 来源=merged
                          ↑ request_id      ↑ trace_id    ↑ session_id
```

三个 `ContextVar` 由 `ContextFilter` 注入**每一条**日志（控制台与文件都挂），
所以一条日志行就能定位到「哪个请求 / 哪一轮问诊 / 哪个会话」。

| 变量 | 谁设置 |
|---|---|
| `request_id` | `main.py` 的 HTTP 中间件（`uuid4().hex[:12]`） |
| `trace_id` | Service 层开始一轮问诊时 |
| `session_id` | Service 层 |

- 滚动：`logs/app.log`，单文件 10 MB × 5 份；
- `_force_utf8_std_streams()` 把 stdout/stderr 重配成 UTF-8：

  > Windows 中文环境控制台默认编码是 GBK，若直接写入会抛 `UnicodeEncodeError`，
  > 让日志本身变成故障源。

- 第三方库（`httpx` / `openai` / `sqlalchemy.engine` / `aiomysql` / `mcp` …）
  统一压到 `WARNING`，否则 DEBUG 级别的 SQL 日志会淹掉业务日志。

---

## 11. 启动与关闭（`main.py` lifespan）

**启动**（顺序是刻意的）：

1. `init_database()` —— 建库 + 建表（`MYSQL_AUTO_CREATE=true` 时）
2. `start_mcp_client()` —— 起 MCP 会话
3. 打一条 `启动完成 | 版本= | 模型= | 数据库=`

> **数据库建好之后再起 MCP**：专科工具会读 Prompt 与模型配置，
> 顺序反过来的话，MCP 起飞的日志会夹在建表日志中间，排查时很难读。

> ⚠ **MCP 起不来不阻止服务启动**，只记一条 `error`。
> MCP 挂了只影响专科分析能力，而输入安检、急症短路、追问这些
> **不依赖 MCP** 的路径仍然可用——恰恰是风险最高的用户最需要那几条路径能用。

**关闭**（逆序，在 `finally` 里）：`_stop_mcp()` → `close_gateway()` → `dispose_engine()`。

---

## 12. 文件职责速查

| 目录 | 行数 | 职责 |
|---|---:|---|
| `app/graph/` | 2397 | 状态、节点、条件边、图组装、九段式渲染 |
| `app/services/` | 1299 | 事务边界、记忆/图/仓储的组合 |
| `app/agents/` | 1308 | BaseAgent、MainAgent 的 9 个任务、SpecialistAgent、Registry |
| `app/schemas/` | 1133 | 全部 Pydantic 契约 + 枚举 |
| `app/models/` | 1090 | ModelGateway、OpenAI 兼容实现、Mock 实现 |
| `app/db/` | 961 | 引擎、8 张表、Repository |
| `app/api/` | 769 | 6 组路由 + 依赖注入 |
| `app/mcp/` | 720 | MCP 服务端、客户端、适配器、信封 |
| `app/prompts/` | 681 | 模板管理 + 文本块渲染（+ 18 个 `.md`） |
| `app/config/` | 660 | Settings、专科注册表、风险规则 JSON |
| `app/multimodal/` | 623 | 图片、PDF、上下文组装 |
| `app/safety/` | 552 | 输入安检、输出安检、免责声明 |
| `app/observability/` | 417 | TraceCollector |
| `app/memory/` | 391 | 会话记忆、医疗上下文记忆 |
| `app/main.py` + `logging_config.py` | 384 | 应用装配、日志、静态托管 |
| `app/tests/` | 1896 | 199 项单元测试 |

---

## 13. 与阶段 1 的关系

本版本是**重写**，不是扩展。阶段 1 的内容（单节点图、`POST /api/analysis`、
`app/agent/`、`app/model/`）已全部移除或改名：

| 阶段 1 | 现在 |
|---|---|
| `app/agent/graph.py` 单节点 | `app/graph/` 14 节点编排 |
| `app/model/` | `app/models/`（`ModelGateway` 按角色取模型） |
| `app/config.py` | `app/config/` 包 |
| `app/image_utils.py` | `app/multimodal/` |
| `POST /api/analysis` | **已移除**，改走会话式接口（[API.md](API.md)） |
| 单页表单前端 | 四个页面 + SSE 阶段状态 |

阶段 1 的规范 `程序生成文档.md`（20 节）在第 5 节明令禁止 MCP、多 Agent、
数据库、登录——本版本依据的是 `完善程序文档.md`（74 节），
两者约束相反，**代码注释里的「第 N 节」一律指 `完善程序文档.md`**。
