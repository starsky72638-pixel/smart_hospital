# Smart Hospital · 智慧医院多模态多 Agent 智能分诊系统

基于 LangGraph 的多 Agent 医疗分诊系统：主 Agent 编排状态图，经 MCP 能力层调用 3 个专科子 Agent，
结合医疗上下文记忆、独立规则安全层与全链路 Trace，产出九段式健康咨询结果。

> 说明：本文档依据仓库中实际代码、配置与依赖整理；代码中未体现的内容标注为「待补充」。

> ⚠️ **本服务仅供健康信息参考，不构成医疗诊断。** 如出现胸痛、呼吸困难、意识障碍、大出血等急症表现，请立即前往急诊或拨打 120。

---

## 项目简介

系统采用分层解耦设计，每层职责单一、依赖单向向下：

| 层级 | 载体 | 实现要点 |
| --- | --- | --- |
| 编排层 | LangGraph StateGraph | 14 个节点、5 处条件边，支持急诊短路、追问回环、专科并行 |
| 能力层 | MCP（进程内 JSON-RPC） | 3 个专科分析工具 + 1 个能力发现工具，工具名与描述由注册表生成 |
| 记忆层 | 会话记忆 + 医疗上下文记忆 | 消息历史与「已确认症状/已做分析」分离存储，恢复会话不丢上下文 |
| 检索层 | RAG（向量 + BM25 混合） | 三档检索模式可切换，对应「无 RAG / 一般 RAG / 混合检索」对比实验 |
| 数据层 | MySQL 8 + SQLAlchemy 2 异步 ORM | 8 张表，启动自动建库建表 |
| 安全层 | 纯规则引擎（不经过模型） | 输入/输出双向安检，四级风险只升不降，模型全挂仍能给出急诊提示 |

---

## 主要功能

### 问诊编排（LangGraph）

固定 14 节点拓扑，状态在节点间单向归约：

```
input_guardrail → input_analysis → multimodal_analysis → symptom_extraction
    → risk_screening → [emergency_response → END]
                    → [followup_ask → 回到用户]
                    → dispatch → [specialty_analysis ×N（并行）| no_specialty]
                    → result_fusion → risk_review → finalize → output_guardrail → END
```

- **急诊短路**：`input_guardrail` 命中 4 级急症直接走 `emergency_response`，模型一次都不调，即便模型服务全挂也能返回急诊指引。
- **追问限流**：信息不足时最多追问 3 轮，超出即降级继续，不无限拦截用户。
- **专科并行**：路由选中 0~3 个专科后并发执行；刻意不使用 `add_edge([四个节点], ...)`，因为其多起点语义会等待全部起点完成，选中不足四个时会永久挂起。
- **失败降级**：专科超时/异常按 `AGENT_SPECIALIST_RETRIES` 重试，仍失败则降级为「该专科意见缺失」，不阻塞整体结果，且降级状态在响应中可见。

### 安全层（独立于模型）

- 输入侧：症状关键词 + 否定范围识别（「我胸口不痛」不触发急诊），命中即定级。
- 输出侧：对最终回答二次检查，补充或提升风险提示，防止模型弱化严重程度。
- 风险等级 0~4，**只升不降**；规则宁可高估，不做乐观推断。
- 急诊文案为写死的静态文本，不经模型生成。

### 记忆

- 会话记忆：按用户与会话隔离的消息历史。
- 医疗上下文记忆：已确认症状、已执行的专科分析，随会话持久化；`GET /api/sessions/{id}` 恢复会话时一并返回。
- 会话删除为级联删除（消息、症状记录、结果、Trace）。

### RAG 检索

| 开关 | 取值 | 说明 |
| --- | --- | --- |
| `RAG_MODE` | `off` / `vector` / `hybrid` | 三档对照实验总开关 |
| `RAG_EMBEDDER` | `mock` / `bge-m3` | 默认 mock，无需 GPU 与外部服务即可跑通链路 |
| `RAG_STORE` | `memory` / `milvus` | 默认 memory；启用 Milvus 需自行安装 `pymilvus` |
| `RAG_FUSION` | `gated` 等 | 混合检索融合策略 |

RAG 模块与业务配置解耦（不 import `app.config`），可独立搬走；换后端只改环境变量，建库与检索代码不动。

### 模型接入

四种 provider，切换只改 `.env`：

| provider | 主模型（多模态） | 专科模型（纯文本） | 说明 |
| --- | --- | --- | --- |
| `qwen` | `qwen3.5-omni-flash` | `qwen-plus` | 默认，阿里云 DashScope OpenAI 兼容端点 |
| `ollama` | `qwen2.5vl:3b` | 同左 | 本地 11434，6GB 显存可全量进 GPU |
| `llamacpp` | 自定义 | 同左 | 本机 `llama-server` 进程，端口自动探测 |
| `mock` | — | — | 完全离线，用于链路测试与 CI |

配套能力：按角色独立超时/温度、`max_tokens` 重试阶梯（第 2 次起逐级放大）、超时熔断（连续 N 次失败后冷却）、每次调用的参数与指纹落 `logs/model_calls.jsonl`。

### 可观测

- 全链路 `trace_id` / `request_id` 注入日志与响应头。
- `TraceCollector` 记录每个节点的输入摘要、耗时、模型原始返回，落 `traces` 表。
- 阶段状态经 SSE 实时推送，前端可显示「正在识别图片 / 正在分析皮肤科」。

### 前端

原生 HTML/CSS/JS 四页面，由后端同源托管，无构建步骤、无跨域：

`index.html`（入口）→ `consult.html`（问诊）→ `result.html`（九段式结果）→ `history.html`（历史会话）

### 微调与能力评估（独立子模块）

- `backend/app/fine_tuning/`：SFT 数据构建、去污染、专科标签归一、LoRA 训练与 4bit 导出脚本（`train_lora_qwen25vl7b.sh`、`export_4bit_awq.sh`），含 3 个专项测试。
- `backend/app/modle_recognition/`：模型识别能力与 RAG 检索能力的三路对比评估，**独立进程**跑在 `8088` 端口展示量化指标（Precision / Recall / F1 / 混淆矩阵等）。

---

## 技术栈

**后端**

| 分类 | 技术 | 版本 |
| --- | --- | --- |
| 语言 | Python | 3.12.3 |
| Agent 框架 | LangGraph | 1.2.11（**1.x API，与 0.x 不兼容**） |
| 编排基础 | LangChain | 1.4.0 |
| 能力层 | MCP（`mcp.server.mcpserver`） | 2.2.0 |
| Web | FastAPI + Uvicorn | 0.141.1 / 0.52.4 |
| ORM | SQLAlchemy（异步）+ aiomysql | 2.0.52 / 0.3.2 |
| 数据库 | MySQL | 8.x |
| 模型 SDK | OpenAI Python SDK（兼容协议） | 3.11.0 |
| 图像 / PDF | Pillow / pypdf | 12.3.0 / 6.18.0 |
| 配置 | python-dotenv | 1.2.3 |
| 测试 | pytest + pytest-asyncio | 9.1.1 / 1.4.0 |
| 其他 | cryptography（MySQL 8 认证）、colorama（Windows 日志着色）、grandalf（图可视化） | — |

**前端**

- 原生 HTML5 / CSS3 / JavaScript（ES6+）
- 仅依赖浏览器内置的 `fetch` 与 `EventSource`，无框架、无构建

**工具链**

- Git Bash / cmd 双套启动脚本
- `.venv` 本地虚拟环境（依赖必须装在此环境内）
- LangGraph CLI（`langgraph dev`，可选，需要 Node.js 22）

---

## 系统架构

```mermaid
flowchart TB
    Browser["浏览器<br/>index / consult / result / history"]
    API["FastAPI :8000<br/>6 组路由 + 静态托管"]
    Graph["LangGraph 编排<br/>14 节点 / 5 条件边"]
    MCP["MCP 能力层<br/>JSON-RPC over memory"]
    Agents["3 个专科 Agent<br/>皮肤科 / 骨科 / 五官科"]
    Safety["安全层<br/>纯规则，不经模型"]
    Gateway["ModelGateway<br/>重试 / 熔断 / 指纹"]
    RAG["RAG<br/>vector + BM25"]
    MySQL[(MySQL 8<br/>8 张表)]
    Trace[(Trace<br/>节点级记录)]
    Cloud["DashScope / Ollama / llama-server / mock"]

    Browser --> API
    API --> Graph
    Graph <--> MCP
    MCP --> Agents
    Graph --> Safety
    Agents --> Gateway
    Graph --> RAG
    Gateway --> Cloud
    API --> MySQL
    Graph --> Trace
```

---

## 目录结构

```
smart_hospital/
├── .env.example                    环境变量模板（必须保持 ASCII）
├── requirements.txt                直接依赖（锁定版本）
├── requirements.lock.txt           完整传递依赖快照
├── backend/
│   ├── langgraph.json              LangGraph 配置（必须位于 backend/）
│   ├── pytest.ini                  测试配置
│   ├── app/
│   │   ├── main.py                 唯一正式入口：拉起依赖 → 建表 → 起 MCP → FastAPI
│   │   ├── service_manager.py      启动链编排：端口探测、llama-server 生命周期
│   │   ├── logging_config.py       日志 + trace_id / request_id 注入
│   │   ├── api/                    6 组路由：health / session / chat / files / results
│   │   ├── services/               事务边界，组合记忆、图、仓储
│   │   ├── graph/                  状态、14 节点、条件边、九段式渲染、图片幻觉守卫
│   │   ├── agents/                 BaseAgent / SpecialistAgent / Registry
│   │   ├── mcp/                    MCP 服务端、客户端、适配器、信封
│   │   ├── prompts/                Prompt 管理 + 17 个在用模板（另有 2 个已退役）
│   │   ├── multimodal/             图片预处理、PDF 抽取、上下文组装
│   │   ├── models/                 ModelGateway、供应商适配、熔断、JSON 修复
│   │   ├── schemas/                全部 Pydantic 契约
│   │   ├── memory/                 会话记忆 + 医疗上下文记忆
│   │   ├── safety/                 输入/输出安检规则
│   │   ├── db/                     引擎、8 张表、Repository
│   │   ├── observability/          TraceCollector
│   │   ├── config/                 Settings、专科注册表、风险规则
│   │   ├── rag/                    可独立搬走的 RAG 模板（embedder / store / 融合）
│   │   ├── fine_tuning/            SFT 数据构建与 LoRA 训练脚本
│   │   ├── modle_recognition/      能力评估与 8088 指标展示
│   │   └── tests/                  41 个测试文件
│   └── scripts/smoke_test.py       端到端冒烟
├── frontend/                       四页面（由后端同源托管）
├── scripts/                        启动、自检、评估、语料抓取脚本
├── docs/                           架构 / Agent / MCP / Prompt / 安全 / API / 运维 / 测试
├── data/uploads/                   上传文件（不入库）
└── logs/                           滚动日志（不入库）
```

---

## 环境依赖

**必需**

- Python 3.12（虚拟环境 `.venv/`，依赖必须装在此环境内）
- MySQL 8.x（`caching_sha2_password` 认证需 `cryptography`，已列入依赖）
- 模型服务其一：DashScope API Key / 本地 Ollama / 本地 `llama-server`；或 `MODEL_PROVIDER=mock` 完全离线

**可选**

- Milvus 2.x + `pip install pymilvus`（启用向量库；默认用内存实现）
- Ollama + `bge-m3`（启用真实 embedding；默认用 mock embedder）
- Node.js 22（仅 `langgraph dev` 的 Studio 前端需要）
- Git Bash（使用 `.sh` 脚本时；Windows 也可直接用 `.cmd`）

---

## 安装与运行

### 方式一：一键启动（推荐）

```bash
# 1. 装依赖
pip install -r requirements.txt

# 2. 配置
cp .env.example .env
#    至少填 MODEL_API_KEY 与 MYSQL_PASSWORD

# 3. 环境自检（依赖 / 文件清单 / MySQL 连通 / Prompt 层 / .env 是否纯 ASCII）
python scripts/check_env.py

# 4. 启动
```

在 PyCharm 中直接运行 `backend/app/main.py`（绿色三角），或命令行：

```bash
cd backend
python -m app.main
```

启动链自动完成：探测/启动 `llama-server` → 回写实际端口 → 建库建表 → 起 MCP → 预热 RAG → 启动 FastAPI → 打印 `System Ready`。

浏览器打开 `http://127.0.0.1:8000`。

> 退出时只清理本进程自己启动的 `llama-server`，不碰用户手工启动的进程与 Ollama 内部 runner。

### 方式二：开发脚本（带热重载）

```bash
./scripts/serve.sh          # Git Bash / WSL / macOS
scripts\serve.cmd           # cmd / PowerShell / PyCharm 终端
```

脚本走 `uvicorn app.main:app --reload`，此时一键启动链默认不生效；需要生效请加 `SMART_HOSPITAL_AUTOSTART=1`。

### 方式三：完全离线（无需 API Key）

```bash
MODEL_PROVIDER=mock ./scripts/serve.sh
```

### 方式四：能力评估面板（独立进程）

在 PyCharm 中运行 `backend/app/modle_recognition/ability_main.py`，访问 `http://127.0.0.1:8088` 查看模型能力与 RAG 检索对比指标。

> 必须与主服务分开启动：评估结果存在进程内变量，合并进主进程会导致页面永远显示「尚未评估」。

### 验证

```bash
# 单元测试（无需起服务、无需数据库）
cd backend && ../.venv/Scripts/python.exe -m pytest -q

# 端到端冒烟（需先起服务 + MySQL）
cd backend && ../.venv/Scripts/python.exe scripts/smoke_test.py

# 图结构可视化校验
python -c "from app.graph.workflow import build_graph; print(build_graph().get_graph().draw_ascii())"
```

---

## 配置说明

全部配置集中在 `.env`，均有默认值（`MODEL_API_KEY` 与 `MYSQL_PASSWORD` 除外）。

### 核心变量

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `MODEL_PROVIDER` | `qwen` / `ollama` / `llamacpp` / `mock` | `qwen` |
| `MODEL_BASE_URL` | OpenAI 兼容端点 | DashScope |
| `MODEL_API_KEY` | 模型 API Key | 无，必填（`mock` 除外） |
| `MODEL_NAME` | 全局模型覆盖（会同时作用于两个角色） | 空 |
| `MODEL_TEMPERATURE` | 全局温度 | `0` |
| `MODEL_MAX_TOKENS` | 单次输出上限 | `1024` |
| `MODEL_MAX_RETRIES` | 重试次数 | `2` |
| `MODEL_TIMEOUT` | 单次调用超时（秒） | `120` |
| `MAIN_MODEL_*` / `SPECIALIST_MODEL_*` | 分角色模型名、超时、温度 | 继承全局 |
| `HOST` / `PORT` | FastAPI 监听地址 | `127.0.0.1` / `8000` |
| `MYSQL_HOST` / `MYSQL_PORT` | 数据库地址 | `127.0.0.1` / `3306` |
| `MYSQL_USER` / `MYSQL_PASSWORD` | 数据库账号 | `root` / 需自行填写 |
| `MYSQL_DATABASE` | 库名 | `smart_hospital` |
| `MYSQL_AUTO_CREATE` | 启动时自动建库建表 | `true` |
| `MCP_TRANSPORT` | MCP 传输方式 | `inmemory` |
| `MCP_CALL_TIMEOUT` | MCP 工具调用超时 | `180` |
| `AGENT_SPECIALIST_RETRIES` | 专科重试次数 | `1` |
| `AGENT_NODE_TIMEOUT` | 节点超时 | `180` |
| `AGENT_PARALLEL_SPECIALISTS` | 专科并行开关 | `true` |
| `RAG_MODE` | `off` / `vector` / `hybrid` | `vector` |
| `RAG_EMBEDDER` | `mock` / `bge-m3` | `mock` |
| `RAG_STORE` | `memory` / `milvus` | `memory` |
| `RAG_TOP_K` | 检索返回条数 | `3` |
| `DATA_DIR` | 上传文件根目录 | `data` |
| `MAX_REPORT_BYTES` | 报告大小上限 | 20 MB |
| `ALLOWED_REPORT_SUFFIXES` | 允许的报告后缀 | `.pdf,.txt,.md,.csv,.json` |

### 两条硬性约定

**① `.env` / `.env.example` 必须保持纯 ASCII（英文注释）**

`python-dotenv` 以系统默认编码读取文件，中文注释在简体中文 Windows 上会直接抛 `UnicodeDecodeError`，且报错位置比真正的配置错误更早、更容易误导排查方向。中文文档一律写在 `docs/` 下，`check_env.py` 会检查这一点。

**② Windows 必须 `PYTHONUTF8=1`**

`langgraph_api` 读取自带 OpenAPI 文件时未指定编码，Python 回退到 GBK，遇到 UTF-8 字节即崩溃：

```
UnicodeDecodeError: 'gbk' codec can't decode byte 0x94 in position 1660
```

项目启动脚本已自动导出该变量，无需修改系统环境变量。

---

## 使用示例

### 1. 登录（获取 token）

```bash
curl -X POST http://127.0.0.1:8000/api/users \
  -H "Content-Type: application/json" \
  -d '{"nickname":"demo"}'
```

响应中的 `token` 用于后续所有请求：`Authorization: Bearer <token>`。

### 2. 新建会话

```bash
curl -X POST http://127.0.0.1:8000/api/sessions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <token>" \
  -d '{"title":"手臂红疹"}'
```

### 3. 上传症状照片 / 检查报告

```bash
curl -X POST http://127.0.0.1:8000/api/files \
  -H "Authorization: Bearer <token>" \
  -F "files=@rash.jpg" \
  -F "session_id=<session_id>" \
  -F "kind=image"
```

返回各文件的 `file_id`。

### 4. 发起一轮问诊（SSE 阶段推送）

```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -H "Authorization: Bearer <token>" \
  -d '{"session_id":"<session_id>","content":"手臂起红疹三天，有点痒","attachment_ids":["<file_id>"]}'
```

响应为 `data:` 分块，每块是一个阶段事件（识图 / 结构化 / 路由 / 专科分析 / 融合）。

### 5. 取最终结果

```bash
curl -H "Authorization: Bearer <token>" \
  http://127.0.0.1:8000/api/results/<session_id>
```

### 接口一览

| 方法 | 路径 | 说明 | 鉴权 |
| --- | --- | --- | --- |
| GET | `/api/health` | 健康检查 | 否 |
| POST | `/api/users` | 昵称登录，换取 token | 否 |
| POST | `/api/sessions` | 新建会话 | 是 |
| GET | `/api/sessions` | 列出历史会话（分页） | 是 |
| GET | `/api/sessions/{id}` | 恢复会话（含医疗上下文） | 是 |
| DELETE | `/api/sessions/{id}` | 删除会话（级联） | 是 |
| POST | `/api/files` | 上传图片/报告（多选） | 是 |
| GET | `/api/files/{id}` | 取回原始文件 | 是 |
| POST | `/api/chat` | 一轮问诊，等待完整结果 | 是 |
| POST | `/api/chat/stream` | 一轮问诊，SSE 阶段推送 | 是 |
| GET | `/api/results/{session_id}` | 取最终九段式结果 | 是 |
| GET | `/api/results/{session_id}/specialties` | 取各专科原始意见 | 是 |

完整契约、SSE 事件结构与错误码见 [docs/API.md](docs/API.md)。

---

## 数据库表

启动时自动建库建表（`MYSQL_AUTO_CREATE=true`），结构快照见 [docs/schema.sql](docs/schema.sql)。

| 表名 | 说明 |
| --- | --- |
| `users` | 用户（昵称 + token） |
| `sessions` | 问诊会话 |
| `messages` | 消息（用户 / 助手） |
| `files` | 上传文件元数据（`original_name` 单列保存原始名） |
| `symptom_records` | 结构化症状记录 |
| `analyses` | 单次分析批次 |
| `analysis_results` | 九段式结果与专科原始意见 |
| `traces` | 节点级 Trace |

---

## 常见问题

**1. 启动报 `UnicodeDecodeError: 'gbk' codec can't decode ...`**

缺少 `PYTHONUTF8=1`。用 `scripts/serve.cmd` / `serve.sh` 启动，或在运行配置里手动加这个环境变量。

**2. 改完 `.env` 中文注释后启动失败**

`.env` 必须是纯 ASCII。中文注释会让 `python-dotenv` 在读取阶段就崩，报错与真实配置项无关。

**3. 端口 8000 被占用**

直接用 `main.py` 启动会自动换到邻近端口并打印实际地址；用脚本启动则需手动改 `--port` 或 `PORT`。

**4. 没有 API Key / 账号欠费，能跑吗**

能。`MODEL_PROVIDER=mock` 可完全离线跑通整条链路，单元测试与前端交互都能验证，只是回答内容为固定模拟值。

**5. RAG 检索一直返回空**

默认 `RAG_STORE=memory` + `RAG_EMBEDDER=mock`，知识库需先建索引；切到 `milvus` 前要先 `pip install pymilvus` 并启动 Milvus，再执行 `scripts/` 下的建库脚本。

**6. MySQL 连接报 `cryptography package is required for sha256_password`**

缺 `cryptography`。它在 `requirements.txt` 中已固定版本，重新 `pip install -r requirements.txt` 即可。

**7. 本地模型输出不是 JSON，或陷入重复死循环**

`ollama` 预设已针对 3B 模型设置 `repeat_penalty=1.5` 并强制 `response_format`；若自定义模型名，需同步调大 `MODEL_REPEAT_PENALTY`。

**8. `llama-server` 残留进程**

`main.py` 退出时只清理自己启动的实例。手工确认可执行 `python -m app.service_manager`（只读，不启动任何进程）。

---

## 数据安全与隐私

医疗数据涉及个人隐私，仓库对此有硬性约束：

- `data/`、`logs/`、`.env`、`*.dcm`、`*.nii`、影像文件均在 `.gitignore` 中，**不得提交真实患者数据**。
- `.env` 含数据库口令与模型 API Key，**绝不入库**。
- 上传文件落盘使用 `{file_id}{ext}`，**不使用用户原始文件名**；原始名只存 `files.original_name`。
- `GET /api/files/{id}` 需 token 校验，且**不加** `Cache-Control: public`——中间代理缓存他人检查报告是灾难性后果。
- 会话删除为级联删除，不留孤儿数据。

---

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 分层设计、依赖方向、数据流、记忆层、可观测性 |
| [docs/AGENT_DESIGN.md](docs/AGENT_DESIGN.md) | 图拓扑、编排约束、路由三层兜底、失败降级 |
| [docs/MCP.md](docs/MCP.md) | 能力层模块划分、工具接口、并发与失败处理 |
| [docs/PROMPT_DESIGN.md](docs/PROMPT_DESIGN.md) | 四层组装、模板清单、版本追踪 |
| [docs/SAFETY.md](docs/SAFETY.md) | 输入/输出安检、风险合并、免责声明 |
| [docs/API.md](docs/API.md) | 接口契约、SSE 事件、错误码 |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | 安装、配置、启动、故障速查 |
| [docs/TESTING.md](docs/TESTING.md) | 测试体系与验收记录 |
| [docs/schema.sql](docs/schema.sql) | 数据库结构快照（自动生成，勿手改） |
| [完善程序文档.md](完善程序文档.md) | 需求基线（74 节），代码注释按节号引用 |

---

## 贡献方式

1. Fork 并创建分支：`git checkout -b feature/your-feature`
2. 提交前本地自检：

```bash
python scripts/check_env.py
cd backend && ../.venv/Scripts/python.exe -m pytest -q
```

3. 提交：`git commit -m "feat: describe your change"`
4. 发起 Pull Request，说明改动动机、影响范围与验证方式

**提交前务必确认**：`.env` 未入库、`data/` 与 `logs/` 未入库、`.env` 仍为纯 ASCII、新增配置项已同步到 `.env.example`。

---

## 许可证

仓库当前未包含 `LICENSE` 文件，许可证信息**待补充**。在上传至公开仓库前建议明确选择（如 MIT / Apache-2.0），否则默认保留所有权利。

---

## 在线演示

访问地址：<http://43.142.75.9:8080/>

> 演示环境可能与本地最新代码存在版本差异；如页面无法访问或模型额度耗尽，请以本地部署为准。该服务仅供健康信息参考，**不构成医疗诊断**。
