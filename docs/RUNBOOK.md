# 运行手册

> 从零到跑通，以及出问题怎么查。
> 配置项全集见 [.env.example](../.env.example)，此处只列需要动手的。

---

## 1. 环境要求

| 项 | 要求 | 本项目实测 |
|---|---|---|
| 操作系统 | Windows 10/11、macOS、Linux | Windows 11 家庭中文版 |
| Python | ≥ 3.10 | 3.12.3（venv 在 `.venv/`） |
| MySQL | ≥ 5.7（需要 `JSON` 列类型 + `caching_sha2_password`） | 8.0.43 |
| 磁盘 | ~1GB（依赖 + 日志 + 上传文件） | — |
| 网络 | 能访问 `dashscope.aliyuncs.com` | 已通 |
| GPU | **不需要** | 本机 RTX 4050 6GB，未使用 |

> 模型走云端 API，本地不需要显卡。6GB 显存跑不动 7B 级视觉模型，
> 这也是选择 API 而非本地推理的原因之一。

---

## 2. 首次安装

```bash
cd /c/Users/lenovo/PycharmProjects/smart_hospital

# 1) 依赖（.venv/pip.ini 已配阿里云镜像，仅对本项目生效）
pip install -r requirements.txt

# 2) 配置
cp .env.example .env
#    至少确认两处：MODEL_API_KEY 与 MYSQL_PASSWORD

# 3) 确保 MySQL 在跑（库不用建，服务启动时会自动建）
mysql -u root -p123456 -e "select version()"
```

> **`.env` 必须保持纯 ASCII**（英文注释）。中文注释会让 dotenv 在
> zh-CN Windows 上以 GBK 解码而崩溃。中文说明一律放 `/docs`。

### 数据库会自己建

服务启动时 `init_database()` 执行：

1. `CREATE DATABASE IF NOT EXISTS smart_hospital`（`MYSQL_AUTO_CREATE=true` 时）
2. `Base.metadata.create_all()` 建 8 张表

**不需要手工执行 `docs/schema.sql`。** 那个文件是给 DBA 审阅 / 生产环境
手工初始化 / 排查「这一版有哪些列」用的快照。

> ⚠ `create_all` **只建不存在的表，不会改已存在的表结构**。加了新列之后，
> 老库需要手工 `ALTER TABLE`，或者开发期直接删库重建。

---

## 3. 配置项

全部配置集中在 `backend/app/config/`（`__init__.py` + `agent_config.py` +
`risk_rules.json`），从项目根 `.env` 读取。
**这是全项目唯一读取环境变量的地方**，`os.getenv` 不得散落到其他模块。

### 必填

| 变量 | 说明 |
|---|---|
| `MODEL_API_KEY` | 阿里云百炼 API Key，形如 `sk-...`。不填则无法真实调用 |
| `MYSQL_PASSWORD` | MySQL 口令（本项目实测 `123456`） |

### 模型（第 34–36 节）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODEL_PROVIDER` | `qwen` | 选供应商预设：`llamacpp`（本地生产，llama.cpp）、`ollama`（本地回滚）、`qwen`（阿里云）、`mock`（离线占位，不消耗额度） |
| `MODEL_NAME` | 空 | **全局**覆盖。设了它两个角色都用同一个模型，等于放弃成本分层 |
| `MAIN_MODEL_NAME` | 预设 `vision_model` | 主 Agent 必须多模态（要读照片与报告）。**2026-09-28 前这个是死键**（代码拼成了 `MAIN_MODEL_MODEL_NAME`），现已修好 |
| `SPECIALIST_MODEL_NAME` | 预设 `text_model` | 专科纯文本即可，成本更低 |
| `MAIN_MODEL_TIMEOUT` / `SPECIALIST_MODEL_TIMEOUT` | `120` | 单次调用超时（秒），按角色分 |
| `MAIN_MODEL_TEMPERATURE` / `SPECIALIST_MODEL_TEMPERATURE` | `0.2` | |
| `MODEL_MAX_RETRIES` | `2` | 结构化输出解析失败后的重试次数 |
| `MODEL_BASE_URL` | 跟随预设 | OpenAI 兼容协议端点。生产预设 `llamacpp` ⇒ `http://127.0.0.1:8080/v1` |

`DASHSCOPE_API_KEY` 作为 `MODEL_API_KEY` 为空时的回退，二者设一个即可。

#### 本地引擎：llama.cpp（生产默认，2026-09-28 起）

生产不再使用 Ollama。同一份 Q4_K_M 权重在本机 6GB 显卡上的实测对比：

| 引擎 | 显存利用 | 输出速度 | 结论 |
|---|---|---|---|
| `ollama` | 只把 3.09GB / 6.17GB 放上显卡，其余回落 CPU | 约 **0.067 token/s** | 不可用 |
| `llama-server` | 20/28 层上显卡 | 约 **13.5 token/s** | 生产采用 |

差距约 270 倍，这是「能不能真的跑 7B」的分界线，不是调优取舍。

**引擎要单独启动**，主程序（`scripts/serve.sh`）不会拉起它：

```sh
./scripts/serve_model.sh          # 前台运行，Ctrl-C 停止
SLOTS=3 NGL=20 ./scripts/serve_model.sh   # 覆盖单个参数
```

脚本内已固定并注释了推荐参数。要点：

- **`--mmproj` 不能省**。不带它服务是纯文本的，主 Agent 的图文分析会直接失败。
- **`-np 3`**（不是越大越好）：`-c` 是**总**上下文，slot 越多每 slot 分到的越少。
  `-np 4` 时每 slot 只有 8192，而「最长专科 prompt ≈5100 + 最终重试输出 3072」≈8172，
  只剩 20 token 余量；`-np 3` 每 slot 11008，余量充足。3 也正好等于
  LangGraph 并行派发专科的峰值数（合并后只有 3 个专科）。
- **提示词缓存默认开启**。历史上的「请求挂死」触发条件是 `-np 1`（单槽），
  不是缓存本身；`-np 3` 下缓存是纯收益（重复 system 前缀的请求从 6.5s 降到 2.2s，
  带图并发快 38%）。要退回逐次重算：`NO_CACHE_PROMPT=1`。
- **不要靠降 `-ngl` 省显存**：实测 20→16 只差约 40 MiB，显存大头是
  mmproj（1.35GB）+ 总 KV（由 `-c` 决定）+ 计算缓冲。真要腾显存就降 `CTX`。
- 运行期显存余量只有约 130~230 MiB（已实测最重负载可通过）。若同时跑别的
  占显存程序，先把 `CTX` 降到 24576。

**回滚到 Ollama**：`.env` 里取消注释 `MODEL_PROVIDER=ollama` 与
`MODEL_BASE_URL=http://127.0.0.1:11434/v1` 两行即可，其余配置无需改动
（两套预设的运行期开关逐项相同）。

> ⚠ **Ollama 不能停**。只有**生成**换到了 llama.cpp；RAG 的**嵌入**仍在
> Ollama 上（`RAG_EMBEDDER=bge-m3`，`RAG_EMBED_BASE_URL=http://127.0.0.1:11434`）。
> Ollama 不在时嵌入调用失败、`guideline_for()` 返回空串，**RAG 会静默退化为
> 「没有 RAG」**——不报错、不中断，只是答案悄悄变差。
>
> 因此生产运行期依赖三个进程：
> `llama-server`（生成，:8080）+ `ollama`（嵌入，:11434）+ `Milvus`（向量库，:19530）。
> Milvus 未常驻同样会静默降级（见 `rag/retriever.py`）。


### 数据库（第 45 节）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MYSQL_HOST` / `MYSQL_PORT` | `127.0.0.1` / `3306` | |
| `MYSQL_USER` / `MYSQL_PASSWORD` | `root` / 空 | |
| `MYSQL_DATABASE` | `smart_hospital` | 不存在时会自动建 |
| `MYSQL_AUTO_CREATE` | `true` | **生产环境建议关闭**，由运维执行 `docs/schema.sql` |
| `MYSQL_POOL_SIZE` / `MYSQL_MAX_OVERFLOW` | `10` / `10` | |
| `MYSQL_POOL_RECYCLE` | `1800` | MySQL 默认 8 小时断开空闲连接，预检 + 回收避免拿到失效连接 |
| `MYSQL_ECHO` | `false` | `true` 会打印每条 SQL，只在排查时开 |

### MCP（第 25–29 节）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MCP_TRANSPORT` | `inmemory` | 同进程、真实 MCP 协议、无子进程 |
| `MCP_SERVER_NAME` | `medical-skills` | |
| `MCP_CALL_TIMEOUT` | `180` | 单次工具调用超时（秒） |

### Agent 行为（第 62、63 节）

| 变量 | 默认 | 说明 |
|---|---|---|
| `AGENT_PARALLEL_SPECIALISTS` | `true` | `false` 时专科串行——**只用于排查**，日志好读但慢得多 |
| `AGENT_SPECIALIST_RETRIES` | `1` | 专科失败后重试次数 |
| `AGENT_NODE_TIMEOUT` | `180` | |

### 文件服务（第 44 节）

| 变量 | 默认 | 说明 |
|---|---|---|
| `MAX_UPLOAD_BYTES` | `20971520` | 上传上限 20 MiB |
| `DATA_DIR` | `data` | 上传文件落地目录（相对项目根） |
| `MAX_IMAGE_SIDE` | `1344` | 送模型前的最长边，防止 base64 超限 |
| `JPEG_QUALITY` | `85` | 转码质量 |

### 日志与服务

| 变量 | 默认 | 说明 |
|---|---|---|
| `LOG_LEVEL` | `INFO` | `DEBUG` 可看到完整请求轨迹 |
| `LOG_MAX_BYTES` / `LOG_BACKUP_COUNT` | `10485760` / `5` | 10 MB × 5 份 |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | |
| `CORS_ORIGINS` | 本机两个地址 | 逗号分隔 |

---

## 4. 启动

### 方式 A：完整服务（前端 + API，推荐）

```bash
./scripts/serve.sh          # Git Bash / WSL / macOS / Linux
scripts\serve.cmd           # cmd / PowerShell / PyCharm 终端
./scripts/serve.sh --port 9000
```

然后浏览器打开 **http://127.0.0.1:8000**。
后端同时托管前端，一个地址即可，无需另起前端服务。

### 方式 B：LangGraph 开发服务器（调试图用）

```bash
./scripts/dev.sh            # 或  scripts\dev.cmd
```

访问 http://127.0.0.1:8123 查看图结构与逐步执行轨迹。
调试节点逻辑时用它，日常用方式 A。

### 方式 C：IDE 里点绿色三角（PyCharm）

直接右键 **`backend/app/main.py`** → `Run 'main'` 即可，**不需要配置任何参数**。

前提是 PyCharm 的解释器已选为本项目的 `.venv`（`Settings → Project → Python Interpreter`）。

> Working directory 填什么都不影响——`config/__init__.py` 用 `__file__` 推导
> 项目根目录，`.env` 和 `logs/` 的定位与工作目录无关。
> 但 **Interpreter 必须选 `.venv`**，否则依赖装不到。

**方式 C 不含热重载，改代码后需要手动重启。** 这是刻意的：IDE 场景要的是断点，
而 `reload=True` 时 uvicorn 会把真正的服务跑在子进程里，调试器挂在父进程上，
**断点会被静默跳过**——现象不像报错，只会让人以为是缓存问题。顺带也避免了
启动日志里出现三遍「前端静态资源已挂载」（`__main__` / `__mp_main__` / `app.main`），
那是 reloader 重新执行了一遍脚本文件。要热重载请用方式 A。

三种方式的区别：

| 方式 | 适用场景 | 热重载 | 进程数 | 编码处理 |
|---|---|---|---|---|
| A / B（脚本） | 日常运行，最省事 | 有 | 2（父+子） | 脚本自动设 `PYTHONUTF8=1` |
| C（IDE） | 需要断点调试 | **无** | 1 | 应用代码本身不依赖该变量；见下方说明 |

**关于方式 C 的编码**：`logging_config.py` 会把 `stdout`/`stderr` 强制切到 UTF-8，
所以控制台打印中文正常。`PYTHONUTF8=1` 真正不可省略的场景是 **`langgraph dev`**
（方式 B），它读取自带 OpenAPI 文件时会因 GBK 崩溃。

### 启动日志长这样

```
2026-09-11 10:23:38 | INFO     | -            | -        | -          | app.config      | Prompt 层就绪 | 模板数=18 | 目录=...
2026-09-11 10:23:39 | INFO     | -            | -        | -          | app.db.engine   | 数据库已就绪 | 库=smart_hospital | 表=8
2026-09-11 10:23:39 | INFO     | -            | -        | -          | app.mcp.client  | MCP 能力层已启动 | 服务=medical-skills | 工具=5
2026-09-11 10:23:39 | INFO     | -            | -        | -          | app.main        | 智慧医院 · 多模态智能分诊系统 启动完成 | 版本=0.2.0 | 模型=qwen | 数据库=smart_hospital
```

### 停止服务

**在运行服务的终端里按 `Ctrl + C`。** 在 PyCharm 中则是点运行窗口的红色方块 Stop 按钮。

**方式 A / B 下不要只靠 `taskkill` 杀进程。** 它们带 `--reload`，uvicorn 派生父子
两个进程，杀掉父进程后子进程仍占着端口、服务照常响应。实测过：杀掉两个 PID 后
`curl` 依然返回 HTTP 200，极具迷惑性。
（方式 C 没有 reload，是单进程，不存在这个问题。）

若终端已关闭、只能从外部停：

```bash
tasklist | grep python           # 列出所有 python 进程
taskkill //PID <每个PID> //T //F # 全部杀掉（//T 连子进程一起，会波及你其他 python 程序）

netstat -ano | grep ":8000" | grep LISTENING    # 判据：此命令无输出
```

**以最后一条命令无输出为准**，而不是 taskkill 报告"成功"。
`//T` 不能省：只杀父进程的话，子进程会活下来继续占端口——这正是上面
"杀掉两个 PID 后仍返回 200" 的成因。

### 重启 / 开机后恢复（2026-09-28 实测）

**本机开机后不是全自动**：3 个依赖能自启、2 个必须手动。逐项依据：

| 组件 | 开机后自动恢复 | 依据 |
| --- | --- | --- |
| MySQL 8.0 | ✅ | `sc qc MySQL80` → `START_TYPE = 2 AUTO_START` |
| ollama `:11434` | ✅ | 启动文件夹存在 `Ollama.lnk` |
| Milvus `:19530`（+attu `:8000`） | ❌ | 4 个容器 `restart policy = no`；Docker 不在 Run 键 / 启动夹 / 计划任务 |
| llama-server `:8080` | ❌ | 项目无自启配置 |
| FastAPI 主程序 | ❌ | 同上 |

三步手动恢复：

```bash
# 1) 向量库（先起 Docker Desktop）
cd /d/my-milvus && docker compose up -d

# 2) 模型服务；等 /health 返回 {"status":"ok"}（约 20~40s，要载 4.68GB + 1.35GB）
sh scripts/serve_model.sh

# 3) 主程序；宿主机 8000 被 milvus-attu 容器占用，固定用 8001
sh scripts/serve.sh --port 8001
```

一条命令确认全部就位：

```bash
sh scripts/check_deploy.sh 8001
```

它逐层报 MySQL / ollama / Milvus / llama-server / FastAPI，并额外断言三件事：
**载入的 mmproj 是 SFT 微调版**（防止误加载同目录的 Base / EyeOVRe2 变体）、
`provider=llamacpp`（防止退回 ollama 而不自知）、`using_mock=false`
（防止走离线占位）。出现 `[FAIL]` 行时按该行箭头给出的命令修复后重跑。

⚠ **ollama 不能停**：RAG 的**嵌入**仍在用它（bge-m3 `:11434`）。它不在时 RAG
不报错，而是静默退化成空检索 —— 自检脚本专门检查这一项。

### 启动前自检

```bash
python scripts/check_env.py
```

检查解释器、UTF-8 模式、依赖包、项目文件、`.env` 编码、
**MySQL 连通性**（走服务启动时的同一条路径：建库 + 建表 + `SELECT 1`）
与表数量。退出码 0 = 可用。**换机器或重装依赖后先跑这个。**

---

## 5. 验证

```bash
# 健康检查
curl http://127.0.0.1:8000/api/health

# 单元测试（199 项）
cd backend && ../.venv/Scripts/python.exe -m pytest app/tests -q

# 端到端冒烟测试（81 项断言）
cd backend && ../.venv/Scripts/python.exe scripts/smoke_test.py
```

`/api/health` **五项**都要满足才算就绪：

| 字段 | 期望 |
|---|---|
| `status` | `"ok"` |
| `model.api_key_configured` | `true` |
| `model.using_mock` | `false` |
| `database.ok` | `true` |
| `mcp.ok` | `true` |

> ⚠ `mcp.ok` 的判据是**会话已建立**（`client.is_running`），不是「对象构造出来了」。
> 它报 `false` 意味着每一次专科调用都会失败，而服务本身仍然能用——
> 输入安检、急症短路、追问这几条路径不依赖 MCP。

---

## 6. 日志

| 位置 | 内容 |
|---|---|
| 控制台 | 实时输出 |
| `logs/app.log` | 全量，10MB 轮转，保留 5 份 |

每条日志带 **request_id / trace_id / session_id** 三个关联 ID：

```
2026-09-11 10:25:01 | INFO     | e49d7800af69 | -        | -          | app.main          | --> POST /api/chat
2026-09-11 10:25:01 | INFO     | e49d7800af69 | 7e8f3c... | a1b2d4... | app.services.conversation_service | 开始一轮问诊 | 轮次=1 | 附件=1
2026-09-11 10:25:02 | INFO     | e49d7800af69 | 7e8f3c... | a1b2d4... | app.graph.nodes   | 风险初筛完成 | 等级=2 | 来源=merged
2026-09-11 10:25:02 | INFO     | e49d7800af69 | 7e8f3c... | a1b2d4... | app.mcp.adapter   | 专科分析完成 | 专科=orthopedics | 耗时=4210ms
2026-09-11 10:25:09 | INFO     | e49d7800af69 | 7e8f3c... | a1b2d4... | app.main          | <-- 200 POST /api/chat 耗时=8421ms
```

排查顺序：

1. 前端响应头 `X-Request-ID` → `grep` 这个 ID 还原整条 HTTP 链路；
2. 结果里的 `trace_id` → 查 `traces` 表看每个节点的入参出参：

```sql
select seq, stage, node, status, latency_ms, error
from traces where trace_id = '7e8f...' order by seq;
```

3. SQL 慢/异常 → `.env` 里临时开 `MYSQL_ECHO=true`。

想看完整请求体：把 `.env` 的 `LOG_LEVEL` 调成 `DEBUG`。

---

## 7. 常见问题

### 服务起不来：`Can't connect to MySQL server`

MySQL 没启动，或 `.env` 的口令不对。先单独验一下：

```bash
mysql -u root -p123456 -e "select version()"
```

### 服务起来了，但 `/api/health` 的 `mcp.ok` 是 `false`

MCP 会话没建起来。**这不阻止服务启动**（刻意的），但所有专科分析都会失败。

按顺序查：

1. 是不是直接 `python -c "from app.main import app"` 了？——那样不会走 lifespan 的启动钩子；
2. 看启动日志有没有 `MCP 能力层启动失败`，`error` 字段会告诉你原因；
3. `MCP 工具 xxx 调用超时` 且同样的代码在 `asyncio.run` 里正常
   → **事件循环 scope 不一致**，见 [MCP.md](MCP.md) 第 3 节。

### `Unknown column 'xxx' in 'field list'`

给已有库加了新列。`create_all` 只建不存在的表，不会改已存在的表结构。
开发期最省事的是删库重建：

```bash
mysql -u root -p123456 -e "drop database smart_hospital"
```

（重启服务即自动重建。生产环境走 Alembic。）

### `UnicodeDecodeError: 'gbk' codec can't decode byte 0x94`

**这是本项目在中文 Windows 上最容易踩的坑。**

`langgraph_api` 读取自带 OpenAPI 文件时未指定编码，Python 回退到系统默认的 GBK。
表现为 `langgraph dev` 和 `langgraph --help` 直接崩溃。

**修复**：用包装脚本启动（它们会设 `PYTHONUTF8=1`）：

```bash
./scripts/dev.sh            # 正确
langgraph dev               # 错误 —— 会崩
```

如果非要手动跑，先 `export PYTHONUTF8=1`。

> 不改系统环境变量、不改注册表——本项目所有编码修复都限定在 `scripts/`
> 包装脚本内，不影响你机器上的其他项目。

### `AttributeError: module 'langgraph_api' has no attribute 'logging'`

**报错信息是骗人的，真因和 logging 无关。**

完整堆栈形如：

```
File "logging/config.py", line 105, in _resolve
    found = getattr(found, n)
AttributeError: module 'langgraph_api' has no attribute 'logging'
...
ValueError: Unable to configure formatter 'simple'
```

真因是 **`colorama` 没装**。`langgraph_api/logging.py` 使用 structlog 的
`ConsoleRenderer(colors=True)`，该组件在 Windows 上强制要求 colorama；
缺失时 `import langgraph_api.logging` 抛 `SystemError`，导致这个子模块
从未成功注册，于是 `getattr` 找不到 `logging` 属性——报错指向的是**后果**而非**原因**。

复现与确认：

```bash
python -c "import langgraph_api.logging"
# SystemError: ConsoleRenderer with `colors=True` on Windows requires
#              the colorama package installed.
```

**修复**：

```bash
pip install colorama
```

> **为什么容易被误删**：`pip show colorama` 只会列出 `pytest` 这个依赖方，
> 看起来像是测试残留。但 structlog 没把它声明为硬依赖（仅 Windows 可选），
> 所以卸载后 pip 不会自动装回。本项目已把它写进 `requirements.txt` 并加注释，
> `check_env.py` 也会校验，缺失时直接 `[FAIL]`。

### `.env` 读取时崩溃

`.env` 里混进了中文。改成英文注释，中文说明写到 `/docs`。

### `503 问诊分析失败`

模型 / 数据库 / MCP 三个来源之一挂了，`detail` 里带异常类型。
**用户那条消息已经落库了**——这是刻意的（调模型要十几秒，先存原话）。

### 模型侧 502 / 503

| 现象 | 原因 |
|---|---|
| `API Key 无效或已过期` | Key 复制错了、被禁用或欠费 |
| `触发限流或额度不足` | qwen 系列有 QPS 与免费额度限制 |
| `模型调用超时` | 调大 `MAIN_MODEL_TIMEOUT` / `SPECIALIST_MODEL_TIMEOUT` |
| `模型连续 N 次未能返回符合 X 的结构化输出` | 换模型或调低 `MODEL_TEMPERATURE`；`detail` 里带最后一次的解析错误 |

> ⚠ 模型服务**完全不可用**时，急症用户的路径仍然是通的：
> 4 级短路不经过模型（见 [SAFETY.md](SAFETY.md) 第 1 节）。

### 端口占用 `Address already in use`

```bash
netstat -ano | findstr :8000     # 查占用进程 PID
taskkill /PID <pid> /F
```

或换端口：`./scripts/serve.sh --port 9000`。

### 图片上传后报"不支持的格式"

支持 JPEG/PNG/WEBP/BMP（由 `probe_image` 校验，同时兼容文件头里的
GIF/TIFF/MPO）。手机拍的 HEIC 需先转 JPEG。

> 注意 PDF **不是**走图片路径：`detect_kind` 会嗅探 `%PDF-` 文件头，
> 把它当报告用 pypdf 抽文本。扩展名改成 `.jpg` 也没用——
> 判据是内容，不是扩展名。

### 服务返回 `using_mock: true`

`MODEL_PROVIDER=mock`。此时返回的是占位文本，**不是真实分析**。
改成 `qwen` 并配好 Key 后重启。

> Mock 模式有两个刻意的行为，别误当成 bug：
> 风险等级固定回 1 级（它不识别急症，真正的等级由规则层给出）；
> 专科路由默认返回**全部四个**（离线联调最需要验证的是多专科并行汇聚）。

### 想要真实模型的完整一轮验证

```bash
# .env 里设 MODEL_PROVIDER=qwen + 真实 MODEL_API_KEY
./scripts/serve.sh
# 然后走一遍：登录 → 建会话 → 传图 → 问诊 → 看结果页
```

---

## 8. 目录速查

```
smart_hospital/
├── .env / .env.example      配置（ASCII）
├── requirements.txt         依赖
├── backend/
│   ├── langgraph.json       LangGraph 配置（须在 backend/ 下）
│   ├── pytest.ini           测试配置（事件循环 scope，见 MCP.md）
│   ├── app/                 应用代码（约 13.4k 行）
│   └── scripts/smoke_test.py
├── frontend/                前端四页面（由后端托管）
├── scripts/                 启动 / 自检脚本
├── docs/                    文档（本文件所在）
├── data/uploads/            上传文件（不入库）
└── logs/                    运行日志
```
