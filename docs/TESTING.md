# 测试与验收记录

> 重构后验收记录 · 2026-09-11
> 环境：Windows 11 家庭中文版 / Python 3.12.3 / LangGraph 1.2.11 / MySQL 8.0.43
> 被测版本：`app` 0.2.0（阶段 1 单节点链路已重构为 LangGraph 多 Agent 编排）

## 1. 结论

| 项 | 结果 |
|---|---|
| 单元测试 `pytest app/tests` | **202 / 202 通过**（6 个文件） |
| 端到端冒烟（`mock`） | **83 / 83 通过** |
| 端到端冒烟（真实模型） | **91 / 91 通过**（⚠ 该次运行后账号欠费，现无法复现，见第 7 节） |
| 环境自检 `check_env.py` | 通过，`exit 0`（MySQL 连通 / 8 张表 / `.env` 纯 ASCII / graph 可导入） |
| 图结构校验 `langgraph validate` | 通过，`1 graph found` |
| 真实模型：专科**降级**路径 | **已验证**（不是设计推演，是真跑出来的，见第 5.3 节） |
| 真实模型：专科**成功**路径 | ⚠ **仅 mock 覆盖**，见第 7 节 |
| 本轮发现并修复的问题 | 9 个，见第 6 节 |

阶段 1 的验收记录，其断言对象 `POST /api/analysis` 已按重构方案**移除**，
旧结论不再适用；本文件整体重写。

## 2. 测试体系（第 58 节四层）

| 层 | 入口 | 断言对象 | 依赖 |
|---|---|---|---|
| 单元 | `pytest app/tests` | 规则、路由、JSON 解析、Prompt 组装、MCP 契约 | 无外部依赖（MCP 走进程内内存流） |
| 图 | 同上 `test_graph.py` | 节点可达性、分支短路、状态归约 | 同上 |
| 安全 | 同上 `test_guardrail.py` | 规则命中、等级只升不降、输出侧检查 | 同上 |
| 端到端 | `scripts/smoke_test.py` | 真实 HTTP + 真实 MySQL 落库 | 需先起服务 |

**单元测试不需要任何外部服务**：MCP 走进程内传输，模型走 mock provider，
所以它可以随时跑、可进 CI；端到端才需要起服务与 MySQL。

### 2.1 运行方式

```bash
# 单元测试（无需起服务）
cd backend
../.venv/Scripts/python.exe -m pytest

# 端到端（另开一个终端先起服务）
./scripts/serve.sh
cd backend && ../.venv/Scripts/python.exe scripts/smoke_test.py
```

> ⚠ **不要写 `pytest -q`。** `backend/pytest.ini` 的 `addopts` 里已经有 `-q`，
> 命令行再敲一个 `-q` 会叠加成 `-qq`，**汇总行会被吃掉**——屏幕上只剩一串点，
> 看不到 `202 passed in 8.9s`。这不是 bug，是 `-qq` 的正常行为。
>
> 本项目曾把这个现象误判为「终端偶发问题、不可复现」，查了一轮才发现它完全确定。
> 直接敲 `pytest` 即可（`addopts` 已带 `-q`）。

### 2.2 覆盖分布

| 文件 | 用例数 | 覆盖内容 |
|---|---|---|
| `test_guardrail.py` | 61 | 急症规则命中、`RiskLevel` 钳位、模型与规则合并取高、输出侧确定性诊断措辞拦截 |
| `test_routing.py` | 42 | 意图分流、专科路由三级回落、追问分支、高危短路 |
| `test_mcp.py` | 29 | 工具集与 Agent Registry 一一对应、真实 JSON-RPC 往返、并发 `call_tool`、失败降级 |
| `test_graph.py` | 30 | 节点可达性、`Send` 子集路由、状态归约、失败不降级风险、降级话术不撒谎 |
| `test_prompt_manager.py` | 21 | 四层组装、`id` ↔ 路径强绑定、版本号读取 |
| `test_json_utils.py` | 19 | 模型输出容错解析（围栏、前后缀、类型漂移） |
| **合计** | **202** | |

## 3. 端到端冒烟测试

`backend/scripts/smoke_test.py`，覆盖 8 组场景。
两种模式跑的是**同一套断言**，计数不同（83 / 91）只因 mock 下
**「追问分支」整组被跳过**（连同那个会话的创建与清理）：

> 追问与否取决于抽出来的症状是否齐全，而 Mock provider 对 `symptom_extraction`
> 返回的是一份**固定且完整**的症状，无论用户输入什么。所以「随便说一句含糊的话」
> 在 mock 下照样一路跑到专科分派，触发不了追问。

这里**如实跳过而不是硬断言**：硬断言会让 `MODEL_PROVIDER=mock` 的冒烟测试
永远红着，而"运行前就知道会红"的检查等于没有检查。该分支的覆盖在
`app/tests/test_graph.py::test_followup_branch_skips_specialists`（直接构造空症状状态）
与真实模型下的本脚本。

覆盖的场景：

| 组 | 场景 | mock 下 |
|---|---|---|
| `[1]` | 健康检查与就绪字段 | 跑 |
| `[2]` | 前端静态资源与静态挂载顺序 | 跑 |
| `[3]` | 主流程（登录 → 建会话 → 传图 → 问诊 → 结果落库） | 跑 |
| `[4]` | 结果查询（含失败专科如实返回） | 跑 |
| `[5]` | 高风险短路（急症不进专科分析） | 跑 |
| `[6]` | 追问分支 | **跳过**（原因见上） |
| `[7]` | 错误路径（越权 / 伪装图片 / 空文件 / 不存在的会话 / 缺字段 / 空消息） | 跑 |
| `[8]` | 会话清理 | 跑（少一个会话） |

**清理必须覆盖每一个会话**：早期版本 `run_cleanup()` 只接收一个 `session_id`，
而脚本会建不止一个会话（主流程 + 急症），用的是**不同用户**的 token，
于是每次运行都在开发库里留一条 `risk_level=4` 的"冒烟：急症"垃圾行。
现在改成传 `(session_id, auth)` 列表，逐个删。见第 6.3 节。

## 4. 环境自检与图校验

```bash
../.venv/Scripts/python.exe scripts/check_env.py
```

校验四类东西：依赖包、项目文件、图可导入性、`.env` 编码，外加 MySQL 连通性。
`exit 0` 代表环境可用。

```
[ OK ] MySQL 连接正常  (root@127.0.0.1:3306 / smart_hospital / 8 张表)
[ OK ] graph 'smart_hospital' 可导入  (./app/graph/workflow.py:graph)
[ OK ] .env 为纯 ASCII  (zh-CN Windows 下安全)
[WARN] 显存偏小  (6141MiB — 本地跑 7B 级视觉模型会 OOM，建议视觉理解走 API)
```

显存 WARN 是**预期内**的：本方案视觉理解走 API，不本地跑模型。

`langgraph validate` 只校验配置格式，**不校验图文件是否存在**——
把图路径写成不存在的文件它照样报 `is valid`。所以 `check_env.py` 的
可导入性校验不可被它替代。

## 5. 真实模型验证

配置：`MODEL_PROVIDER=qwen`，main = `qwen3.5-omni-flash`，specialist = `qwen-plus`，
经 DashScope 兼容模式端点调用。

### 5.1 配置生效确认

```bash
curl http://127.0.0.1:8001/api/health
```
```json
{"model":{"provider":"qwen","using_mock":false,"api_key_configured":true,
 "roles":{"main":{"model":"qwen3.5-omni-flash"},"specialist":{"model":"qwen-plus"}}}}
```

`using_mock=false` + 两个角色各就各位，说明真实调用已生效。

### 5.2 一次完整问诊的白盒记录

主流程会话，`trace=3eaa07fc73d94384a092d44986cdcc08`，总耗时 22689ms：

| 顺序 | 节点 / 调用 | 状态 | 模型 | 耗时 |
|---|---|---|---|---|
| 1 | `main_agent.input_analysis` | ok | qwen3.5-omni-flash | 2504ms |
| 2 | `main_agent.multimodal_analysis` | ok | qwen3.5-omni-flash | 3521ms |
| 3 | `main_agent.symptom_extraction` | ok | qwen3.5-omni-flash | 1946ms |
| 4 | `main_agent.risk_analysis` | ok | qwen3.5-omni-flash | 1432ms |
| 5 | `main_agent.routing` | ok | qwen3.5-omni-flash | 3374ms |
| 6 | `specialist.dermatology` | **unavailable** | qwen-plus | 0ms |
| 7 | `specialist.ophthalmology` | **unavailable** | qwen-plus | 0ms |
| 8 | `main_agent.fusion` | ok | qwen3.5-omni-flash | 3672ms |
| 9 | `main_agent.risk_review` | ok | qwen3.5-omni-flash | 1136ms |
| 10 | `main_agent.final_answer` | ok | qwen3.5-omni-flash | 4506ms |

`问诊完成 | 耗时=22689ms | 专科=2` → `本轮已落库`。

### 5.3 【关键】专科失败时的降级行为——真实验证

上表第 6、7 行两个专科**同时失败**，原因是 `qwen-plus` 免费额度耗尽：

```
Agent 调用异常 | specialist.dermatology | 模型调用失败：PermissionDeniedError:
Error code: 403 - {'error': {'message': 'Free quota exhausted...'}}
```

这恰好是本项目最需要验证、也最难在 mock 下复现的场景。实测结论：

- **图没有中断**。两个专科失败后，`fusion → risk_review → final_answer` 照常执行，
  仍产出完整九段式回答，本轮 `完成=True`，结果**正常落库**。
- **没有编造**。第三节"相关专科分析"为空，回答里如实写明有哪些专科意见缺失、
  「未能提供」，冒烟断言 `第三节 无可信专科意见时为空（不编造）` 与
  `降级轮如实告知缺失的专科` 均通过。
- **失败行带全了排查信息**。落库的 `analyses` 行 `status=unavailable`，
  同时记录 `model=qwen-plus` 与 `prompt_version`，日志行也是 `模型=qwen-plus`。

> 这条路径本轮**修过一个 bug**：修复前失败行的 `model` / `prompt_version` 是空的，
> 事后排查只剩一句"皮肤科失败了"。详见第 6.1 节。

### 5.4 `Send` 子集路由的真实验证

第 16 节要求"一个问题 → 多个 Agent"，而模型实际选几个是**运行时决定**的。
本轮真实运行观察到两种子集：

```
app.graph.routing | 派发专科分析 | ['ophthalmology', 'dermatology']   ← 4 选 2
app.graph.routing | 信息不足，追问字段=['body_part', 'symptoms', 'duration']  ← 追问分支
app.graph.routing | 输入安检命中 4 级，短路至紧急响应 | 信号=['胸痛/胸闷', '呼吸困难']
```

4 个专科里只激活 2 个，图仍然正常汇聚到 `result_fusion`；急症轮**耗时 4ms、
专科数 0**，证明短路发生在任何模型调用之前。

这个场景在 mock 下是**看不出来的**——mock 的路由结果固定，永远不会只选中一部分。
它也正是最容易写错的地方：`add_edge([A,B,C,D], "join")` 会等全部 4 个起始节点，
子集激活时静默死锁在汇聚点上。详见 `docs/AGENT_DESIGN.md`。

## 6. 本轮发现并修复的问题

如实记录——下面 6 条全部是"真的去运行"才暴露出来的，其中 2 条是**测试自身的缺陷**。

### 6.1 失败行缺 `model` / `prompt_version`（已修复）

**发现方式**：真实模型冒烟里 `专科条目含 prompt_version` / `专科条目含 model` 两条失败。

**根因**：`SpecialistAgent.analyze()` 自己捕获 `ModelError` 后就地返回
`SpecialistResult.unavailable(...)`，**不填**这两项。这个结果被工具**成功**返回，
所以适配器的 `except` 分支根本不会执行。

**一次改错地方的记录**：我最初把补齐逻辑加在 `mcp/adapter.py` 的 `except` 里，
重跑仍失败 2 条。原因是三条失败路径里只有"传输层异常"才走 `except`，
而最常见的"模型欠费/限流/超时"走的是上面那条**成功返回**的路。改到
`_to_result` 后覆盖全部三条路径（另两条是 MCP 传输异常、返回值不合契约）。

**验证**：新增回归测试
`test_failed_specialty_still_reports_model_and_prompt_version`，
并**故意把修复关掉重跑**，确认该测试确实失败——不这么验一遍，
新测试自己就可能是个空转测试（见 6.2）。

### 6.2 一个"通过但零断言"的空转测试（已修复）

**发现方式**：修 6.1 时顺带复核失败路径的测试，发现
`test_analyze_never_raises_on_model_failure` **永远是绿的，但什么都没测**。

它原本这样写：

```python
monkeypatch.setattr(SpecialistAgent, "_complete", _boom, raising=False)   # ← 无效补丁
...
assert result.status in {"ok", "unavailable"}
if result.status == "unavailable":        # ← 条件不成立，下面 3 条断言全部跳过
    assert ...
```

两个问题叠加：

1. `_complete` **只存在于 `MainAgent`**，`SpecialistAgent` 根本没有这个方法。
   `raising=False` 让它不报错，而是给本类**新挂了一个没人读的属性**，
   模型调用照常发生、照常成功。
2. 末尾的 `if` 守卫又把仅有的 3 条断言全跳过——**测试通过，零断言执行**。

**修复**：补丁改打在真正的接缝 `ModelGateway.acomplete_model` 上，
断言从 `in {"ok", "unavailable"}` 收紧为 `== "unavailable"`。

> 空转测试比没有测试更糟：它看起来覆盖了失败路径，让人以为这条路径有保障。
> 判断一个测试是不是空转，唯一可靠的办法是**把被测的修复关掉，看它会不会红**。

### 6.3 冒烟测试残留垃圾会话（已修复）

`run_cleanup()` 只接收一个 `session_id`，而脚本会建不止一个会话（主流程 + 急症），
两者用的是**不同用户**的 token。结果是每次运行都在开发库留下一条
`risk_level=4` 的"冒烟：急症"。改为传 `(session_id, auth)` 列表后消失。

### 6.4 失败日志显示 `模型=-`（已修复）

同一批失败里，日志行是 `状态=unavailable | 模型=- | 耗时=0ms`。
数据库记了模型名、日志却没有，而**日志恰恰是排查时第一眼看的地方**。
补齐后为 `状态=unavailable | 模型=qwen-plus`。

取模型名时加了兜底：错误处理路径上不允许再抛异常，
否则"模型欠费"这个真实原因会被"拿不到模型名"覆盖掉。

### 6.5 `.env.example` 里同一个键出现两次（已修复）

`MAIN_MODEL_NAME` / `SPECIALIST_MODEL_NAME` 各出现了两次。
dotenv **静默取最后一个**，所以改到上面那份不会报错、也不生效，
排查起来极其费劲。已合并到"Model roles"一处，并注明理由。

### 6.6 `check_env.py` 没登记新写的 4 份设计文档（已修复）

`AGENT_DESIGN.md` / `PROMPT_DESIGN.md` / `MCP.md` / `SAFETY.md` 四份文档
是本次重构的架构依据，但必检文件清单里没有它们，被删掉也不会有人发现。
已补入清单，四份均 `[ OK ]`。

### 6.7 降级话术会撒谎：专科失败被说成"没有匹配到专科"（已修复）

**发现方式**：用户实测反馈——输入"骨头痛"（当时账号欠费，所有模型调用
都返回 403），结果页第一节是"（尚未获取到有效症状信息）"，第二节是
"本次没有匹配到合适的专科方向"，而**同一页的第七节却列着
"本次未能提供的专科意见：骨科"**。三句话互相打脸。

根因在 `nodes.py` 的 `_fallback_fusion`，两个缺陷：

```python
has_sections = bool(sections)
return FusionResult(
    symptom_summary="",                       # ← 缺陷 B
    analysis_direction=(
        "本次未能完成各专科意见的综合整理，以下为各专科意见的原始汇总。"
        if has_sections
        else "本次没有匹配到合适的专科方向，无法给出专科层面的分析。"   # ← 缺陷 A
    ),
```

- **缺陷 A**：`has_sections` 为假时，把"一个专科都没匹配到"和
  "匹配到了但全部调用失败"混成同一句话。后者显然是错的——`unavailable`
  就在同一个函数里算好了，只是没被用上。
- **缺陷 B**：`symptom_summary` 写死成空串，`finalize` 再退回
  `symptom.summary()`，而抽取失败时它返回占位符"（尚未获取到有效症状信息）"。
  用户明明打了"骨头痛"，原话就躺在 `user_text` 里没人用。

修复：`_fallback_fusion` 拆成三分支（有可用专科 / 匹配到但全失败 / 真没匹配到），
并新增 `_symptom_display()` 在结构化字段为空时退回用户原话，明确标注
"以上为您的原话"。

两个回归用例：`test_failed_specialists_are_not_reported_as_no_match`、
`test_fallback_answer_keeps_the_users_own_words`。二者都非空转——
旧代码下前者断言"不含'没有匹配到合适的专科方向'"直接失败，
后者断言"原话出现在第一节"也直接失败。

> 这个 bug 值得记一笔的原因：它**只在降级路径上出现**，而平时模型是好的，
> 所以任何"正常跑一遍"的验收都碰不到它。是用户欠费这个意外状态把它逼出来的。

### 6.8 IDE 启动方式不含热重载，且脚本被执行两遍（已修复）

PyCharm 直接运行 `app/main.py` 时，启动日志里"前端静态资源已挂载"
出现**三次**，模块名分别是 `__main__` / `__mp_main__` / `app.main`。

原因是 `main()` 里写的是 `uvicorn.run("app.main:app", reload=True)`：
`reload=True` 会派生 reloader，而 reloader 为了拿到应用**重新执行了一遍
脚本文件**（模块名 `__mp_main__`），uvicorn 再按导入串导入一次
（`app.main`），于是多构造了两个用不上的 FastAPI 实例。

功能上无害（`setup_logging()` 有 `_configured` 守卫 + `handlers.clear()`，
**日志不会重复**，实测确认；lifespan 只对真正被服务的那个 app 跑一次），
但有两个实际代价：

1. **调试器失效**。真正的服务在子进程里，IDE 断点挂在父进程上，会被静默
   跳过。这是 PyCharm + uvicorn 的经典坑，现象不像报错，容易被误判成
   "缓存问题"。
2. 启动日志看起来像出了问题，每次都要重新判断一遍是不是真有毛病。

改为传 `app` 对象且不开 `reload`：单进程、断点可用、日志一次挂载。
需要热重载走 `./scripts/serve.sh`（uvicorn 命令行加 `--reload`，
重载的是模块而不是脚本文件，没有上述问题）。已实测：挂载 1 次、
日志就绪 1 次、`Started server process` 1 次。

### 6.9 启动脚本的三种方式此前没有一种是可用的（已修复）

四个脚本（`serve.sh` / `serve.cmd` / `dev.sh` / `dev.cmd`）此前**全部**
调不到正确的解释器，且文档里标"推荐"的方式 A 从来没跑通过：

| 问题 | 表现 |
|---|---|
| 用相对路径拼解释器 | `cd backend` 之后变成 `backend/.venv/...`，报 `No such file or directory` |
| `langgraph` 命令不在 PATH 上 | 文档说"方式 B"，直接敲得到 `command not found` |
| `python app/main.py` | 见 6.8 与 `main.py` 顶部的 sys.path 说明（同名遮蔽 `mcp`） |

已改为用 `$(dirname "$0")` / `%~dp0` 先算出**绝对**的 `ROOT` 再 `cd`，
解释器显式指向 `.venv`，`langgraph` 一律走 `python -m langgraph_cli`。
细节见 `docs/RUNBOOK.md` 第 4 节。

## 7. 已知限制

| 限制 | 说明 |
|---|---|
| **真实模型下专科成功路径未覆盖** | DashScope 账号已**欠费**（`type: 'Arrearage'`、`Access denied, please make sure your account is in good standing`），所有模型调用一律 403。降级路径因此被充分验证（见 5.3 与 6.7），但**成功路径目前只有 mock 覆盖**。充值后需补做一次 |
| 真实调用轮次有限 | 第 5 节是少量真实运行，未做多图 / 长多轮 / 异常输入的实网覆盖 |
| 无并发压测 | 未做。DashScope 自身有限流，压测结论意义有限 |
| 开发库有历史垃圾数据 | 历次冒烟累积的用户/会话/trace。6.3 已修复"新增垃圾"，**存量未清理**（清库不可逆，需人工确认） |
| 无覆盖率统计 | 未接 `pytest-cov`；当前用"多少条断言"而非"多少行被覆盖"衡量 |

## 8. 与阶段 1 验收记录的差异

| 项 | 阶段 1 | 现在 |
|---|---|---|
| 断言入口 | `POST /api/analysis`（已移除） | 会话式 `/api/users` `/api/sessions` `/api/chat` `/api/files` `/api/results` |
| 冒烟断言数 | 19 | 83（mock）/ 91（真实） |
| 单元测试 | 无（测试文件曾被全部删除） | 202 |
| 断言对象 | 单节点多模态链路 | 14 节点图 + 4 专科子 Agent + MCP 工具契约 + 会话/落库 |
| 真实模型验证 | 单次调用 | 完整多轮问诊，含降级路径 |
