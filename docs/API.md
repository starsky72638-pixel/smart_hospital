# 接口文档（第 48 节）

> 基础地址：`http://127.0.0.1:8000`
> 交互式文档（FastAPI 自动生成）：`http://127.0.0.1:8000/docs`
> 端到端验证脚本：`backend/scripts/smoke_test.py`（81 项断言）

---

## 0. 约定

### 认证

除 `POST /api/users` 与 `GET /api/health` 外，所有接口都需要：

```
Authorization: Bearer <token>
```

`token` 来自 `POST /api/users`，前端存 `localStorage`。

> ⚠ **「未登录」与「token 失效」返回同一个 `404`**，不是 `401`。
> 这样前端只需要一种处理方式：清掉本地 token，回到登录页。
> 服务端日志里两者是分得开的（`ForbiddenError` 与 `NotFoundError` 分别记录）。

### 错误响应

统一由 `app/api/__init__.py::register_exception_handlers` 映射：

```json
{"detail": "...", "status": "error", "request_id": "e49d7800af69"}
```

| 异常类 | 状态码 | 语义 |
|---|---|---|
| `ValidationError` | 400 | 业务层参数不合法 |
| `NotFoundError` | 404 | 对象不存在 |
| `ForbiddenError` | 404 | 对象存在但不属于你（**日志里与上面区分**） |
| `ServiceError` | 500 | 基类 |
| `UpstreamError` / `AgentRunError` | 503 | 模型 / 数据库 / MCP 失败 |

> 4xx 是调用方的问题，5xx 是我们的问题，日志级别分开（`warning` vs `error`）：
> 全是 error 的话，用户输错一个 id 就会在错误日志里制造一条噪音，
> 真正需要报警的那条反而被淹掉。

未捕获异常统一返回 `500`，body 里嵌了 `request_id`：

```json
{"detail": "服务内部错误，请稍后重试。（request_id=e49d7800af69）", "status": "error"}
```

响应头始终带 `X-Request-ID`，值与日志里的 `request_id` 一致。

---

## 1. 系统

### `GET /api/health`

无需认证。**任何依赖挂掉都不返回 500**——每一项探测自己吞异常并转成结果字段。

```json
{
  "status": "ok",
  "version": "0.2.0",
  "model": {
    "provider": "qwen",
    "using_mock": false,
    "api_key_configured": true,
    "roles": {
      "main":       {"provider": "openai-compat", "role": "main",       "model": "qwen3.5-omni-flash"},
      "specialist": {"provider": "openai-compat", "role": "specialist", "model": "qwen-plus"}
    }
  },
  "database": {"ok": true, "version": "8.0.43", "database": "smart_hospital"},
  "prompts":  {"ok": true, "templates": 18, "versions": {"common.safety": "1.0.0", "...": "1.0.0"}},
  "mcp":      {"server": "medical-skills", "transport": "inmemory", "tools": ["analyze_dermatology", "..."], "ok": true}
}
```

| 字段 | 说明 |
|---|---|
| `model.api_key_configured` | `false` 且 `using_mock=false` 时，模型调用必定失败 |
| `model.using_mock` | `true` 表示离线 Mock 模式，返回的是占位内容，**不是真实分析** |
| `database` | 失败时是 `{"ok": false, "error": "..."}` |
| `prompts` | 加载了几个模板、各是什么版本（第 33 节），失败时 `{"ok": false, "error": ...}` |
| `mcp.ok` | ⚠ 判据是**会话已建立**（`client.is_running`），不是「对象构造出来了」 |

> ⚠ `mcp.ok` 的判据刻意不是「对象存在」。`get_mcp_client()` 是懒加载单例，
> 不启动服务也能拿到实例，但它的 `call_tool` 会抛「MCP 会话尚未建立」。
> 只看对象存在就报 `ok=true`，等于把「服务是活的，但依赖没接上」这个
> **唯一**需要健康检查来说明的场景给盖住了——运维看到全绿，
> 而每一次专科调用都在失败。

**上线前自检清单**：`status == "ok"`、`api_key_configured == true`、
`using_mock == false`、`database.ok == true`、`mcp.ok == true`。

---

## 2. 用户与会话

### `POST /api/users` — 轻量登录

无需认证。传入昵称，**永远新建一个用户**并签发 token。

```json
// 请求
{"nickname": "小明"}

// 201 Created
{"id": "3f2a...", "nickname": "小明", "role": "user",
 "token": "Zt9...", "created_at": "2026-09-11T10:00:00"}
```

| 校验 | 值 |
|---|---|
| 昵称长度 | 1 ~ 24 字符（`NICKNAME_MIN` / `NICKNAME_MAX`） |
| token | `secrets.token_urlsafe(32)` |

> ⚠ **昵称只用于标识，token 才是凭证。** 登录**不会**按昵称找回已有用户——
> 那样的话，任何人在登录框里输入「张三」就拿到了张三的全部咨询记录。
> 这不是一个「MVP 先这样」的问题，它是一条真实的越权路径，
> 而代价是零：新建用户的实现反而更简单。
>
> `role` 字段当前固定为 `"user"`，为后续权限体系预留。

### `POST /api/sessions` — 创建会话

需要认证。

```json
// 请求（title 可省略）
{"title": ""}

// 201 Created → SessionDetail
{"id": "a1b2...", "title": "新的问诊", "status": "active",
 "current_stage": null, "risk_level": null, "specialty_keys": [],
 "medical_context": {}, "created_at": "...", "updated_at": "...", "messages": []}
```

`list_sessions` 会按 `updated_at` 倒序返回；标题会在首轮问诊后由
`rename_if_default()` 自动改成用户第一句话的摘要。

### `GET /api/sessions` — 历史列表

需要认证。查询参数 `limit`（1~100，默认 50）、`offset`（≥0，默认 0）。

```json
{"total": 3, "items": [
  {"id": "...", "title": "膝盖疼了三天", "status": "active", "risk_level": 2,
   "specialty_keys": ["orthopedics"], "message_count": 4,
   "created_at": "...", "updated_at": "..."}
]}
```

### `GET /api/sessions/{session_id}` — 查询并恢复会话

需要认证。返回 `SessionDetail`，含 `messages`（含 `attachment_ids`）与
`medical_context`——前端刷新页面后靠这个接口恢复整个对话。

### `DELETE /api/sessions/{session_id}` — 删除会话

需要认证，**204 No Content**。级联删除该会话的分析结果、专科分析、
Trace、症状记录与消息（`repository.delete_session_data`）。

---

## 3. 文件

### `POST /api/files` — 批量上传

需要认证，`multipart/form-data`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `files` | file[] | 一次最多 8 个（`MAX_FILES_PER_REQUEST`） |
| `session_id` | string | 可空，留空表示还没绑定会话 |
| `kind` | string | `image` / `report`，留空则**嗅探内容** |

```json
// 201 Created
{"items": [
  {"file_id": "9c1d...", "kind": "image", "name": "photo.jpg",
   "mime": "image/jpeg", "size": 245678, "width": 1344, "height": 1008}
]}
```

| 限制 | 值 |
|---|---|
| 单文件上限 | 20 MiB（`MAX_UPLOAD_BYTES`） |
| 单请求文件数 | 8 |
| 支持格式 | JPEG / PNG / WEBP / BMP（`probe_image` 校验） |

**`kind` 的判定优先看内容，不看扩展名**：

```python
if looks_like_pdf(data): return "report"   # 内容嗅探 b"%PDF-"
if suffix == ".pdf":    return "report"
return "image"
```

> 微信导出的报告经常叫 `微信图片_2024.jpg`。只看扩展名的话，一份 PDF 报告
> 会被当成图片丢给视觉模型，模型对着一堆二进制字符只能编出一段看起来很像
> 诊断的描述——这是本项目最不能接受的一类错误。

落盘路径是 `data/uploads/{file_id[:2]}/{file_id}{ext}`：

- 两级目录是为了避免单目录堆几万个文件；
- **不用用户的原始文件名**（原始名只存在数据库的 `original_name` 列里）。

### `GET /api/files/{file_id}` — 取文件

需要认证，返回 `FileResponse`，响应头 `Cache-Control: private, max-age=300`。

> ⚠ 有 token 保护，但**不加** `public`——中间代理缓存了别人的检查报告是灾难性的。

---

## 4. 问诊

### `POST /api/chat` — 非流式一轮

需要认证。请求体：

```json
{"session_id": "a1b2...", "content": "右膝盖疼了三天，上下楼加重", "attachment_ids": ["9c1d..."]}
```

`content` 上限 4000 字符，可以只传附件。文本与附件**都为空**时返回 400：
`请描述您的症状，或上传一张图片 / 检查报告。`

响应 `ChatResponse`：

```json
{
  "session_id": "a1b2...", "trace_id": "7e8f...",
  "reply": "……（九段式正文）",
  "needs_followup": false,
  "followup_questions": [],
  "specialties": ["orthopedics", "dermatology"],
  "specialty_names": ["骨科", "皮肤科"],
  "risk": {"level": 2, "label": "建议近期就医", "advice": "预约相关专科门诊",
           "is_emergency": false, "signals": []},
  "disclaimer": "AI 分析结果仅用于健康咨询、症状初筛和就医分诊参考，不能替代医生诊断。",
  "finished": true, "elapsed_ms": 18342
}
```

| 字段 | 说明 |
|---|---|
| `needs_followup` | `true` 时 `reply` 是一段追问，`finished` 为 `false` |
| `risk.signals` | 命中的危险信号中文名（来自规则层） |
| `disclaimer` | **医疗安全声明，前端必须展示，不可省略** |
| `trace_id` | 与 `traces` 表、日志里的 `trace_id` 一致 |

> ⚠ 这个结构里**没有**任何暴露 reasoning 的字段（`schemas/result.py` 模块
> docstring 明写）。第 46 节要求不要把 Chain of Thought 暴露给用户。

### `POST /api/chat/stream` — SSE 阶段状态流

需要认证，请求体同上。响应 `text/event-stream`：

```
event: stage
data: {"stage": "input_guardrail", "label": "正在进行安全检查", "status": "running", "detail": ""}

event: stage
data: {"stage": "multimodal_analysis", "label": "正在分析图片", "status": "running", "detail": ""}

event: stage
data: {"stage": "specialty_analysis", "label": "正在进行专科评估", "status": "done", "detail": "「五官科」"}

event: result
data: {……同 POST /api/chat 的 ChatResponse……}
```

事件顺序：

1. `event: stage` × N —— `data` 是 `StageEvent`，键为 `stage` / `label` / `status` / `detail`。
   `status` ∈ `running` / `done` / `error`。
2. **恰好一个**终止事件，二者不会同时出现：
   - `event: result` —— `data` 是完整的 `ChatResponse` JSON；
   - `event: error` —— `data` 是 `{"message": "..."}`。
3. `error` 永远是最后一个事件，之后流立即结束。

响应头：

```
Content-Type: text/event-stream
Cache-Control: no-cache, no-transform
Connection: keep-alive
X-Accel-Buffering: no
```

**三条容易踩的坑：**

> ⚠ **HTTP 状态码永远是 200。** 用 POST 而不是 `EventSource`（因为要带 token
> 和 JSON body），代价是出错时不能再改状态码——响应头早就发出去了。
> 因此所有错误都走 `event: error` 帧。

> ⚠ **`X-Accel-Buffering: no` 不能省。** 中间的代理（nginx、公司网关）默认会
> 把 `text/event-stream` 缓冲起来，直到响应结束才一次性吐给浏览器——
> 那等于完全没有流式效果，而且很难排查（后端日志显示推送正常）。

> ⚠ **只推阶段状态，不推模型的任何推理内容。** 第 46 节明确要求
> 不要把 Chain of Thought 暴露给用户。

阶段名与中文标签的映射在 `schemas/common.py::STAGE_LABELS`（13 项），
前端直接显示 `label`，不自己拼中文。

---

## 5. 结果

### `GET /api/results/{session_id}` — 最新结果

需要认证。查询参数 `index`（默认 `-1`，负数从末尾数）。

```json
{
  "id": "5a6b...", "session_id": "a1b2...", "trace_id": "7e8f...",
  "risk": {"level": 2, "label": "建议近期就医", "advice": "预约相关专科门诊",
           "is_emergency": false, "signals": ["胸痛"]},
  "answer": "……完整正文……",
  "sections": {
    "symptom_summary": "……", "analysis_direction": "……",
    "specialty_analysis": [{"specialty": "orthopedics", "specialty_name": "骨科", "content": "……"}],
    "concerns": [], "missing_info": [], "suggested_exams": [],
    "care_advice": "……", "risk_notice": "……", "disclaimer": "……"
  },
  "unavailable_specialties": ["dermatology"],
  "created_at": "..."
}
```

`sections` 就是第 39 节的**九段式**。第 9 段 `disclaimer` 由
`render_sections()` 留空、`output_guardrail` 填（见 [SAFETY.md](SAFETY.md) 第 6 节）。

| 字段 | 说明 |
|---|---|
| `risk.signals` | 取自 `sessions.medical_context["emergency_signals"]`，是**会话累计**的，不是本轮的 |
| `unavailable_specialties` | 这一轮调用失败、**系统没有为它们编造结论**的专科 |

404 的两种情形，`detail` 不同：

- `这个会话还没有生成分析结果。`
- `结果序号超出范围：3（共 2 条）`

### `GET /api/results/{session_id}/specialties` — 各专科原始分析

需要认证。

```json
{"session_id": "a1b2...", "total": 2, "items": [
  {"specialty": "orthopedics", "status": "ok", "error": null, "risk_level": 2,
   "model": "qwen-plus", "prompt_id": "specialist.orthopedics", "prompt_version": "1.0.0",
   "latency_ms": 4210, "created_at": "...", "result": {……SpecialistResult……}}
]}
```

**失败的专科也照原样返回**（`status` 为 `failed` / `unavailable`，带 `error`）：

> 把它们过滤掉会让调用方以为「这个专科没被分析过」，而事实是
> 「分析过但没成功」——这两件事对排查完全不同。

---

## 6. 静态资源

| 路径 | 说明 |
|---|---|
| `GET /` | 首页 `frontend/index.html` |
| `GET /consult.html` | 问诊页（对话流 + 上传 + 阶段状态） |
| `GET /result.html` | 结果页（九段式） |
| `GET /history.html` | 历史咨询 |
| `GET /docs` | Swagger UI |
| `GET /openapi.json` | OpenAPI 规范 |

> ⚠ 注册顺序是刻意的：先 `register_exception_handlers(app)`，再
> `app.include_router(api_router)`，**最后**才 `app.mount("/", StaticFiles(...))`。
> 静态资源挂在 `/` 上——挂载早了会吞掉所有 API 请求，
> 异常处理器注册晚了会接不到静态资源那些请求。

---

## 7. 完整调用示例

```bash
BASE=http://127.0.0.1:8000

# 1. 登录
TOKEN=$(curl -s -X POST $BASE/api/users -H 'Content-Type: application/json' \
  -d '{"nickname":"小明"}' | python -c "import sys,json;print(json.load(sys.stdin)['token'])")

# 2. 建会话
SID=$(curl -s -X POST $BASE/api/sessions -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{}' | python -c "import sys,json;print(json.load(sys.stdin)['id'])")

# 3. 上传患处照片
FID=$(curl -s -X POST $BASE/api/files -H "Authorization: Bearer $TOKEN" \
  -F "files=@photo.jpg" -F "session_id=$SID" \
  | python -c "import sys,json;print(json.load(sys.stdin)['items'][0]['file_id'])")

# 4. 问诊（非流式）
curl -s -X POST $BASE/api/chat -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d "{\"session_id\":\"$SID\",\"content\":\"右膝盖疼了三天\",\"attachment_ids\":[\"$FID\"]}"

# 5. 问诊（流式，看阶段状态）
curl -N -X POST $BASE/api/chat/stream -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' \
  -d "{\"session_id\":\"$SID\",\"content\":\"上下楼加重\"}"

# 6. 取结果
curl -s "$BASE/api/results/$SID" -H "Authorization: Bearer $TOKEN"
```

> ⚠ curl 的 `-H` 值**必须是 ASCII**。写 `Authorization: Bearer 伪造的token`
> 会在客户端就抛 `UnicodeEncodeError: 'ascii' codec`，请求根本发不出去——
> 看起来像服务端问题，其实不是。（`smoke_test.py` 里踩过这个坑。）

完整的端到端验证：

```bash
cd backend && ../.venv/Scripts/python.exe scripts/smoke_test.py
```
