# MCP 能力层（第 25–29 节）

> 代码入口：`backend/app/mcp/`，测试：`backend/app/tests/test_mcp.py`。

---

## 1. 这一层解决什么

把「专科分析」变成一个**可被发现的、有标准契约的能力**，而不是主 Agent
代码里的一段 `if specialty == "ophthalmology": ...`。

带来的三个具体好处：

1. **主 Agent 不需要认识专科**。它只知道「有个工具叫 `analyze_ophthalmology`，
   收一个统一信封，返回一个结构化结果」。新增科室时改的是注册表，不是编排代码。
2. **调用方能在运行时问「你有什么能力」**，不用读源码。这是 `list_specialties`
   工具存在的理由，也是第 27 节的要求。
3. **协议边界是真的**。将来要把专科能力拆成独立进程/独立服务，
   换的是传输方式（`MCP_TRANSPORT`），业务层代码不动。

---

## 2. 模块划分

| 文件 | 职责 |
|---|---|
| `server.py` | 把 4 个分析工具 + 1 个能力发现工具注册到 `MCPServer` |
| `client.py` | 进程内长生命周期会话，供并发 `call_tool` |
| `adapter.py` | 隔离 MCP 协议与 Agent 逻辑，**失败降级在这里** |
| `schemas.py` | 工具入参 / 出参的信封（第 19、20 节） |

依赖方向是单向的：`adapter → client → server`，
而 `graph/nodes.py` 只 `import get_adapter`，不碰 server/client。

---

## 3. 传输方式：进程内（第 29 节）

当前是 `MCP_TRANSPORT=inmemory`：**真实的 MCP 协议（JSON-RPC），
走内存流，不起子进程**。

`client.start()` 做的事：

```python
streams = await stack.enter_async_context(create_client_server_memory_streams())
client_streams, server_streams = streams

self._server_task = asyncio.create_task(
    lowlevel.run(server_read, server_write,
                 lowlevel.create_initialization_options()),
    name=f"mcp-server-{self.server_name}",
)
session = await stack.enter_async_context(ClientSession(client_read, client_write))
await session.initialize()
```

传输方式做成配置项而不是写死：将来切 stdio（把专科能力挪到独立进程）时
改的是 `client.py` 里建流的那几行，`adapter.py` 与图都不用动。

### ⚠ 事件循环必须一致

`asyncio.create_task` 起的服务端 task **绑死在当时的那个事件循环上**。
如果 MCP 客户端在会话级循环里启动，而调用发生在函数级循环，
`call_tool` 就是在一个循环里等另一个循环里的 task——服务端永远不会被调度，
调用方一直等到超时。

表现是 `MCP 工具 xxx 调用超时`，而**同样的代码在 `asyncio.run` 里完全正常**。

所以 `backend/pytest.ini` 里这两条必须**同时**是 `session`：

```ini
asyncio_default_fixture_loop_scope = session
asyncio_default_test_loop_scope = session
```

只设其中一条会得到一个极难排查的挂起。

---

## 4. 工具接口

### 4.1 四个分析工具

每个专科一个，名字是 `analyze_<key>`（`analyze_dermatology`、
`analyze_orthopedics`、`analyze_ent`、`analyze_ophthalmology`）。

统一前缀是为了让能力发现的结果一眼能看出用途。

### 4.2 能力发现工具：`list_specialties`

默认返回：

```json
{
  "server": "medical-skills",
  "count": 4,
  "specialties": [{"key": "...", "name": "...", "domain": "...", ...}],
  "catalog_text": "..."
}
```

`detail=True` 时**额外**返回 `schema`（工具入参/出参的 JSON Schema）
与 `agents`（各 Agent 的自描述）。

默认不返回这两项：它们是给调试用的，体积大一个数量级。

`catalog_text` 与路由节点渲染的是**同一份目录**（同一个函数），
所以调用方通过 MCP 拿到的能力清单，与图里路由看到的**一定一致**。

### 4.3 ⚠ 入参要包一层 `payload`

线上参数格式是：

```json
{"payload": {"session_id": "...", "symptom": {...}, ...}}
```

因为工具签名是 `async def handler(payload: SpecialtyToolInput)`，
而 MCP 会把**函数参数名**当成顶层 key。

漏掉这一层是这套集成最容易犯的错——服务端返回的是：

```
1 validation error for ophthalmology_analysisArguments / payload / Field required
```

而不是「你少包了一层」，看着像 schema 出了问题。

**为什么选择报错而不是静默接受**：静默接受最坏——专科会拿到一个空症状去分析，
返回一段「信息不足」的**正常结论**，而调用方完全不知道参数根本没送达。

### 4.4 信封是统一的（第 19、20 节）

入参不是各专科自定义的字段，而是同一个 `SpecialistRequest`：
症状、主 Agent 假设、focus questions。出参同理。

> 工具传入自定义结构 = Main Agent 要按专科分支构造入参，
> 等于把专科知识泄漏到调用方。

---

## 5. 并发（第 62 节）

一次问诊会同时调用最多 4 个专科，走 `adapter.call_many(specs, request, parallel=...)`，
默认并发（`AGENT_PARALLEL_SPECIALISTS=true`）。

实测同一个 `ClientSession` 上 6 路 `call_tool` 并发 `asyncio.gather` 结果全部正确。

串行分支保留下来是**给人排查问题用的**（日志好读），
`test_parallel_and_serial_agree` 断言两条路径给出相同结果——
如果它们会分叉，排查出来的现象就不是真实现象。

---

## 6. 失败处理（第 63、64 节）

### 6.1 适配器**不抛异常**

```python
async def call(self, spec, request) -> SpecialistResult
```

重试 `AGENT_SPECIALIST_RETRIES` 次（默认 1，即失败后重试一次）之后，
返回 `SpecialistResult.unavailable(spec.key, spec.name, error)`。

> 调用方是**并行的图节点**，抛异常会把其他专科已经拿到的结果一起丢掉。
> 一次专科失败不该升级成整轮问诊失败。

`call_many()` 因此保证**部分失败不影响其余**：
每个专科要么给出结论，要么给出 `unavailable` 占位。

### 6.2 `unavailable` 不等于「空的正常结论」

失败结果必须同时满足三件事，少任何一条，融合节点就分不清
「这个专科看过了没问题」和「这个专科没看成」：

- 结论类字段全空（`possible_directions`、`suggested_exams`、`supporting_symptoms`）；
- `uncertainties` 里有说明缺口的话（**面向用户**的措辞，不能出现内部错误细节）；
- `error` 里保留技术细节（**给人排查**用）。

### 6.3 融合节点只信代码层的事实

`graph/nodes.py::finalize` 里：

```python
unavailable = list(fused.unavailable_specialties)
```

> 不可用专科以**代码层的事实**为准，不看模型说了什么（第 64 节）。

第九段之外会单独列出「本次未能提供的专科意见」，附一句
「**系统没有为它们编造结论**」。

---

## 7. 健康检查

`GET /api/health` 的 `mcp` 字段：

```json
{"server": "medical-skills", "transport": "inmemory", "tools": [...], "ok": true}
```

> ⚠ 判据是 `client.is_running`（会话已建立），**不是**「对象构造出来了」。
>
> `get_mcp_client()` 是懒加载单例，不启动服务也能拿到实例，但它的 `call_tool`
> 会抛「MCP 会话尚未建立」。只看对象存在就报 `ok=True`，等于把
> 「服务是活的，但依赖没接上」这个**唯一**需要健康检查来说明的场景给盖住了——
> 运维看到全绿，而每一次专科调用都在失败。

---

## 8. 怎么测

```bash
cd backend && ../.venv/Scripts/python.exe -m pytest app/tests/test_mcp.py -q
```

这一层测的是**协议契约**，不是医学逻辑。断言都走**客户端 API**
（`MCPClient.call_tool`）而不是服务端的工具函数，
这样将来换传输方式时测试不用改。

关键用例：

| 用例 | 防的是什么 |
|---|---|
| `test_client_reports_the_same_tool_set` | 服务端注册对了但客户端 list 出来不对 |
| `test_concurrent_calls_are_safe` | 并发调用互相串味（A 拿到 B 的结果） |
| `test_missing_payload_wrapper_is_rejected` | 漏包 `payload` 被静默当成空病例 |
| `test_one_failure_does_not_sink_the_others` | 一个专科挂了拖垮全部 |
| `test_parallel_and_serial_agree` | 并发分支与串行分支结果分叉 |

`test_servers_tools` 走的是 `MCPServer` **自己的**注册表
（`server._tool_manager._tools`），而不是我们代码里的列表——
后者只能证明「我们打算注册」，前者才能证明「真的注册上了」。
