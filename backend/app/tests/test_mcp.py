"""MCP 能力层（第 25-29、62、64 节）。

这一层测的是**协议契约**，不是医学逻辑：

- 注册的工具集与 Agent Registry 是否一一对应（多一个、少一个都是 bug）；
- 工具真的能跑通（进程内真实 JSON-RPC，不是直接调函数）；
- 并发调用是否安全（第 62 节要求专科并行执行）；
- 失败时是否返回 `unavailable` 而不是抛异常（第 64 节要求如实告知）。

第 29 节把传输方式做成了配置项，将来会切成 stdio 子进程。所以这里的
断言都走**客户端 API**（`MCPClient.call_tool`）而不是服务端的工具函数，
这样换传输方式时测试不用改。
"""

from __future__ import annotations

import asyncio

import pytest

from app.agents import get_agent, list_agents, list_specialties
from app.mcp import build_server
from app.mcp.schemas import describe_tool_schema
from app.mcp.server import CapabilityQuery
from app.schemas import SpecialistRequest, SpecialistResult, SymptomProfile

CAPABILITY_TOOL = "list_specialties"


def _request(specialty: str, **overrides) -> SpecialistRequest:
    payload = {
        "session_id": "testsession",
        "trace_id": "testtrace",
        "symptom": SymptomProfile(
            body_part="右眼",
            symptoms=["红", "痒"],
            duration="三天",
            raw_text="右眼红痒三天，早上分泌物多",
        ),
        "main_agent_hypothesis": "过敏性结膜炎可能",
        "focus_questions": ["有无视力下降"],
    }
    payload.update(overrides)
    return SpecialistRequest(**payload)


def _wire(specialty: str, **overrides) -> dict:
    """线上参数格式：工具参数**包一层 `payload`**。

    MCP 会把工具函数的参数名当成顶层 key，所以工具签名是
    `handler(payload: SpecialtyToolInput)`，传参就必须是 `{"payload": {...}}`。
    漏掉这一层是这套集成最容易犯的错——服务端返回的是
    「1 validation error for ophthalmology_analysisArguments / payload / Field required」，
    而不是「你少包了一层」，看着像 schema 出了问题。
    """
    return {"payload": _request(specialty, **overrides).model_dump(mode="json")}


# ---------------------------------------------------------------------------
# 注册表与配置的一致性
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_keys_are_unique(self, specialties):
        keys = [spec.key for spec in specialties]
        assert len(keys) == len(set(keys))

    def test_tool_names_are_unique_and_prefixed(self, specialties):
        tools = [spec.mcp_tool for spec in specialties]
        assert len(tools) == len(set(tools))
        assert all(name.startswith("analyze_") for name in tools), (
            "工具名统一前缀是为了让能力发现的结果一眼能看出用途"
        )

    def test_every_specialty_has_domain_and_capabilities(self, specialties):
        for spec in specialties:
            assert spec.name, f"{spec.key} 缺中文名（要展示给用户）"
            assert spec.domain, f"{spec.key} 缺适用场景描述（工具描述要用）"
            assert spec.capabilities, f"{spec.key} 缺能力范围"

    def test_registry_matches_config(self, specialties):
        assert list(get_agent(spec.key).spec for spec in specialties) == list(specialties)

    def test_unknown_key_raises_a_helpful_error(self):
        with pytest.raises(KeyError) as excinfo:
            get_agent("cardiology")
        # 报错要直接告诉人「去哪登记」，否则新增科室的人得先读一遍注册表
        assert "agent_config" in str(excinfo.value)

    def test_describe_exposes_role_and_prompt_versions(self):
        info = get_agent("dermatology").describe()
        assert info["key"] == "specialist.dermatology"
        assert info["role"] == "specialist"
        assert info["prompts"], "第 55 节要求把 Prompt 版本写进 Trace"


# ---------------------------------------------------------------------------
# 工具注册
# ---------------------------------------------------------------------------


class TestServerTools:
    def test_server_registers_one_tool_per_specialty_plus_capability(self, specialties):
        server = build_server()
        # 走 `MCPServer` 自己的注册表，而不是我们代码里的列表——
        # 后者只能证明「我们打算注册」，前者才能证明「真的注册上了」
        registered = set(server._tool_manager._tools)  # noqa: SLF001
        expected = {spec.mcp_tool for spec in specialties} | {CAPABILITY_TOOL}
        assert registered == expected

    def test_tool_descriptions_mention_scope_and_caveat(self, specialties):
        server = build_server()
        tools = server._tool_manager._tools  # noqa: SLF001
        for spec in specialties:
            description = tools[spec.mcp_tool].description or ""
            # 第 27 节要求「清晰的能力描述」；第 26 节要求调用方
            # 不必知道内部实现，所以描述里不能出现模型名或 Prompt id
            assert spec.name in description
            assert "不能替代" in description or "参考" in description
            assert "prompt" not in description.lower()
            assert "qwen" not in description.lower()

    def test_tool_input_schema_is_the_unified_envelope(self):
        """第 19/20 节的统一信封，不是各专科自定义的字段。

        工具传入自定义结构 = Main Agent 要按专科分支构造入参，
        等于把专科知识泄漏到调用方。
        """
        schema = describe_tool_schema()
        assert set(schema) == {"input", "output"}
        properties = schema["input"]["properties"]
        assert "symptom" in properties
        assert "focus_questions" in properties


# ---------------------------------------------------------------------------
# 真实调用（进程内 JSON-RPC）
# ---------------------------------------------------------------------------


class TestToolCalls:
    async def test_specialty_tool_roundtrip(self, mcp_client, specialties):
        spec = specialties[0]
        payload = await mcp_client.call_tool(spec.mcp_tool, _wire(spec.key))
        result = SpecialistResult.model_validate(payload)
        assert result.specialty == spec.key
        assert result.specialty_name == spec.name
        assert result.status == "ok"
        assert result.is_usable

    async def test_missing_payload_wrapper_is_rejected(self, mcp_client, specialties):
        """漏掉 `payload` 这一层必须**报错**，不能静默当成空病例。

        静默接受最坏：专科会拿到一个空症状去分析，返回一段
        「信息不足」的正常结论，而调用方完全不知道参数根本没送达。
        """
        spec = specialties[0]
        with pytest.raises(Exception) as excinfo:  # noqa: B017 - 具体类型由 mcp 库决定
            await mcp_client.call_tool(
                spec.mcp_tool, _request(spec.key).model_dump(mode="json")
            )
        assert "payload" in str(excinfo.value)

    async def test_result_carries_the_disclaimer(self, mcp_client, specialties):
        """专科结果里的免责声明不能是空的（第 39 节）。"""
        spec = specialties[0]
        payload = await mcp_client.call_tool(spec.mcp_tool, _wire(spec.key))
        assert SpecialistResult.model_validate(payload).disclaimer

    async def test_capability_tool_lists_every_specialty(self, mcp_client, specialties):
        payload = await mcp_client.call_tool(
            CAPABILITY_TOOL, {"payload": CapabilityQuery(detail=False).model_dump()}
        )
        keys = {item["key"] for item in payload["specialties"]}
        assert keys == {spec.key for spec in specialties}
        assert payload["count"] == len(specialties)
        # `catalog_text` 与路由节点渲染的是同一份目录（同一个函数），
        # 所以调用方拿到的能力清单与图里路由看到的一定一致
        for spec in specialties:
            assert spec.key in payload["catalog_text"]

    async def test_catalog_is_usable_without_detail(self, mcp_client, specialties):
        """默认不返回 schema 与 agent 自描述：那是给调试用的，体积大一个数量级。"""
        payload = await mcp_client.call_tool(
            CAPABILITY_TOOL, {"payload": CapabilityQuery().model_dump()}
        )
        assert "schema" not in payload
        assert "agents" not in payload

    async def test_capability_tool_detail_mode(self, mcp_client):
        """第 27 节：调用方要能在运行时问「这个能力收什么、返回什么」。

        有了它，Main Agent 就不必把专科清单和入参形状硬编码進自己的
        Prompt——新增科室时这里自动跟上。
        """
        payload = await mcp_client.call_tool(
            CAPABILITY_TOOL, {"payload": CapabilityQuery(detail=True).model_dump()}
        )
        assert payload["schema"]["input"]["properties"]
        assert payload["schema"]["output"]["properties"]

    async def test_unknown_tool_raises(self, mcp_client):
        with pytest.raises(Exception):  # noqa: B017 - 具体类型由 mcp 库决定
            await mcp_client.call_tool("analyze_cardiology", {"symptom": {}})

    async def test_client_reports_the_same_tool_set(self, mcp_client, specialties):
        """客户端通过 `tools/list` 看到的，必须与注册表一致。

        这段是真正跨进程边界的部分：服务端注册对了但客户端 list 出来不对，
        只可能出在协议实现上。
        """
        expected = {spec.mcp_tool for spec in specialties} | {CAPABILITY_TOOL}
        assert set(mcp_client.tool_names()) == expected

    async def test_concurrent_calls_are_safe(self, mcp_client, specialties):
        """第 62 节要求专科并行执行——同一会话上并发调用必须各自拿到正确结果。

        这是真的会踩的坑：`ClientSession` 复用同一条读写流，
        实现不当会让并发调用互相串味（A 拿到 B 的结果）。
        断言内容而不只是断言「没报错」，才测得出串味。
        """
        results = await asyncio.gather(
            *[mcp_client.call_tool(spec.mcp_tool, _wire(spec.key)) for spec in specialties]
        )
        parsed = [SpecialistResult.model_validate(item) for item in results]
        assert [item.specialty for item in parsed] == [spec.key for spec in specialties]


# ---------------------------------------------------------------------------
# 适配器（第 63、64 节：失败处理）
# ---------------------------------------------------------------------------


class TestAdapter:
    async def test_call_returns_a_result_object(self, mcp_client):
        from app.mcp import get_adapter

        spec = list_specialties()[0]
        result = await get_adapter().call(spec, _request(spec.key))
        assert isinstance(result, SpecialistResult)
        assert result.specialty == spec.key

    async def test_call_many_returns_a_dict_keyed_by_specialty(self, mcp_client, specialties):
        from app.mcp import get_adapter

        results = await get_adapter().call_many(specialties, _request(""))
        assert set(results) == {spec.key for spec in specialties}
        assert all(item.status == "ok" for item in results.values())

    async def test_call_many_with_no_specialties_is_empty(self, mcp_client):
        from app.mcp import get_adapter

        assert await get_adapter().call_many([], _request("")) == {}

    async def test_parallel_and_serial_agree(self, mcp_client, specialties):
        """第 62 节的并发执行不能改变结果，只能改变耗时。

        串行分支保留下来是给人排查问题用的（日志好读），
        两条路径给出不同结果的话，排查出来的现象就不是真实现象。
        """
        from app.mcp import get_adapter

        adapter = get_adapter()
        parallel = await adapter.call_many(specialties, _request(""), parallel=True)
        serial = await adapter.call_many(specialties, _request(""), parallel=False)
        assert set(parallel) == set(serial)
        for key in parallel:
            assert parallel[key].specialty == serial[key].specialty
            assert parallel[key].status == serial[key].status

    async def test_failure_returns_unavailable_and_never_fabricates(
        self, mcp_client, monkeypatch
    ):
        """第 64 节：专科失败要如实标记，**绝不能**给出一个看起来正常的假结论。

        适配器**不抛异常**而是返回 `unavailable` 结果，这是刻意的：
        调用方是并行的图节点，抛异常会把其他专科已经拿到的结果一起丢掉。
        """
        from app.agents.specialist import SpecialistAgent
        from app.mcp import get_adapter

        calls: list[str] = []

        async def _boom(self, request):  # noqa: ANN001, ANN202
            calls.append(self.spec.key)
            raise RuntimeError("模拟专科服务不可用")

        monkeypatch.setattr(SpecialistAgent, "analyze", _boom)

        spec = list_specialties()[0]
        result = await get_adapter().call(spec, _request(spec.key))

        assert result.status == "unavailable"
        assert result.is_usable is False
        # 第 63 节要求失败后重试一次，所以这里应当是 1 + retries 次
        from app.config import settings

        assert len(calls) == settings.agent_specialist_retries + 1

        # 失败行同样要带身份信息（见 test_failed_specialty_still_reports_...）。
        # 这条走的是**路径②**：工具根本没跑起来，`_to_result` 没参与，
        # 身份只能由适配器自己补。
        assert result.model
        assert result.prompt_id == spec.prompt_id
        assert result.prompt_version

    async def test_failed_specialty_still_reports_model_and_prompt_version(
        self, mcp_client, monkeypatch
    ):
        """失败行也要能回答「它当时跑在哪个模型、哪一版 Prompt 上」。

        `analyses` 表里一行 `status=unavailable` 如果 `model` 与
        `prompt_version` 都是空的，事后排查就只剩一句「皮肤科失败了」——
        而「换了模型之后这个专科开始失败」「Prompt 改过之后解析不出结果」
        恰恰是最常见的两种故障来源。

        这里走的是**路径①**（最常见的现实故障）：模型欠费/限流/超时，
        `SpecialistAgent.analyze()` 自己捕获后返回占位结果，工具**成功**返回，
        所以适配器的 `except` 分支永远不会执行——身份信息必须在
        `_to_result` 里补，补在 except 里等于没补。
        """
        from app.mcp import get_adapter
        from app.models import ModelError, ModelGateway

        async def _boom(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            raise ModelError("模拟模型欠费")

        monkeypatch.setattr(ModelGateway, "acomplete_model", _boom)

        spec = list_specialties()[0]
        result = await get_adapter().call(spec, _request(spec.key))

        assert result.status == "unavailable"
        # 断言「非空」而非具体值：mock 与真实 provider 的模型名不同，
        # 钉死具体值会让这条测试在切 provider 时误报。
        assert result.model, "失败行必须记录当时用的模型"
        assert result.prompt_id == spec.prompt_id
        assert result.prompt_version, "失败行必须记录当时用的 Prompt 版本"

    async def test_unavailable_result_has_no_fabricated_content(self, mcp_client, monkeypatch):
        """不可用 ≠ 一个空的「正常结论」。

        必须同时满足三件事：结论类字段全空、有说明缺口的 `uncertainties`、
        保留技术细节供排查。少任何一条，融合节点就分不清
        「这个专科看过了没问题」和「这个专科没看成」。
        """
        from app.agents.specialist import SpecialistAgent
        from app.mcp import get_adapter

        async def _boom(self, request):  # noqa: ANN001, ANN202
            raise RuntimeError("模拟专科服务不可用")

        monkeypatch.setattr(SpecialistAgent, "analyze", _boom)

        spec = list_specialties()[0]
        result = await get_adapter().call(spec, _request(spec.key))

        assert result.possible_directions == []
        assert result.suggested_exams == []
        assert result.supporting_symptoms == []
        assert result.uncertainties, "必须告诉用户这部分意见缺失"
        assert result.error, "必须保留技术细节供排查"
        assert "模拟专科服务不可用" not in "".join(result.uncertainties), (
            "面向用户的措辞里不能出现内部错误细节"
        )

    async def test_one_failure_does_not_sink_the_others(self, mcp_client, specialties):
        """部分失败不影响其余（第 62、64 节的交叉要求）。"""
        from app.agents.specialist import SpecialistAgent
        from app.mcp import get_adapter

        broken = specialties[0].key
        original = SpecialistAgent.analyze

        async def _selective(self, request):  # noqa: ANN001, ANN202
            if self.spec.key == broken:
                raise RuntimeError("模拟专科服务不可用")
            return await original(self, request)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SpecialistAgent, "analyze", _selective)
            results = await get_adapter().call_many(specialties, _request(""))

        assert results[broken].status == "unavailable"
        assert all(
            item.status == "ok" for key, item in results.items() if key != broken
        )

    def test_spec_of_each_registered_agent_matches(self, specialties):
        for spec in specialties:
            assert get_agent(spec.key).spec is spec


class TestAgentResults:
    """专科 Agent 的输出契约（第 20 节）。"""

    async def test_analyze_returns_structured_result(self, mcp_client):
        agent = list_agents()[0]
        result = await agent.analyze(_request(agent.spec.key))
        assert isinstance(result, SpecialistResult)
        assert 0 <= result.urgency <= 4 or result.urgency == 0
        assert result.prompt_id, "第 55 节要求记录本次使用的 Prompt 版本"
        assert result.prompt_version

    async def test_analyze_never_raises_on_model_failure(self, mcp_client, monkeypatch):
        """`analyze()` 的契约是**永远返回一个 SpecialistResult**。

        主 Agent 靠 `status` 判断能否采用，所以失败必须表达为
        `unavailable` 结果；抛异常会让一次专科失败升级成整轮问诊失败。

        ⚠ 补丁必须打在 `ModelGateway.acomplete_model` 上。曾经这里打的是
        `SpecialistAgent._complete`（`raising=False`）—— 那个方法只存在于
        `MainAgent` 上，`SpecialistAgent` 根本没有，patch 等于给本类新挂了一个
        没人读的属性。于是测试一路走成功分支，末尾 `if status == "unavailable"`
        的守卫又把仅有的三条断言全部跳过：**测试通过，零断言执行**。
        这种空转测试比没有测试更糟——它看起来覆盖了失败路径。
        """
        from app.models import ModelError, ModelGateway

        async def _boom(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            raise ModelError("模拟模型不可用")

        monkeypatch.setattr(ModelGateway, "acomplete_model", _boom)

        agent = list_agents()[0]
        result = await agent.analyze(_request(agent.spec.key))

        assert isinstance(result, SpecialistResult)
        # 不留 `in {"ok", "unavailable"}` 这种二选一：模型必然报错，
        # 除了 unavailable 之外的任何结果都是 bug，不能让它悄悄通过。
        assert result.status == "unavailable"
        assert not result.is_usable
        assert result.possible_directions == [], "不可用时不能有编造的结论"
        assert result.suggested_exams == []
        assert result.uncertainties, "必须告诉用户这部分意见缺失"
