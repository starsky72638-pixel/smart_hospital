"""pytest 公共夹具。

三件事，按重要性排序：

1. **强制 mock 模型**（除非显式要求真模型）。单元测试绝不能因为
   `.env` 里恰好填了 `MODEL_PROVIDER=qwen` 就去打真实 API：那会让
   「跑不跑得过」取决于网络、余额和对方限流，而任何人遇到红叉的第一反应
   都是怀疑自己改坏了代码。
2. **启动进程内 MCP 会话**。专科 Agent 是通过 MCP 调用的，不启动会话
   所有专科调用都会失败——而且是「测试失败」而不是「测试跳过」，看着像真 bug。
3. **摆好 MySQL 的姿势**：不连。本目录的测试全部走内存，只有被明确标记
   `@pytest.mark.slow` 的用例才碰数据库。
"""

from __future__ import annotations

import os

# ⚠ 必须在任何 `app.*` 导入之前设置。
#
# `app/config/__init__.py` 在**导入时**就读环境变量构造 `settings`，
# 之后再改 os.environ 已经晚了——那只会得到一个仍然指向 DashScope 的
# 配置对象，然后测试开始真的发包。
# 想跑真实模型：`SH_TEST_REAL_MODEL=1 pytest -m slow`
if not os.getenv("SH_TEST_REAL_MODEL"):
    os.environ["MODEL_PROVIDER"] = "mock"

# 测试不写库。即使某个用例意外走到落库分支，也应该在这里就断掉，
# 而不是往开发库里塞脏数据——开发库里的数据往往是要拿来人工核对的。
os.environ.setdefault("SH_TESTING", "1")

import pytest  # noqa: E402
from langgraph.graph.state import CompiledStateGraph  # noqa: E402

from app.config.agent_config import SPECIALTIES  # noqa: E402
from app.graph.state import MedicalState, initial_state  # noqa: E402

# ---------------------------------------------------------------------------
# 会话级：MCP 客户端
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
async def mcp_client():
    """启动一次的进程内 MCP 客户端，整轮测试共用。

    会话级而不是函数级：`MCPClient.start()` 要建立 anyio 内存流双向管道
    并跑一个服务端 task，每次重建都是纯粹的浪费，而且会掩盖
    「同一会话上并发 `call_tool` 是否安全」这个第 62 节关心的问题
    ——并发恰恰需要**同一个**会话才测得出来。
    """
    from app.mcp import get_mcp_client

    client = get_mcp_client()
    await client.start()
    try:
        yield client
    finally:
        await client.stop()


@pytest.fixture(scope="session")
def specialties():
    """专科注册表的全部条目（第 50 节）。"""
    return SPECIALTIES


# ---------------------------------------------------------------------------
# 函数级：主图
# ---------------------------------------------------------------------------


@pytest.fixture
async def graph(mcp_client) -> CompiledStateGraph:
    """编译好的主图。

    依赖 `mcp_client` 是为了保证顺序：图里的 `dispatch` 会把专科调用
    派给 MCP 适配器，会话没起来的话失败点在很深的调用栈里。
    """
    from app.graph.workflow import get_graph

    return get_graph()


@pytest.fixture
def make_state():
    """构造初始状态的小工厂，避免每个用例都写一长串关键字参数。

    默认给一段**信息完整**的文字：部位（右眼）、症状（红痒）、时长（三四天）
    都有，于是 `routing.should_ask_followup()` 为假、图直接进专科分派。
    想测追问分支就显式传 `user_text=""` 或只给部位。
    """

    def _make(
        user_text: str = "右眼红痒三四天，早上分泌物多",
        *,
        session_id: str = "testsession0000000000000000000001",
        round_index: int = 1,
        **kwargs,
    ) -> MedicalState:
        return initial_state(
            session_id=session_id,
            user_id="testuser00000000000000000000000001",
            user_nickname="测试用户",
            trace_id="testtrace00000000000000000000001",
            user_text=user_text,
            round_index=round_index,
            **kwargs,
        )

    return _make


@pytest.fixture
def fake_routing(monkeypatch):
    """把主 Agent 的路由结论换成指定的一组专科（第 16 节）。

    打的是**类方法**而不是实例属性：`graph/nodes.py::get_main_agent()`
    是个懒加载单例，实例在哪一刻被构造出来对测试来说是不可见的，
    改实例属性很容易改在一个没人用的对象上。

    这是本目录里最有价值的一个夹具——见 `test_graph.py` 里对
    「路由只选中一个子集」的断言：那个场景在 mock 默认行为下**跑不到**
    （mock 永远返回全部四个专科，正好掩盖问题）。
    """
    from app.agents.main_agent import MainAgent
    from app.schemas.agent_io import RoutingDecision

    def _install(
        keys: list[str],
        *,
        reasons: dict[str, str] | None = None,
        unmatched_reason: str = "",
    ):
        async def _route(self, **kwargs):  # noqa: ANN001, ANN202
            return RoutingDecision(
                specialties=list(keys),
                reasons=reasons or {key: "测试注入" for key in keys},
                unmatched_reason=unmatched_reason,
            )

        monkeypatch.setattr(MainAgent, "route", _route)

    return _install
