"""本地服务调用（llama-server:8080 / ollama:11434）不得经过系统代理。

## 这条用例守的是什么

2026-10-01 线上现象：所有模型节点连续 3 次报 `502 Bad Gateway`，重试全败、
整条链路退回兜底。看起来像"模型服务坏了"，实际上**模型服务根本没启动**。
错误信息之所以变成看不懂的 502，是因为 httpx 默认 `trust_env=True`：

    AsyncOpenAI 不传 http_client
      -> 自建 httpx.AsyncClient(trust_env=True)
      -> 读取 Windows 注册表里的系统代理（本机 127.0.0.1:7897, Clash Verge/mihomo）
      -> httpx **不做 localhost 豁免**，127.0.0.1:8080 也被挂到代理上
      -> 代理连不上本地端口，回 502 Bad Gateway

实测对照（服务已停时）：

    直连 127.0.0.1:8080    -> 连接失败（000）
    经代理 127.0.0.1:8080  -> 502   ← 与 app.log 里那行逐字一致

也就是说：**代理把"服务没起来"伪装成了"服务返回 502"**，
把排查方向从"端口在不在听"带偏到"是不是模型/提示词的问题"。

## 两条腿都要守

- 模型腿走 `httpx`（openai SDK）——**确实会被劫持**，必须显式 `trust_env=False`
- 嵌入腿走 `urllib`（ollama `/v1/embeddings`）——urllib 多一层 `proxy_bypass()`，
  本机注册表 `ProxyOverride` 恰好含 `127.*` 所以一直是通的，但这是隐式依赖；
  且 RAG 失败是**静默降级**，必须显式写成"不走代理"

每个正向用例都配了一条反向对照，证明那个风险真实存在、断言不是空转。
"""

from __future__ import annotations

import urllib.request

import httpx2

from app.config import ModelRoleSettings
from app.models.base import ModelRole
from app.models.providers import OpenAICompatModel
from app.rag.embedder import _direct_opener

PROXY = "http://127.0.0.1:7897"


def _role_settings() -> ModelRoleSettings:
    """与生产 llamacpp 模式同形的一份角色配置（只用于构造客户端，不发起请求）。"""
    return ModelRoleSettings(
        name="main",
        model="qwen25vl-sft:7b",
        base_url="http://127.0.0.1:8080/v1",
        api_key="sk-local",
        timeout=120.0,
        temperature=0.0,
        max_retries=0,
    )


def _install_proxy(monkeypatch) -> None:
    """把系统代理灌进环境变量（大小写都写，覆盖 urllib 与 httpx 两种读法）。"""
    for key in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(key, PROXY)


class TestModelClientIgnoresSystemProxy:
    """模型腿：`OpenAICompatModel` 的 http 客户端不能带任何代理挂载。

    这里的 client 必须是 **SDK 同族**（openai 3.x 内部用 `httpx2`）：
    用另一个 httpx 版本虽然也能跑通，但请求日志会落到被降级到 WARNING 的
    `httpx` logger 上，等于把「每个模型请求的状态码」从日志里抹掉。
    """

    def test_default_client_would_be_hijacked(self, monkeypatch):
        """反向对照：SDK 默认那族的客户端确实会把请求挂到代理上。

        这条是**缺陷的原始形态**：不装它，下面的 `trust_env=False` 就成了一句
        无法被证伪的自我声明。
        """
        _install_proxy(monkeypatch)
        default_client = httpx2.AsyncClient()
        assert dict(default_client._mounts), "默认 httpx2 客户端本应挂上代理"

    def test_our_model_client_has_no_proxy_mounts(self, monkeypatch):
        """正向：我们的客户端不读环境代理，mounts 为空 ⇒ 127.0.0.1 一定直连。"""
        _install_proxy(monkeypatch)
        model = OpenAICompatModel(ModelRole.MAIN, _role_settings())

        client = model._http_client
        assert client.trust_env is False
        assert dict(client._mounts) == {}

    def test_client_is_same_family_as_sdk(self, monkeypatch):
        """正向：client 属于 SDK 同族，请求日志才会落到 `httpx2` logger 上。"""
        _install_proxy(monkeypatch)
        model = OpenAICompatModel(ModelRole.MAIN, _role_settings())
        assert isinstance(model._http_client, httpx2.AsyncClient)

    def test_timeout_still_reaches_transport(self, monkeypatch):
        """关掉代理不能顺手把超时也丢了（超时是 ModelTimeoutError 判定的前提）。"""
        _install_proxy(monkeypatch)
        model = OpenAICompatModel(ModelRole.MAIN, _role_settings())
        timeout = model._http_client.timeout
        assert float(timeout.read) == 120.0
        assert float(timeout.connect) == 120.0


class TestEmbedderIgnoresSystemProxy:
    """嵌入腿：ollama 的 `/v1/embeddings` 必须直连。

    这两条断言为什么这么写：
    `ProxyHandler` 只定义 `proxy_open`，而 `OpenerDirector.add_handler()`
    对 `proxy_open` 是**跳过**的（源码里的 `["redirect_request", "do_open",
    "proxy_open"]` 列表），所以它**不会**出现在 `opener.handlers` 里——
    "遍历 handlers 找 ProxyHandler"是永远为空的假断言。
    因此改为直接检查我们传给 `build_opener()` 的那个 handler 本身。
    """

    def test_urllib_would_read_proxy_without_clearing_it(self, monkeypatch):
        """反向对照：不显式清空时，urllib 构造出的 ProxyHandler 会带上代理。"""
        _install_proxy(monkeypatch)
        assert urllib.request.ProxyHandler().proxies, "ProxyHandler 本应读到环境代理"

    def test_direct_opener_passes_an_empty_proxy_handler(self, monkeypatch):
        """正向：我们只传一个映射表为空的 ProxyHandler ⇒ 该 opener 不走代理。"""
        _install_proxy(monkeypatch)
        captured: list = []

        def spy(*handlers):
            captured.extend(handlers)
            return urllib.request.OpenerDirector()

        monkeypatch.setattr(urllib.request, "build_opener", spy)
        _direct_opener()

        handlers = [
            h for h in captured if isinstance(h, urllib.request.ProxyHandler)
        ]
        assert handlers, "必须显式传入 ProxyHandler（否则 urllib 会自己补一个带代理的）"
        assert handlers[0].proxies == {}
