"""向量化（embedding）接口。

职责边界：只负责「文本 → 向量」。不碰存储、不碰检索、不碰医学知识。

为什么抽象成接口
----------------
RAG 的「准」主要取决于 embedding 模型。为了让换模型**不改任何建库/检索代码**，
这里定义 `BaseEmbedder` 抽象基类，由 `get_embedder()` 按 `config.embedder` 返回
具体实现：

    - `mock`    → MockEmbedder（默认，无外部依赖，先跑通全流程）
    - `bge-m3`  → BgeM3Embedder（BAAI/bge-m3 真实语义向量，1024 维）

MockEmbedder 的诚实说明
-----------------------
它用一个确定性的字符串哈希把文本映射成固定维度向量，**不具备任何语义理解**。
它的作用是让「建库 → 检索 → 注入」这条链路在没有真实模型时也能跑通、能单测。
检索质量（准不准）不能以它为准——切到 bge-m3 后才是真实效果。
"""

from __future__ import annotations

import hashlib
import math
import urllib.request
from abc import ABC, abstractmethod

from app.rag.config import config


def _direct_opener() -> urllib.request.OpenerDirector:
    """返回一个**不使用任何代理**的 opener（本地 ollama 必须直连）。

    urllib 比 httpx 多一层 `proxy_bypass()`（Windows 下按注册表 `ProxyOverride`
    判断），本机恰好把 `127.*` 列进了 bypass，所以嵌入调用一直没出问题。
    但那是**隐式依赖**：代理软件重置 bypass 列表、或换台机器，嵌入就会走代理并失败，
    而 RAG 失败是**静默降级**（检索证据变空、路由行为跟着变），最难查。
    所以这里把「不走代理」写死成显式行为。
    """
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


class BaseEmbedder(ABC):
    """文本向量化的统一接口。"""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """把一批文本转成向量，返回与输入等长的向量列表。

        Args:
            texts: 待向量化的文本列表。

        Returns:
            `len(texts)` 个向量，每个向量是 `list[float]`。
        """


class MockEmbedder(BaseEmbedder):
    """确定性哈希向量（无外部依赖，仅用于跑通链路与单测）。

    用字符 bigram 的 MD5 哈希散到固定维度，再做 L2 归一化。
    同一条文本永远得到同一个向量（可复现），但不具备语义相似度——
    检索时「相似文本」不会因此更接近，这是它的已知局限。
    """

    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim or config.mock_embed_dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        # 字符 bigram 让「相邻字符组合」落进不同维度，避免纯单词哈希过于稀疏
        s = (text or "").lower()
        tokens = [s[i : i + 2] for i in range(max(len(s) - 1, 1))]
        if not s:
            tokens = [""]
        for tok in tokens:
            digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
            idx = int(digest[:8], 16) % self.dim
            vec[idx] += 1.0
        # L2 归一化，让点积可近似当作余弦相似度
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


class BgeM3Embedder(BaseEmbedder):
    """真实中文/多语 embedding（BAAI/bge-m3，dense 向量，1024 维）。

    走 **ollama 的 OpenAI 兼容 embeddings 端点**（`/v1/embeddings`）取向量，
    而不是本地加载 HF 权重——好处：模型权重由 ollama 统一托管（随
    OLLAMA_MODELS 落盘，如 E:\\hospital_modles），用户 `ollama pull bge-m3`
    即可，无需安装 torch / sentence-transformers，也不占显存（bge-m3
    是 0.5B 级小模型，ollama 里 CPU/GPU 均可跑）。

    使用前提：`ollama pull bge-m3`（pull 完 `ollama list` 应能看到）。
    """

    #: bge-m3 dense 向量维度（ollama 返回后校验）。
    DIM = 1024

    def __init__(self) -> None:
        self._base = config.embedder_base_url.rstrip("/")
        self._model = config.embedder_model

    def _request(self, texts: list[str]) -> list[list[float]]:
        """调 ollama `/v1/embeddings`，返回与 texts 等长的向量列表。"""
        import json

        payload = json.dumps({"model": self._model, "input": texts}).encode(
            "utf-8"
        )
        req = urllib.request.Request(
            f"{self._base}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # 显式声明「不走代理」——见 `_direct_opener()` 的说明。
        opener = _direct_opener()
        with opener.open(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        data = body.get("data") or []
        if len(data) != len(texts):
            raise RuntimeError(
                f"ollama embeddings 返回数量不匹配：期望 {len(texts)}，实际 {len(data)}"
            )
        return [item["embedding"] for item in data]

    @staticmethod
    def _normalize(vec: list[float]) -> list[float]:
        """L2 归一化：让点积=余弦，与 Milvus COSINE / InMemoryStore 语义一致。"""
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        # ollama 原生支持批量 input；单条请求反而更慢，这里整批一次取回
        vectors = self._request(texts)
        first = vectors[0] if vectors else []
        if len(first) != self.DIM:
            raise RuntimeError(
                f"bge-m3 输出维度异常：期望 {self.DIM}，实际 {len(first)}。"
                "若维度确有变化，需清空 Milvus 对应 collection 重建。"
            )
        return [self._normalize(vec) for vec in vectors]


def get_embedder() -> BaseEmbedder:
    """按配置返回 embedder 实例（进程内单例）。"""
    if config.embedder == "bge-m3":
        return BgeM3Embedder()
    return MockEmbedder()


__all__ = ["BaseEmbedder", "BgeM3Embedder", "MockEmbedder", "get_embedder"]
