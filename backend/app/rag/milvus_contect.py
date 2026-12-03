"""向量存储层（对接知识库的存储与检索）。

职责边界：只负责「向量存哪、怎么按专科查」。不负责「文本怎么变成向量」
（那是 embedder 的事），也不负责「检索结果怎么拼进 Prompt」（那是 retriever 的事）。

为什么拆成协议 + 两个实现
-------------------------
存储后端是 RAG 里最容易「被替换」的一环。这里定义 `VectorStore` 协议，
由 `get_store()` 按 `config.store` 返回实现：

    - `memory` → InMemoryStore（默认，纯 Python，无外部依赖）
    - `milvus` → MilvusStore（真实向量库，装 pymilvus 后启用）

与 Milvus 的对应关系
--------------------
`InMemoryStore` 就是 Milvus 的「同接口替身」：Milvus 用 ANN 索引把
「几万条里找最像的 k 条」压到毫秒级，InMemoryStore 则暴力算相似度——
数据量大时慢，但接口一模一样，装上 Milvus 后把 `RAG_STORE` 切过去即可。
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod

from app.logging_config import get_logger
from app.rag.config import collection_specialties, config
from app.rag.schema import KnowledgeUnit

logger = get_logger(__name__)

#: `list_units` 单次查询上限。语料增长越过该值会被静默截断，故命中即告警。
_LIST_LIMIT = 16384


def _cosine(a: list[float], b: list[float]) -> float:
    """余弦相似度。向量已在 embedder 侧 L2 归一化，点积即余弦。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class VectorStore(ABC):
    """向量存储的统一接口。"""

    @abstractmethod
    def upsert(self, unit: KnowledgeUnit, vector: list[float]) -> None:
        """写入（或按 doc_id 覆盖）一条知识及其向量。"""

    @abstractmethod
    def search(
        self, vector: list[float], specialty: str, top_k: int
    ) -> list[tuple[KnowledgeUnit, float]]:
        """在指定专科内检索最相似的前 top_k 条，返回 (单元, 相似度)。"""

    @abstractmethod
    def count(self, specialty: str | None = None) -> int:
        """统计条目数；specialty 为 None 时返回全部。"""

    @abstractmethod
    def list_units(self, specialty: str) -> list[KnowledgeUnit]:
        """列出指定专科的全部知识单元（供 BM25 关键词通道建索引用）。"""


class InMemoryStore(VectorStore):
    """内存向量库（默认实现，暴力余弦相似度）。

    适合开发期与单测。数据不落盘——进程重启即清空，所以每次启动后若要
    检索，需要先跑一次 indexer 建库（或用 `load_seed()` 从种子文件加载）。
    """

    def __init__(self) -> None:
        # doc_id -> (unit, vector)。用 dict 天然实现「按 doc_id 覆盖」。
        self._data: dict[str, tuple[KnowledgeUnit, list[float]]] = {}

    def upsert(self, unit: KnowledgeUnit, vector: list[float]) -> None:
        self._data[unit.doc_id] = (unit, vector)

    def search(
        self, vector: list[float], specialty: str, top_k: int
    ) -> list[tuple[KnowledgeUnit, float]]:
        # `specialty` 可能是合并视图（ent_eye → ent + ophthalmology）：
        # 先展开成底层物理专科，再统一排序取 top_k（与 MilvusStore 同语义）。
        wanted = set(collection_specialties(specialty)) if specialty else set()
        scored: list[tuple[float, KnowledgeUnit]] = []
        for unit, vec in self._data.values():
            if wanted and unit.specialty not in wanted:
                continue
            scored.append((_cosine(vector, vec), unit))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [(unit, score) for score, unit in scored[:top_k]]

    def count(self, specialty: str | None = None) -> int:
        if specialty is None:
            return len(self._data)
        wanted = set(collection_specialties(specialty))
        return sum(1 for unit, _ in self._data.values() if unit.specialty in wanted)

    def list_units(self, specialty: str) -> list[KnowledgeUnit]:
        wanted = set(collection_specialties(specialty))
        return [
            unit for unit, _ in self._data.values() if unit.specialty in wanted
        ]


class MilvusStore(VectorStore):
    """真实 Milvus 向量库（pymilvus 3.x 的 MilvusClient API）。

    连接 `RAG_MILVUS_HOST:RAG_MILVUS_PORT`（默认 127.0.0.1:19530，对应
    Docker 里的 milvus standalone 容器）。每个专科一个 collection，
    名字带 `rag_` 前缀，避免与同一 Milvus 实例上的其他业务 collection 撞名。

    collection 惰性创建：第一次 upsert 时按写入向量的实际维度建表，因此
    从 mock（256 维）切到 bge-m3（1024 维）时无需手动清理——检测到已有
    collection 维度不匹配会自动 drop 重建（知识数据来自 knowledge.json，
    重跑 indexer 即可重灌）。

    索引用 FLAT（精确检索，无召回率损失）：当前知识库仅几十~几千条，
    FLAT 毫秒级足够；将来上万条再换 IVF/HNSW，只改这一处 index_type。
    """

    #: collection 名前缀。
    PREFIX = "rag_"

    #: 检索/列出时带回的字段（重建 KnowledgeUnit 所需的全部信息）。
    _FIELDS = ("specialty", "doc_id", "title", "content", "keywords", "source")

    def __init__(self) -> None:
        from pymilvus import MilvusClient

        uri = f"http://{config.milvus_host}:{config.milvus_port}"
        self._client = MilvusClient(uri=uri)

    # ---------- 内部工具 ----------

    def _name(self, specialty: str) -> str:
        return f"{self.PREFIX}{specialty}"

    def _ensure_loaded(self, name: str) -> None:
        """搜索/查询前确保 collection 已 load 完成再返回。

        Milvus 的 `load_collection` 是异步的：调用返回不代表加载完成，
        紧跟的 search 撞上「加载中」会静默返回空结果。所以这里轮询
        load 状态直到 Loaded（带超时），失败不阻断后续尝试——错误交给
        调用方（retriever 侧会静默降级）。
        """
        try:
            self._client.load_collection(name)
            for _ in range(60):  # 最多等 30 秒
                state = self._client.get_load_state(name)
                if "Loaded" in str(state):
                    return
                time.sleep(0.5)
        except Exception:  # noqa: BLE001 - load 失败不阻断后续尝试
            pass

    def _ensure_collection(self, name: str, dim: int) -> None:
        """确保 collection 存在且向量维度匹配；维度不匹配则 drop 重建。"""
        from pymilvus import DataType

        if self._client.has_collection(name):
            old_dim = 0
            desc = self._client.describe_collection(name)
            for fld in desc.get("fields", []):
                if fld.get("name") == "vector":
                    old_dim = int((fld.get("params") or {}).get("dim", 0))
            if old_dim == dim:
                return
            self._client.drop_collection(name)  # 换 embedder 后维度变了，重建

        schema = self._client.create_schema(
            auto_id=False, enable_dynamic_field=False
        )
        schema.add_field(
            field_name="doc_id", datatype=DataType.VARCHAR,
            is_primary=True, max_length=256,
        )
        schema.add_field(
            field_name="specialty", datatype=DataType.VARCHAR, max_length=64
        )
        schema.add_field(
            field_name="title", datatype=DataType.VARCHAR, max_length=512
        )
        schema.add_field(
            field_name="content", datatype=DataType.VARCHAR, max_length=65535
        )
        schema.add_field(
            field_name="keywords", datatype=DataType.VARCHAR, max_length=4096
        )
        schema.add_field(
            field_name="source", datatype=DataType.VARCHAR, max_length=512
        )
        schema.add_field(
            field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dim
        )

        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="vector", index_type="FLAT", metric_type="COSINE"
        )

        self._client.create_collection(
            collection_name=name, schema=schema, index_params=index_params
        )

    @staticmethod
    def _clip(text: str, limit: int) -> str:
        """按 UTF-8 字节截断到 Milvus VARCHAR 上限。

        Milvus 的 VARCHAR `max_length` 实际按 **UTF-8 字节** 校验，而
        Python 切片按字符（code point）截断——中文 1 字符 = 3 字节，字符
        截断会放行超长中文（如 2339 字符的 keywords = 4741 字节 > 4096）。
        故这里先按字节判断，超限时按字节截断后再解码（丢弃末尾被切断的
        半个字符），保证写入长度一定不超限。
        """
        t = text or ""
        if len(t.encode("utf-8")) <= limit:
            return t
        return t.encode("utf-8")[:limit].decode("utf-8", errors="ignore")

    def _row(self, unit: KnowledgeUnit, vector: list[float]) -> dict:
        return {
            "doc_id": self._clip(unit.doc_id, 256),
            "specialty": self._clip(unit.specialty, 64),
            "title": self._clip(unit.title, 512),
            "content": self._clip(unit.content, 65535),
            "keywords": self._clip(" ".join(unit.keywords), 4096),
            "source": self._clip(unit.source, 512),
            "vector": vector,
        }

    @staticmethod
    def _unit(entity: dict) -> KnowledgeUnit:
        """从 Milvus 返回的 entity 字典重建 KnowledgeUnit（宽容缺字段）。"""
        raw_keywords = entity.get("keywords") or ""
        return KnowledgeUnit(
            specialty=str(entity.get("specialty", "")),
            doc_id=str(entity.get("doc_id", "")),
            title=str(entity.get("title", "")),
            content=str(entity.get("content", "")),
            keywords=tuple(raw_keywords.split()) if raw_keywords else (),
            source=str(entity.get("source", "")),
        )

    # ---------- VectorStore 接口 ----------

    def upsert(self, unit: KnowledgeUnit, vector: list[float]) -> None:
        name = self._name(unit.specialty)
        self._ensure_collection(name, len(vector))
        self._client.upsert(collection_name=name, data=[self._row(unit, vector)])

    def _search_one(
        self, vector: list[float], specialty: str, top_k: int
    ) -> list[tuple[KnowledgeUnit, float]]:
        """单库检索（`specialty` 必须是**物理**专科名，即 collection 后缀）。"""
        name = self._name(specialty)
        if not self._client.has_collection(name):
            return []
        self._ensure_loaded(name)
        results = self._client.search(
            collection_name=name,
            data=[vector],
            limit=top_k,
            output_fields=list(self._FIELDS),
        )
        hits: list[tuple[KnowledgeUnit, float]] = []
        for row in (results[0] if results else []):
            entity = row.get("entity") or {}
            hits.append((self._unit(entity), float(row.get("distance", 0.0))))
        return hits

    def search(
        self, vector: list[float], specialty: str, top_k: int
    ) -> list[tuple[KnowledgeUnit, float]]:
        """检索。`specialty` 可以是**合并视图**（`ent_eye` → ent + ophthalmology）。

        合并视图的语义是「这两库的并集」：各库各取 top_k，再按分数统一排序取
        top_k。在 FLAT（精确检索）+ L2 归一化余弦的前提下这是**精确解**而非近似
        ——并集的第 k 名必然落在「两库各自前 k 名」之内，所以不会漏掉候选。
        两个库的分数同量纲（同一 embedder），可以直接比较。
        """
        targets = collection_specialties(specialty)
        if len(targets) == 1:
            return self._search_one(vector, targets[0], top_k)
        merged: list[tuple[KnowledgeUnit, float]] = []
        for physical in targets:
            merged.extend(self._search_one(vector, physical, top_k))
        merged.sort(key=lambda item: item[1], reverse=True)
        return merged[:top_k]

    def count(self, specialty: str | None = None) -> int:
        if specialty:
            names = [self._name(s) for s in collection_specialties(specialty)]
        else:
            names = [self._name(s) for s in config.collections]
        total = 0
        for name in names:
            if not self._client.has_collection(name):
                continue
            rows = self._client.query(
                collection_name=name,
                filter='doc_id != ""',
                output_fields=["doc_id"],
                limit=16384,
            )
            total += len(rows)
        return total

    def _list_units_one(self, specialty: str) -> list[KnowledgeUnit]:
        """单库列举（`specialty` 必须是**物理**专科名）。"""
        name = self._name(specialty)
        if not self._client.has_collection(name):
            return []
        self._ensure_loaded(name)
        rows = self._client.query(
            collection_name=name,
            filter='doc_id != ""',
            output_fields=list(self._FIELDS),
            limit=_LIST_LIMIT,
        )
        if len(rows) == _LIST_LIMIT:
            # 命中上限 ⇒ 极可能被静默截断（语料已增长到 limit）。告警而非抛错：
            # 调用方（retriever）会静默降级；此处让运维能看见这个边界。
            logger.warning(
                "list_units 命中查询上限 %d，可能被静默截断 | collection=%s",
                _LIST_LIMIT,
                name,
            )
        return [self._unit(row) for row in rows]

    def list_units(self, specialty: str) -> list[KnowledgeUnit]:
        """列出知识单元。合并视图（`ent_eye`）返回两个物理库的并集。

        BM25 关键词通道靠它建索引，所以这里必须是并集——否则合并后的 Agent
        只能对眼科做关键词检索、耳鼻喉那半边的术语完全命中不了。
        """
        targets = collection_specialties(specialty)
        if len(targets) == 1:
            return self._list_units_one(targets[0])
        units: list[KnowledgeUnit] = []
        for physical in targets:
            units.extend(self._list_units_one(physical))
        return units


#: 进程内单例存储。
_store: VectorStore | None = None
#: 单例懒创建的锁（H6 把检索挪到线程池后，并发首访概率上升，理论可建两个实例）。
_store_lock = threading.Lock()


def get_store() -> VectorStore:
    """按配置返回存储实例（进程内单例）。

    惰性创建 + 缓存：第一次调用时才真正按 `config.store` 建实例，
    这样「只是 import rag 但不检索」的路径不会触发 Milvus 的实例化报错。

    双重检查锁：并发首访时也只构造一个实例（`MilvusStore.__init__` 会建
    Milvus 连接），避免重复建连。
    """
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = MilvusStore() if config.store == "milvus" else InMemoryStore()
    return _store


__all__ = ["VectorStore", "InMemoryStore", "MilvusStore", "get_store"]
