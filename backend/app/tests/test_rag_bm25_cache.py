"""RAG BM25 常驻缓存单测（对应设计文档 §3 / §6.3）。

此前 `rag/` 在 pytest 下**零覆盖**，于是「202 passed」并不能说明缓存改造没
引入回归。这里补上三条主线：

1. **永不抛异常**：`list_units` 抛错 / stamp 是非法 JSON / 空语料 / `count`
   抛错，都必须**静默返回 None**（或可用的索引），交由 retriever 回退旧路径；
2. **失效正确性**：stamp 指纹变化 → 重建；stamp 缺失 → TTL 内复用、TTL 过期重建；
3. **并发只建一次**：8 线程同时冷启动，双重检查锁下只允许构建一次。

全部离线：用 `FakeStore` + 假语料，**不依赖真实 Milvus / Ollama**。
"""

from __future__ import annotations

import hashlib
import json
import threading
import time

import pytest

import app.rag.bm25_cache as cache_mod
from app.rag.schema import KnowledgeUnit


def _unit(doc_id: str, specialty: str = "routing") -> KnowledgeUnit:
    return KnowledgeUnit(
        specialty=specialty,
        doc_id=doc_id,
        title=f"标题{doc_id}",
        content=f"正文{doc_id} 带状疱疹 水疱 疼痛",
        keywords=("带状疱疹", "水疱"),
        source="tests",
    )


class FakeStore:
    """离线假存储：可注入异常、可统计调用次数。"""

    def __init__(
        self,
        units=None,
        *,
        list_raises: bool = False,
        count_raises: bool = False,
        build_delay: float = 0.0,
    ) -> None:
        self._units = list(units or [])
        self._list_raises = list_raises
        self._count_raises = count_raises
        self._build_delay = build_delay
        self.list_calls = 0
        self.count_calls = 0
        self._lock = threading.Lock()

    def list_units(self, specialty: str):
        with self._lock:
            self.list_calls += 1
        if self._build_delay:
            time.sleep(self._build_delay)
        if self._list_raises:
            raise RuntimeError("list_units boom")
        return list(self._units)

    def count(self, specialty: str | None = None) -> int:
        with self._lock:
            self.count_calls += 1
        if self._count_raises:
            raise RuntimeError("count boom")
        return len(self._units)


@pytest.fixture
def rag_config():
    """临时改写 frozen 的 `config`（自动还原）。"""
    from app.rag.config import config

    saved: dict[str, object] = {}

    def _set(**kw) -> None:
        for k, v in kw.items():
            saved.setdefault(k, getattr(config, k))
            object.__setattr__(config, k, v)

    yield _set
    for k, v in saved.items():
        object.__setattr__(config, k, v)


@pytest.fixture
def isolated_cache(monkeypatch, tmp_path):
    """把模块级 STAMP_PATH 指向临时目录，返回一个全新 `BM25Cache`。"""
    monkeypatch.setattr(cache_mod, "STAMP_PATH", tmp_path / ".corpus_stamp.json")
    return cache_mod.BM25Cache()


def _write_stamp_file(path, entries: dict) -> None:
    path.write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1) 永不抛异常
# ---------------------------------------------------------------------------


def test_list_units_raises_returns_none(monkeypatch, isolated_cache):
    monkeypatch.setattr(cache_mod, "get_store", lambda: FakeStore(list_raises=True))
    assert isolated_cache.get("routing") is None


def test_empty_corpus_returns_none(monkeypatch, isolated_cache):
    monkeypatch.setattr(cache_mod, "get_store", lambda: FakeStore([]))
    assert isolated_cache.get("routing") is None


def test_corrupt_stamp_json_does_not_raise(monkeypatch, isolated_cache, tmp_path):
    # 写入非法 JSON：读取失败只能降级，绝不能把异常抛给调用方。
    (tmp_path / ".corpus_stamp.json").write_text("{ not json", encoding="utf-8")
    monkeypatch.setattr(cache_mod, "get_store", lambda: FakeStore([_unit("a")]))
    idx = isolated_cache.get("routing")  # 不抛；退化为 count 兜底后正常构建
    assert idx is not None
    assert idx.n_units == 1


def test_count_raises_never_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(cache_mod, "STAMP_PATH", tmp_path / ".corpus_stamp.json")
    cache = cache_mod.BM25Cache()

    # 语料为空 + count 抛异常 → None（且不抛）
    monkeypatch.setattr(
        cache_mod, "get_store", lambda: FakeStore([], count_raises=True)
    )
    assert cache.get("routing") is None

    # 语料非空 + count 抛异常 → 仍返回索引（指纹退化为 count:? ），且不抛
    monkeypatch.setattr(
        cache_mod, "get_store", lambda: FakeStore([_unit("a")], count_raises=True)
    )
    assert cache.get("routing") is not None


# ---------------------------------------------------------------------------
# 2) 失效正确性
# ---------------------------------------------------------------------------


def test_stamp_fingerprint_change_triggers_rebuild(monkeypatch, isolated_cache, tmp_path):
    store = FakeStore([_unit("a")])
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)
    stamp = tmp_path / ".corpus_stamp.json"
    _write_stamp_file(stamp, {"routing": {"n": 1, "sha1": "aaa", "built_at": "t"}})

    assert isolated_cache.get("routing") is not None
    assert store.list_calls == 1

    # 同指纹 → 直接复用，不再构建
    assert isolated_cache.get("routing") is not None
    assert store.list_calls == 1

    # sha1 变化 → 指纹变化 → 重建
    _write_stamp_file(stamp, {"routing": {"n": 1, "sha1": "bbb", "built_at": "t"}})
    assert isolated_cache.get("routing") is not None
    assert store.list_calls == 2


def test_stamp_missing_reuse_within_ttl_then_expire(
    monkeypatch, isolated_cache, rag_config
):
    store = FakeStore([_unit("a")])
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)
    rag_config(bm25_cache_ttl=300)

    assert isolated_cache.get("routing") is not None
    assert isolated_cache.get("routing") is not None  # TTL 内复用
    assert store.list_calls == 1

    rag_config(bm25_cache_ttl=0)  # 立即过期 → 重建
    assert isolated_cache.get("routing") is not None
    assert store.list_calls == 2


def test_invalidate_forces_rebuild(monkeypatch, isolated_cache):
    store = FakeStore([_unit("a")])
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)
    assert isolated_cache.get("routing") is not None
    assert store.list_calls == 1
    isolated_cache.invalidate("routing")
    assert isolated_cache.get("routing") is not None
    assert store.list_calls == 2


# ---------------------------------------------------------------------------
# 3) 并发冷启动只建一次
# ---------------------------------------------------------------------------


def test_concurrent_cold_start_builds_once(monkeypatch, tmp_path):
    monkeypatch.setattr(cache_mod, "STAMP_PATH", tmp_path / ".corpus_stamp.json")
    store = FakeStore([_unit("a")], build_delay=0.05)
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)

    cache = cache_mod.BM25Cache()
    n = 8
    barrier = threading.Barrier(n)
    results: list[object] = []
    lock = threading.Lock()

    def worker() -> None:
        barrier.wait()  # 8 个线程尽量同时冲进 get()
        idx = cache.get("routing")
        with lock:
            results.append(idx)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(results) == n
    assert all(r is not None for r in results)
    assert store.list_calls == 1  # 双重检查锁：只构建一次


# ---------------------------------------------------------------------------
# 写→读「stamp 契约」端到端（防字段漂移复发）
# ---------------------------------------------------------------------------


def test_write_stamp_read_contract(monkeypatch, tmp_path):
    """写侧 `indexer.write_stamp` ↔ 读侧 `bm25_cache._fingerprint` 的契约测试。

    这里调用的是**真实的** `indexer.write_stamp`（而非本地手写 JSON 去模拟
    写侧），把「写侧字段名 / 摘要口径」与「读侧拼指纹」真正扣在一起——一旦
    任一侧漂移（例如把 `sha1` 改名成 `hash`），本测试立刻失败。

    这补的是 QA 变异 D 暴露的缺口：此前用 `_write_stamp_file` 手写 JSON，
    写侧 `write_stamp` 零覆盖 ⇒ 写/读契约漂移无法被测试发现。
    """
    from app.rag import indexer

    stamp = tmp_path / ".corpus_stamp.json"
    # 写侧与读侧两个模块的 STAMP_PATH 都指到同一临时文件（真实部署里它们同源）。
    monkeypatch.setattr(indexer, "STAMP_PATH", stamp)
    monkeypatch.setattr(cache_mod, "STAMP_PATH", stamp)

    src = tmp_path / "routing_units.json"
    src.write_text('[{"doc_id": "a"}]', encoding="utf-8")
    sha1 = hashlib.sha1(src.read_bytes()).hexdigest()

    cache = cache_mod.BM25Cache()

    # 真实写侧调用 → 读侧拼出的指纹必须严格等于 stamp:{n}:{sha1}
    assert indexer.write_stamp("routing", src, 3) == stamp
    assert cache._fingerprint("routing") == f"stamp:3:{sha1}"

    # 幂等：重复调用（built_at 会变）指纹不变
    indexer.write_stamp("routing", src, 3)
    assert cache._fingerprint("routing") == f"stamp:3:{sha1}"

    # 写另一专科 → 不丢已有条目，且新条目口径一致
    src2 = tmp_path / "diseasekg_units.json"
    src2.write_text('[{"doc_id": "b"}]', encoding="utf-8")
    sha1b = hashlib.sha1(src2.read_bytes()).hexdigest()
    indexer.write_stamp("dermatology", src2, 100)
    assert cache._fingerprint("routing") == f"stamp:3:{sha1}"
    assert cache._fingerprint("dermatology") == f"stamp:100:{sha1b}"

    # 源 JSON 内容变 → sha1 变 → 指纹必变（缓存据此触发重建）
    src.write_text('[{"doc_id": "a"}, {"doc_id": "c"}]', encoding="utf-8")
    sha1_new = hashlib.sha1(src.read_bytes()).hexdigest()
    assert sha1_new != sha1
    indexer.write_stamp("routing", src, 3)
    assert cache._fingerprint("routing") == f"stamp:3:{sha1_new}"


def test_write_stamp_failure_is_silent(monkeypatch, tmp_path):
    """源文件不存在 ⇒ 写侧只 warning、返回 None，**绝不抛出**（不影响建库）。"""
    from app.rag import indexer

    monkeypatch.setattr(indexer, "STAMP_PATH", tmp_path / ".corpus_stamp.json")
    missing = tmp_path / "nope.json"  # 不存在
    assert indexer.write_stamp("routing", missing, 1) is None


# ---------------------------------------------------------------------------
# 附：keep_tokenized 省内存开关不影响打分（§3.2）
# ---------------------------------------------------------------------------


def test_keep_tokenized_off_does_not_change_scores():
    from app.rag.bm25 import BM25

    docs = ["带状疱疹 水疱 疼痛", "结膜炎 红眼", "骨折 肿胀"]
    keep = BM25(docs, keep_tokenized=True)
    drop = BM25(docs, keep_tokenized=False)
    assert keep._tokenized is not None
    assert drop._tokenized is None
    assert keep.score("带状疱疹") == drop.score("带状疱疹")


# ---------------------------------------------------------------------------
# 4) P1-D1-d warmup 自愈：必须发生在构建**之前**（否则白触发一次重建）
# ---------------------------------------------------------------------------


def test_warmup_selfheals_stamp_before_build(monkeypatch, isolated_cache):
    """warmup 应先补 stamp、再构建 ⇒ 只建一次且指纹立刻是 stamp 形态。

    反面教材（实测踩过）：若把自愈放在 `_build` 之后，第一次构建用
    `count:N` 指纹、自愈写成 `stamp:N:...` 后第二次 `get()` 指纹失配
    ⇒ `list_units` 被多调用一次（多余重建）。
    """
    store = FakeStore([_unit("a"), _unit("b")])
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)

    isolated_cache.warmup(["routing"])

    assert store.list_calls == 1                      # 只构建一次
    assert cache_mod.STAMP_PATH.is_file()             # stamp 已补
    payload = json.loads(cache_mod.STAMP_PATH.read_text(encoding="utf-8"))
    assert payload["routing"]["n"] == 2
    # 指纹已是 stamp 形态（构建时即吃到）
    assert isolated_cache._fingerprint("routing").startswith("stamp:2:")

    # 预热后再取：命中缓存，不再额外构建
    assert isolated_cache.get("routing") is not None
    assert store.list_calls == 1


def test_warmup_does_not_overwrite_real_stamp(monkeypatch, isolated_cache):
    """已有真实建库指纹 ⇒ warmup 不得覆盖它（只补缺）。"""
    _write_stamp_file(
        cache_mod.STAMP_PATH, {"routing": {"n": 9, "sha1": "real", "built_at": "x"}}
    )
    store = FakeStore([_unit("a")])
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)

    isolated_cache.warmup(["routing"])

    payload = json.loads(cache_mod.STAMP_PATH.read_text(encoding="utf-8"))
    assert payload["routing"]["sha1"] == "real"
    assert payload["routing"]["n"] == 9


# ---------------------------------------------------------------------------
# 5) P1-D1-d 启动自愈与 RAG_MODE 解耦（main._heal_corpus_stamp）
# ---------------------------------------------------------------------------


def test_heal_corpus_stamp_runs_under_vector_mode(monkeypatch, tmp_path):
    """**关键回归**：`RAG_MODE=vector` 时启动自愈仍必须执行。

    反面教材：把自愈挂在 `_warmup_rag` 里会被其 `mode != "hybrid"` 闸门拦掉，
    而生产正是 vector ⇒ 自愈永不生效。故 `_heal_corpus_stamp` 必须独立。
    """
    import asyncio

    from app.rag import bm25_cache as cache_mod
    import app.main as main_mod

    monkeypatch.setattr(cache_mod, "STAMP_PATH", tmp_path / ".corpus_stamp.json")
    # 让自愈走假的 store（离线）
    store = FakeStore([_unit("a"), _unit("b")])
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)

    async def _run():
        await main_mod._heal_corpus_stamp()

    asyncio.run(_run())

    assert cache_mod.STAMP_PATH.is_file()
    payload = json.loads(cache_mod.STAMP_PATH.read_text(encoding="utf-8"))
    assert payload["routing"]["n"] == 2


def test_heal_corpus_stamp_never_raises(monkeypatch):
    """自愈内部炸了也不能把启动带崩（失败静默）。"""
    import asyncio

    from app.rag import bm25_cache as cache_mod
    import app.main as main_mod

    def _boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(cache_mod.BM25Cache, "selfheal_stamp", _boom)

    async def _run():
        await main_mod._heal_corpus_stamp()  # 不应抛出

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5) P1-D1-d 启动自愈与 RAG_MODE 解耦（main._heal_corpus_stamp）
# ---------------------------------------------------------------------------


def test_heal_corpus_stamp_runs_under_vector_mode(monkeypatch, tmp_path):
    """**关键回归**：`RAG_MODE=vector` 时启动自愈仍必须执行。

    反面教材：把自愈挂在 `_warmup_rag` 里会被其 `mode != "hybrid"` 闸门拦掉，
    而生产正是 vector ⇒ 自愈永不生效。故 `_heal_corpus_stamp` 必须独立。
    """
    import asyncio

    from app.rag import bm25_cache as cache_mod
    import app.main as main_mod

    monkeypatch.setattr(cache_mod, "STAMP_PATH", tmp_path / ".corpus_stamp.json")
    # 让自愈走假的 store（离线）
    store = FakeStore([_unit("a"), _unit("b")])
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)

    async def _run():
        await main_mod._heal_corpus_stamp()

    asyncio.run(_run())

    assert cache_mod.STAMP_PATH.is_file()
    payload = json.loads(cache_mod.STAMP_PATH.read_text(encoding="utf-8"))
    assert payload["routing"]["n"] == 2


def test_heal_corpus_stamp_never_raises(monkeypatch):
    """自愈内部炸了也不能把启动带崩（失败静默）。"""
    import asyncio

    from app.rag import bm25_cache as cache_mod
    import app.main as main_mod

    def _boom(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(cache_mod.BM25Cache, "selfheal_stamp", _boom)

    async def _run():
        await main_mod._heal_corpus_stamp()  # 不应抛出

    asyncio.run(_run())
