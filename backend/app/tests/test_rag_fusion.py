"""RAG 融合（F1–F5）与检索分派单测（对应设计文档 §2 / §6.2）。

覆盖三条硬要求：

- **F1–F5 数值手算对照**，含 `τ_v=0` / `β=0` **不得产生 NaN/Inf**（§2.6 反例 4）；
- **I(q)=∅**（全部词元 `idf < I_min`）时 gated 序列必须 **== vector 序列**
  （§2.4 条件命题的安全子集：此时 `w_b=0`，排序退化为 `D_v` 的余弦序）；
- **`RAG_MODE=vector` 时 `RAG_FUSION` 取任意值输出一致**（融合与 mode 正交）。

全部离线：**强制 mock embedder**（覆盖 `.env` 的 `RAG_EMBEDDER=bge-m3`）+
`InMemoryStore`，不碰 Milvus / Ollama。
"""

from __future__ import annotations

import json
import math

import pytest

from app.rag import bm25_cache as cache_mod
from app.rag import retriever
from app.rag.config import config
from app.rag.embedder import get_embedder
from app.rag.milvus_contect import InMemoryStore
from app.rag.schema import KnowledgeUnit


def _unit(
    doc_id: str, specialty: str = "routing", content: str = "带状疱疹 水疱 疼痛"
) -> KnowledgeUnit:
    return KnowledgeUnit(
        specialty=specialty,
        doc_id=doc_id,
        title="t",
        content=content,
        keywords=("带状疱疹",),
        source="tests",
    )


# ---------------------------------------------------------------------------
# F1 稠密温度校准
# ---------------------------------------------------------------------------


def test_f1_sigmoid_anchor_points():
    assert retriever._sigmoid(0.0) == pytest.approx(0.5)
    assert retriever._dense_calib(0.5, 0.5, 1.0) == pytest.approx(0.5)
    assert retriever._dense_calib(0.6, 0.5, 0.1) == pytest.approx(1 / (1 + math.exp(-1)))


def test_f1_tau_zero_is_finite():
    # τ_v=0（或负）走 max(·, 1e-6) 下界：结果仍有限且落在 [0,1]。
    for tau in (0.0, -1.0):
        v = retriever._dense_calib(0.9, 0.5, tau)
        assert math.isfinite(v)
        assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# F2 稀疏饱和校准
# ---------------------------------------------------------------------------


def test_f2_sparse_calib_anchor_points():
    assert retriever._sparse_calib(0.0, 30.0) == pytest.approx(0.0)
    assert retriever._sparse_calib(30.0, 30.0) == pytest.approx(1 - math.exp(-1))


def test_f2_beta_zero_is_finite():
    for beta in (0.0, -5.0):
        v = retriever._sparse_calib(3.0, beta)
        assert math.isfinite(v)
        assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# F3 归一化凸组合
# ---------------------------------------------------------------------------


def test_f3_convex_hand_calculated():
    a, b = _unit("a"), _unit("b")
    hits = retriever._convex_fusion(
        [(a, 0.6)], [(b, 30.0)], 3,
        c_v=0.5, tau_v=0.1, beta=30.0, alpha=0.7,
    )
    scores = {u.doc_id: s for u, s in hits}
    sv_a = 1 / (1 + math.exp(-1))  # ŝ_v(a)=sigmoid((0.6-0.5)/0.1)
    sb_b = 1 - math.exp(-1)        # ŝ_b(b)=1-exp(-30/30)
    assert scores["a"] == pytest.approx(0.7 * sv_a)
    assert scores["b"] == pytest.approx(0.3 * sb_b)
    assert [u.doc_id for u, _ in hits] == ["a", "b"]


# ---------------------------------------------------------------------------
# F4 自适应权重（门控）
# ---------------------------------------------------------------------------


def test_f4_gated_weight_and_order():
    a, b = _unit("a"), _unit("b")
    explore: dict = {}
    hits = retriever._gated_fusion(
        [(a, 0.5)], [(b, 30.0)], 3,
        c_v=0.5, tau_v=0.1, beta=30.0, w_max=0.3,
        gate_nonempty=True, explore=explore,
    )
    # μ = σ((cos₁ − c_v)/τ_v) = σ(0) = 0.5 ⇒ w_b = 0.3·(1−0.5) = 0.15
    assert explore["cos_1"] == pytest.approx(0.5)
    assert explore["mu"] == pytest.approx(0.5)
    assert explore["w_b"] == pytest.approx(0.15)
    assert explore["alpha"] == pytest.approx(0.85)
    assert explore["gate_empty"] is False

    scores = {u.doc_id: s for u, s in hits}
    assert scores["a"] == pytest.approx(0.85 * 0.5)
    assert scores["b"] == pytest.approx(0.15 * (1 - math.exp(-1)))
    assert [u.doc_id for u, _ in hits] == ["a", "b"]


def test_gate_empty_returns_vector_order():
    a, b, c = _unit("a"), _unit("b"), _unit("c")
    vec = [(a, 0.9), (b, 0.8), (c, 0.7)]
    hits = retriever._gated_fusion(
        vec, [(c, 5.0)], 2,
        c_v=0.5, tau_v=0.1, beta=30.0, w_max=0.3, gate_nonempty=False,
    )
    assert [u.doc_id for u, _ in hits] == ["a", "b"]


# ---------------------------------------------------------------------------
# F5 词元级门控
# ---------------------------------------------------------------------------


def test_f5_min_idf_token_gate():
    from app.rag.bm25 import BM25

    # 用 alnum 词元（tokenize 里连续字母数字算一个整体），idf 取值可预期。
    docs = ["alpha beta", "alpha gamma", "delta epsilon", "zeta eta"]
    bm = BM25(docs)
    idf = bm.idf_of("alpha")
    assert idf > 0
    assert bm.idf_of("qqqq") == 0.0  # 未出现词元 idf=0

    # I_min 高于该词 idf → 词元被跳过 → 全 0
    assert bm.score_terms(["alpha"], min_idf=idf + 1.0) == [0.0] * len(docs)
    # I_min 低于 → 有非零命中
    assert any(s > 0 for s in bm.score_terms(["alpha"], min_idf=idf - 0.1))


# ---------------------------------------------------------------------------
# 端到端（离线）：I(q)=∅ 一致性 + mode 正交
# ---------------------------------------------------------------------------


@pytest.fixture
def offline_rag(monkeypatch, tmp_path):
    """把检索链整体离线化：内存 store + **强制 mock** embedder + 独立 BM25 缓存。

    ⚠ 顺序关键：必须**先**把 `config.embedder` 置成 `"mock"` **再**调
    `get_embedder()`。`.env` 里有 `RAG_EMBEDDER=bge-m3`，不改的话 fixture 会
    拿到 `BgeM3Embedder` 并真的向 Ollama 发 HTTP——那样这些用例就不是"离线"
    的，在没有 Ollama 的 CI 上会直接红（QA 用死端口 `127.0.0.1:9` 复现过）。
    """
    monkeypatch.setattr(cache_mod, "STAMP_PATH", tmp_path / ".corpus_stamp.json")

    saved: dict[str, object] = {}

    def set_config(**kw) -> None:
        for k, v in kw.items():
            saved.setdefault(k, getattr(config, k))
            object.__setattr__(config, k, v)

    # 先钉死 mock + 内存 store，再取 embedder（顺序不能反）。
    set_config(embedder="mock", store="memory")

    store = InMemoryStore()
    emb = get_embedder()  # 此刻 config.embedder=="mock" ⇒ MockEmbedder（零网络）
    for i in range(5):
        u = _unit(f"d{i}", content=f"带状疱疹 水疱 疼痛 第{i}条")
        store.upsert(u, emb.embed([u.content])[0])

    monkeypatch.setattr(retriever, "get_store", lambda: store)
    monkeypatch.setattr(retriever, "get_embedder", lambda: emb)
    monkeypatch.setattr(cache_mod, "get_store", lambda: store)
    monkeypatch.setattr(retriever, "bm25_cache", cache_mod.BM25Cache())

    set_config(
        mode="hybrid",
        fusion="gated",
        bm25_cache=True,
        query_min_idf=1.0,
    )
    yield set_config
    for k, v in saved.items():
        object.__setattr__(config, k, v)


def test_iq_empty_gated_equals_vector(offline_rag):
    offline_rag(fusion="gated")
    vec = retriever.retrieve_vector("routing", "qqqq zzzz", 3)
    hyb = retriever.retrieve_hybrid("routing", "qqqq zzzz", 3)
    assert [u.doc_id for u, _ in hyb] == [u.doc_id for u, _ in vec]
    assert retriever._LAST_FUSION_STATS.get("gate_empty") is True


def test_mode_vector_ignores_fusion(offline_rag):
    offline_rag(mode="vector")
    offline_rag(fusion="rrf")
    a = retriever.retrieve("routing", "带状疱疹 疼痛", 3)
    offline_rag(fusion="gated")
    b = retriever.retrieve("routing", "带状疱疹 疼痛", 3)
    assert [u.doc_id for u, _ in a] == [u.doc_id for u, _ in b]


def test_mode_off_returns_empty(offline_rag):
    offline_rag(mode="off")
    assert retriever.retrieve("routing", "带状疱疹", 3) == []


def test_format_hits_min_score_filters(offline_rag):
    a = _unit("a", content="AAA 独有正文")
    b = _unit("b", content="BBB 独有正文")
    hits = [(a, 0.9), (b, 0.1)]
    # 默认 0.0 ⇒ 不过滤（保 vector 路径逐字节不变）
    # 注：本用例只验证 min_score 过滤，不验证出处形态 —— 两条 source 同为
    # "tests"，按 P1-D1-a 第二条出处降为「出处同上」，故此处断言**正文**。
    text_all = retriever._format_hits(hits, "H")
    assert "AAA 独有正文" in text_all
    assert "BBB 独有正文" in text_all
    # 阈值 0.5 ⇒ 低分命中被丢弃
    text_hi = retriever._format_hits(hits, "H", min_score=0.5)
    assert "AAA 独有正文" in text_hi
    assert "BBB 独有正文" not in text_hi


# ---------------------------------------------------------------------------
# P1-D1-a 出处去噪（同一 source 只完整打印一次）
# ---------------------------------------------------------------------------


def _unit_src(doc_id: str, source: str, content: str = "") -> KnowledgeUnit:
    """构造带指定 source 的条目（source 是 D1-a 的被测维度）。"""
    return KnowledgeUnit(
        specialty="routing",
        doc_id=doc_id,
        title=f"t-{doc_id}",
        content=content or f"{doc_id}-正文",
        keywords=(),
        source=source,
    )


def test_d1a_same_source_printed_once(offline_rag):
    """三条同一出处 ⇒ 完整出处只印 1 次，后两条降为「出处同上」。"""
    s = "OpenKG 开放知识图谱平台 DiseaseKG 数据集"
    hits = [(_unit_src("a", s), 0.9), (_unit_src("b", s), 0.8), (_unit_src("c", s), 0.7)]
    text = retriever._format_hits(hits, "H")
    assert text.count(f"（出处：{s}）") == 1
    assert text.count(retriever._SOURCE_OMIT) == 2
    # 正文一条都不能少（去噪不得动正文）
    for d in ("a", "b", "c"):
        assert f"{d}-正文" in text


def test_d1a_distinct_sources_all_printed(offline_rag):
    """出处各不相同（routing 库的真实形态）⇒ 零去重、逐条完整打印。"""
    hits = [
        (_unit_src("a", "WHO ICD-11 第13章"), 0.9),
        (_unit_src("b", "WHO ICD-11 第16章"), 0.8),
        (_unit_src("c", "WHO ICD-11 第14章"), 0.7),
    ]
    text = retriever._format_hits(hits, "H")
    assert text.count("（出处：WHO") == 3
    assert retriever._SOURCE_OMIT not in text


def test_d1a_mixed_sources_partial_dedup(offline_rag):
    """混合：两条同源 + 一条异源 ⇒ 各出处分别只完整印一次。"""
    s1, s2 = "出处甲", "出处乙"
    hits = [
        (_unit_src("a", s1), 0.9),
        (_unit_src("b", s2), 0.8),
        (_unit_src("c", s1), 0.7),
    ]
    text = retriever._format_hits(hits, "H")
    assert text.count(f"（出处：{s1}）") == 1
    assert text.count(f"（出处：{s2}）") == 1
    assert text.count(retriever._SOURCE_OMIT) == 1


def test_d1a_blank_source_untouched(offline_rag):
    """source 为空/纯空白 ⇒ 本模块不去重、不加省略标记。

    注：`KnowledgeUnit.to_text()` 自身**总会**拼 `（出处：{source}）`（即使
    source 为空串），那是 `schema.py` 的既有行为、不属本次改动范围。本用例
    只断言「去重器不介入」——即不出现省略标记，也不会把空出处误判为重复。
    """
    hits = [(_unit_src("a", ""), 0.9), (_unit_src("b", "   "), 0.8)]
    text = retriever._format_hits(hits, "H")
    assert retriever._SOURCE_OMIT not in text
    # 两条空 source 不互相判重（strip 后为空 ⇒ 直接跳过去重逻辑）
    assert "a-正文" in text and "b-正文" in text


def test_d1a_body_keeps_its_own_text(offline_rag):
    """正文里恰好含同名字符串时，去重只替换出处那一处（count=1 生效）。"""
    s = "某来源"
    u = _unit_src("a", s, content=f"正文提到（出处：{s}）这个词")
    text = retriever._format_hits([(u, 0.9)], "H")
    # 单条命中 ⇒ 首次出现，应完整保留、不触发省略
    assert retriever._SOURCE_OMIT not in text
    assert text.count(f"（出处：{s}）") == 2  # 正文里 1 处 + to_text 追加 1 处


def test_d1a_idempotent_and_order_stable(offline_rag):
    """同一输入重复调用结果完全一致（纯函数、无状态泄漏）。"""
    s = "同一出处"
    hits = [(_unit_src("a", s), 0.9), (_unit_src("b", s), 0.8)]
    t1 = retriever._format_hits(hits, "H")
    t2 = retriever._format_hits(hits, "H")
    assert t1 == t2


def test_d1a_source_omitted_const_is_reused(offline_rag):
    """省略标记取自模块常量（便于统一改文案、且断言不写死字面量）。"""
    assert retriever._SOURCE_OMIT == "（出处同上）"


# ---------------------------------------------------------------------------
# P1-D1-d stamp 自愈（缺失时按实际条数补齐）
# ---------------------------------------------------------------------------


def test_d1d_selfheal_writes_missing_stamp(offline_rag, tmp_path, monkeypatch):
    """stamp 缺失 ⇒ 自愈写出各库条目，条数与 store 一致。"""
    stamp = tmp_path / ".corpus_stamp.json"
    monkeypatch.setattr(cache_mod, "STAMP_PATH", stamp)
    assert not stamp.is_file()

    cache = cache_mod.BM25Cache()
    healed = cache.selfheal_stamp(["routing"])

    assert stamp.is_file()
    payload = json.loads(stamp.read_text(encoding="utf-8"))
    assert healed == {"routing": payload["routing"]["n"]}
    assert payload["routing"]["sha1"].startswith("selfheal-no-source:")


def test_d1d_selfheal_skips_existing_entries(offline_rag, tmp_path, monkeypatch):
    """已有真实建库指纹 ⇒ 绝不覆盖（自愈只能补缺，不能改写来源）。"""
    stamp = tmp_path / ".corpus_stamp.json"
    stamp.write_text(
        json.dumps({"routing": {"n": 3, "sha1": "real-sha1", "built_at": "x"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(cache_mod, "STAMP_PATH", stamp)

    cache = cache_mod.BM25Cache()
    healed = cache.selfheal_stamp(["routing"])

    assert healed == {}  # 跳过
    payload = json.loads(stamp.read_text(encoding="utf-8"))
    assert payload["routing"]["sha1"] == "real-sha1"  # 原样保留


def test_d1d_selfheal_is_idempotent(offline_rag, tmp_path, monkeypatch):
    """连跑两次：第二次无事可做（不重复写入、不报错）。"""
    stamp = tmp_path / ".corpus_stamp.json"
    monkeypatch.setattr(cache_mod, "STAMP_PATH", stamp)

    cache = cache_mod.BM25Cache()
    first = cache.selfheal_stamp(["routing"])
    assert first  # 首次确实补了
    second = cache.selfheal_stamp(["routing"])
    assert second == {}  # 再次全跳过


def test_d1d_selfheal_never_raises_on_store_failure(offline_rag, monkeypatch):
    """取 store 失败 ⇒ 返回空 dict，绝不抛异常（服从 RAG 静默降级铁律）。"""
    cache = cache_mod.BM25Cache()

    def _boom():
        raise RuntimeError("milvus down")

    monkeypatch.setattr(cache_mod, "get_store", _boom)
    assert cache.selfheal_stamp(["routing"]) == {}
