"""在线检索（retrieval）——RAG 对系统暴露的唯一入口。

职责边界：把「一段 query」变成「一段可注入 Prompt 的参考文本」。
这是系统侧唯一需要知道的东西；embedding、存储、建库等细节全部封装在
rag 包内部。

对系统暴露两个接口（见 `__init__.py`）：

    - `guideline_for(specialty, query)`     → 专科诊断用（查专科库）
    - `routing_evidence_for(query)`         → 主 Agent 路由用（查路由证据库）

⚠ 铁律：**这两个函数永不抛异常**。
RAG 是「锦上添花」的能力，不是问诊的前提。无论 Milvus 没装、embedding
没配、还是知识库为空，都必须返回空串而不是让整轮问诊崩掉——系统在
RAG 不可用时退化为「无 RAG」的原有行为，这是低耦合的核心保证。
"""

from __future__ import annotations

import math

from app.logging_config import get_logger
from app.rag.bm25 import BM25, tokenize
from app.rag.bm25_cache import bm25_cache, unit_text
from app.rag.config import config
from app.rag.embedder import get_embedder
from app.rag.milvus_contect import get_store
from app.rag.schema import ROUTING_SPECIALTY

logger = get_logger(__name__)

#: 最近一次 hybrid 融合的中间量（诊断/自测只读钩子；每次 retrieve_hybrid 覆盖）。
#: 生产逻辑不依赖它，仅用于把 gated 的 I(q)/μ/w_b/α 等落盘可观测。
_LAST_FUSION_STATS: dict[str, object] = {}


#: 出处重复打印的省略标记（同一出处第二次出现时替换成它）。
_SOURCE_OMIT = "（出处同上）"


def _unit_text_dedup_source(unit, *, source_seen: set[str]) -> str:
    """渲染单条命中文本；**同一出处只完整打印一次**（D1-a 出处去噪）。

    背景（P1-D1）
    ------------
    `KnowledgeUnit.to_text()` 会在正文后拼 `（出处：{source}）`。四个专科库
    的 `source` 字段**每库只有 1 种取值**（都是同一串 DiseaseKG 出处），于是
    一段 3000+ 字的参考知识里会连印 3 条一模一样的出处 —— 那是**噪声**，
    既占 token 又淹没真正有用的正文，而不是「可追溯的溯源信息」。

    处置（只去噪，不动正文）
    ------------------------
    - 首次出现的出处：**原样完整打印**（溯源能力一字不减）；
    - 再次出现的同一出处：替换为 `（出处同上）`；
    - `source` 为空/空白：不做任何标记（保持 `to_text()` 原行为）。

    为什么不用 `unit.to_text()` 直接改
    ----------------------------------
    `to_text()` 是 `schema.py` 里 `KnowledgeUnit` 的公共渲染口径，还被
    评测脚本等复用。去重是「**一次检索结果的拼装策略**」，属于 retriever
    的职责，不该下沉到数据结构层 —— 故在此处按命中序列做状态化渲染。

    Args:
        unit: 一条 `KnowledgeUnit`。
        source_seen: 本次拼装内已完整打印过的出处集合（**原地更新**）。

    Returns:
        该条的渲染文本（与 `to_text()` 同结构，仅出处部分可能被省略）。
    """
    text = unit.to_text()
    source = (unit.source or "").strip()
    if not source:
        return text
    if source in source_seen:
        # 命中重复出处：把 to_text() 里那份完整出处替换成省略标记。
        # 用 replace(..., 1) 而非 rstrip，避免正文结尾恰好也是同一串时误伤。
        return text.replace(f"（出处：{source}）", _SOURCE_OMIT, 1)
    source_seen.add(source)
    return text


def _format_hits(hits: list, heading: str, min_score: float = 0.0) -> str:
    """把检索命中条目拼成一段文本；空结果返回空串。

    Args:
        min_score: 相关性阈值；低于该分数的命中被丢弃（默认 0.0 ⇒ 不过滤，
            以保持 `vector` 路径行为逐字节不变）。

    Note:
        同一 `source` 只完整打印一次，后续重复出处降为 `（出处同上）`
        —— 见 `_unit_text_dedup_source`（P1-D1 出处去噪）。**正文不受影响。**
    """
    if not hits:
        return ""
    if min_score > 0.0:
        hits = [(unit, score) for unit, score in hits if score >= min_score]
        if not hits:
            return ""
    blocks = [heading]
    source_seen: set[str] = set()
    for unit, _score in hits:
        blocks.append(_unit_text_dedup_source(unit, source_seen=source_seen))
    return "\n\n".join(blocks)


# 兼容旧引用：`_doc_text` 的「文档文本」口径单一来源已上移到
# `bm25_cache.unit_text`（索引构建与回退路径共用同一份）。保留该别名是因为
# `scripts/compare_hybrid.py` 曾直接 import 这个私有名，不便改动 `scripts/`。
_doc_text = unit_text


def retrieve_vector(specialty: str, query: str, top_k: int | None = None):
    """单通道向量检索（「一般 RAG」对照组）。

    query 转向量 → 在指定专科内查 top_k 条。
    Returns: `list[tuple[KnowledgeUnit, float]]`，可能为空。
    """
    top_k = top_k or config.top_k
    embedder = get_embedder()
    store = get_store()
    query_vec = embedder.embed([query])[0]
    return store.search(query_vec, specialty, top_k)


def _rrf_fusion(
    vec_hits: list, bm25_hits: list, top_k: int, k: int = 60
) -> list:
    """RRF（Reciprocal Rank Fusion）融合两路排序。

    公式：score(d) = Σ 1/(k + rank(d))。
    两路里排名越靠前，贡献越大；同时被两路命中的文档得分叠加、自动排前。

    ⚠ 这里的 `k=60` 只是**函数签名上的占位默认**。实际生效值由 `retrieve_hybrid`
    以 `k=config.rrf_k` 显式传入（来自环境变量 `RAG_RRF_K`，默认 **10**）。
    切勿把本行的 60 当作运行时默认——那正是「漏钉 `RAG_RRF_K=60` 导致复现不出
    75.50% 基线」的诱因。要复现历史 rrf 基线，必须显式设 `RAG_RRF_K=60`。
    """
    scores: dict[str, float] = {}
    units_by_id: dict[str, object] = {}
    for rank, (unit, _score) in enumerate(vec_hits):
        scores[unit.doc_id] = scores.get(unit.doc_id, 0.0) + 1.0 / (k + rank + 1)
        units_by_id[unit.doc_id] = unit
    for rank, (unit, _score) in enumerate(bm25_hits):
        scores[unit.doc_id] = scores.get(unit.doc_id, 0.0) + 1.0 / (k + rank + 1)
        units_by_id[unit.doc_id] = unit
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [(units_by_id[doc_id], score) for doc_id, score in ranked]


# ---------------------------------------------------------------------------
# 分数感知融合层（算法维度 §2：F1–F5）
# ---------------------------------------------------------------------------
# 与「只吃名次」的 RRF 不同，以下校准把两路原始分数映射到可比区间后再融合，
# 既保留绝对置信度、又不做单查询 min-max（避免 §2.3 的量纲伪造/候选数依赖）。
# 所有 τ_v / β 在使用处再取 max(·, 1e-6) 下界，防除零产生 NaN/Inf（§2.6 反例 4）。

#: F1/F2 校准的下界（与 config._EPS 同义，避免直接依赖私有常量）。
_CALIB_EPS = 1e-6


def _sigmoid(z: float) -> float:
    """数值稳定的 sigmoid。"""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _dense_calib(cos: float, c_v: float, tau_v: float) -> float:
    """F1 稠密温度校准：ŝ_v(d) = σ((cos − c_v)/τ_v)。"""
    return _sigmoid((cos - c_v) / max(tau_v, _CALIB_EPS))


def _sparse_calib(bm25_score: float, beta: float) -> float:
    """F2 稀疏饱和校准：ŝ_b(d) = 1 − exp(−bm25/β)。"""
    return 1.0 - math.exp(-max(bm25_score, 0.0) / max(beta, _CALIB_EPS))


def _index_units(*hit_lists) -> dict:
    """把多路命中的 unit 按 doc_id 归并（后出现者覆盖，语义相同）。"""
    units: dict = {}
    for hits in hit_lists:
        for unit, _score in hits:
            units[unit.doc_id] = unit
    return units


def _top_scores(scores: dict, units: dict, top_k: int) -> list:
    """按分数降序取 top_k，返回 `[(unit, score), ...]`。"""
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    return [(units[doc_id], score) for doc_id, score in ranked]


def _weighted_rrf(
    vec_hits: list, bm25_hits: list, top_k: int, k: int = 10,
    w_v: float = 1.0, w_b: float = 1.0,
) -> list:
    """(b) 加权 RRF 对照臂：s(d) = Σ_c w_c /(k + rank_c(d) + 1)。"""
    scores: dict[str, float] = {}
    units = _index_units(vec_hits, bm25_hits)
    for rank, (unit, _score) in enumerate(vec_hits):
        scores[unit.doc_id] = scores.get(unit.doc_id, 0.0) + w_v / (k + rank + 1)
    for rank, (unit, _score) in enumerate(bm25_hits):
        scores[unit.doc_id] = scores.get(unit.doc_id, 0.0) + w_b / (k + rank + 1)
    return _top_scores(scores, units, top_k)


def _convex_fusion(
    vec_hits: list, bm25_hits: list, top_k: int, *,
    c_v: float, tau_v: float, beta: float, alpha: float,
) -> list:
    """(a) 归一化凸组合：s(d) = α·ŝ_v(d)·1[d∈D_v] + (1−α)·ŝ_b(d)·1[d∈D_b]。"""
    w_b = 1.0 - alpha
    units = _index_units(vec_hits, bm25_hits)
    sv = {u.doc_id: _dense_calib(c, c_v, tau_v) for u, c in vec_hits}
    sb = {u.doc_id: _sparse_calib(b, beta) for u, b in bm25_hits}
    scores = {
        doc_id: alpha * sv.get(doc_id, 0.0) + w_b * sb.get(doc_id, 0.0)
        for doc_id in units
    }
    return _top_scores(scores, units, top_k)


def _gated_fusion(
    vec_hits: list, bm25_hits: list, top_k: int, *,
    c_v: float, tau_v: float, beta: float, w_max: float,
    gate_nonempty: bool, explore: dict | None = None,
) -> list:
    """(d) 门控凸组合 = F1+F2+F3+F4(+F5，F5 在调用方已于打分前生效)。

    F4：w_b = w_max · (1 − μ) · 1[I(q) ≠ ∅]，μ = σ((cos₁ − c_v)/τ_v)，
        cos₁ = max_{d∈D_v} cos(d)。

    当 w_b = 0（即 `I(q)=∅`）时，F3 的非零项只剩 `ŝ_v·1[d∈D_v]`，其排序与
    `D_v` 的余弦排序同序且集合相同 ⇒ 直接返回 `vec_hits[:top_k]`，保证与
    `vector` 的 doc_id 序列**完全一致**（§2.4 条件命题的安全子集）。
    """
    cos1 = max((c for _u, c in vec_hits), default=0.0)
    mu = _dense_calib(cos1, c_v, tau_v) if vec_hits else 0.0
    w_b = w_max * (1.0 - mu) if gate_nonempty else 0.0
    w_v = 1.0 - w_b

    if explore is not None:
        explore["cos_1"] = cos1
        explore["mu"] = mu
        explore["w_b"] = w_b
        explore["alpha"] = w_v
        explore["gate_empty"] = not gate_nonempty

    if w_b <= 0.0:
        return list(vec_hits[:top_k])

    units = _index_units(vec_hits, bm25_hits)
    sv = {u.doc_id: _dense_calib(c, c_v, tau_v) for u, c in vec_hits}
    sb = {u.doc_id: _sparse_calib(b, beta) for u, b in bm25_hits}
    scores = {
        doc_id: w_v * sv.get(doc_id, 0.0) + w_b * sb.get(doc_id, 0.0)
        for doc_id in units
    }
    return _top_scores(scores, units, top_k)


def retrieve_hybrid(specialty: str, query: str, top_k: int | None = None):
    """混合检索（「混合检索」对照组）：BM25 关键词 + 向量语义，融合。

    工程加速（病灶 H3）：BM25 索引与 units 走 `bm25_cache` 常驻复用，
    不再每请求 `list_units` + `BM25(...)` 重建；缓存关闭/未命中/构建失败时
    **回退到「每请求重建」的旧行为**（`RAG_BM25_CACHE=off` 即完全复现旧路径）。

    算法（`RAG_FUSION` 选融合策略，仅在 `config.mode=="hybrid"` 时生效）：
        - `rrf`          —— 原 RRF（对照臂，k 由 `RAG_RRF_K` 决定）
        - `weighted_rrf` —— 加权 RRF（对照臂，稀疏通道按 `w_max` 降权）
        - `convex`       —— F1+F2+F3，固定 α（`RAG_FUSION_ALPHA`，空则 0.5）
        - `gated`        —— F1+F2+F3+F4+F5（推荐落地）

    Returns: `list[tuple[KnowledgeUnit, float]]`，可能为空。
    """
    top_k = top_k or config.top_k

    # 稀疏通道：优先常驻缓存，未命中回退旧路径（保留「空语料 → 空结果」语义）
    idx = bm25_cache.get(specialty) if config.bm25_cache else None
    if idx is not None:
        units = idx.units
        bm25 = idx.bm25
    else:
        units = get_store().list_units(specialty)
        if not units:
            return []
        bm25 = BM25([unit_text(u) for u in units])

    # 向量通道（语义召回）
    vec_hits = retrieve_vector(specialty, query, top_k)

    fusion = config.fusion
    stats: dict[str, object] = {"fusion": fusion}

    # 稀疏打分：gated 走 F5 词元门控（只用 idf ≥ I_min 的词元），其余用全词元
    if fusion == "gated":
        q_terms = tokenize(query)
        i_terms = [t for t in q_terms if bm25.idf_of(t) >= config.query_min_idf]
        stats["q_terms_total"] = len(q_terms)
        stats["q_terms_kept"] = len(i_terms)
        stats["I_min"] = config.query_min_idf
        stats["bm25_suppressed"] = len(i_terms) == 0
        bm25_scores = bm25.score_terms(i_terms)
    else:
        i_terms = None
        bm25_scores = bm25.score(query)

    scored = [
        (units[i], bm25_scores[i])
        for i in range(len(units))
        if bm25_scores[i] > 0
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    bm25_hits = scored[:top_k]

    dv_ids = {u.doc_id for u, _ in vec_hits}
    stats["n_Dv"] = len(vec_hits)
    stats["n_Db"] = len(bm25_hits)
    stats["n_overlap"] = sum(1 for u, _ in bm25_hits if u.doc_id in dv_ids)

    # 分库 w_max：routing 库 BM25 判专科能力弱，权重上界更低（§2.5）
    w_max = (
        config.sparse_wmax_routing
        if specialty == ROUTING_SPECIALTY
        else config.sparse_wmax_specialty
    )

    if fusion == "rrf":
        hits = _rrf_fusion(vec_hits, bm25_hits, top_k, k=config.rrf_k)
    elif fusion == "weighted_rrf":
        # 稀疏通道按 w_max 降权（设计未指定权重取值；用同一 w_max 作对照臂）
        hits = _weighted_rrf(vec_hits, bm25_hits, top_k, k=config.rrf_k, w_b=w_max)
    elif fusion == "convex":
        alpha = config.convex_alpha if config.convex_alpha is not None else 0.5
        hits = _convex_fusion(
            vec_hits, bm25_hits, top_k,
            c_v=config.dense_center, tau_v=config.dense_temp,
            beta=config.sparse_beta, alpha=alpha,
        )
    else:  # gated（默认）
        hits = _gated_fusion(
            vec_hits, bm25_hits, top_k,
            c_v=config.dense_center, tau_v=config.dense_temp,
            beta=config.sparse_beta, w_max=w_max,
            gate_nonempty=bool(i_terms), explore=stats,
        )

    # ---- 诊断中间量（§7 逐样本归因用）：**只写 stats，不改任何返回** ----
    # 放在 hits 已定稿之后，保证对排序/返回零影响。
    stats["rel_min_score_applied"] = config.rel_min_score
    if hits:
        top1_id = hits[0][0].doc_id
        db_ids = {u.doc_id for u, _ in bm25_hits}
        stats["top1_doc_id"] = top1_id
        stats["top1_s"] = hits[0][1]
        stats["top1_in"] = (
            "both" if (top1_id in dv_ids and top1_id in db_ids)
            else "v" if top1_id in dv_ids
            else "b" if top1_id in db_ids
            else "none"
        )
        _cos_by_id = {u.doc_id: c for u, c in vec_hits}
        _bm_by_id = {u.doc_id: b for u, b in bm25_hits}
        stats["s_hat_v_top1"] = _dense_calib(
            _cos_by_id.get(top1_id, 0.0), config.dense_center, config.dense_temp
        )
        stats["s_hat_b_top1"] = _sparse_calib(
            _bm_by_id.get(top1_id, 0.0), config.sparse_beta
        )
    else:
        stats["top1_doc_id"] = ""
        stats["top1_s"] = None
        stats["top1_in"] = "none"
        stats["s_hat_v_top1"] = None
        stats["s_hat_b_top1"] = None

    _LAST_FUSION_STATS.clear()
    _LAST_FUSION_STATS.update(stats)
    return hits


def retrieve(specialty: str, query: str, top_k: int | None = None):
    """按 `config.mode` 分派检索。

    - off    → 返回空（无 RAG 基线）
    - vector → 单通道向量检索（一般 RAG）
    - hybrid → 混合检索（BM25 + 向量 + RRF）

    Returns:
        `list[tuple[KnowledgeUnit, float]]`，可能为空。
    """
    if config.mode == "off":
        return []
    if config.mode == "hybrid":
        return retrieve_hybrid(specialty, query, top_k)
    return retrieve_vector(specialty, query, top_k)


def guideline_for(specialty: str, query: str, top_k: int | None = None) -> str:
    """检索指定专科知识库，返回注入专科 Prompt 的参考文本。

    Args:
        specialty: 专科 key（如 "dermatology"）。
        query: 检索 query（通常是主诉 + 症状描述）。
        top_k: 取前几条，默认用 config.top_k。

    Returns:
        命中的知识条目拼成的文本；无结果或发生任何错误时返回空串。
    """
    try:
        hits = retrieve(specialty, query, top_k)
        text = _format_hits(
            hits, "## 参考知识（检索自知识库）", min_score=config.rel_min_score
        )
        if text:
            logger.info("RAG 命中 | specialty=%s | %d 条", specialty, len(hits))
        return text
    except Exception as exc:  # noqa: BLE001 - RAG 失败必须静默降级
        logger.warning("RAG 检索降级为空 | specialty=%s | %s", specialty, exc)
        return ""


def routing_evidence_for(query: str, top_k: int | None = None) -> str:
    """检索路由证据库，返回注入路由 Prompt 的分诊证据文本。

    路由证据库存的是「症状/图片特征 → 该去哪个专科」的证据，供主 Agent
    在做科室路由时参考，而不是纯靠模型记忆。

    Returns:
        命中的证据条目拼成的文本；无结果或发生任何错误时返回空串。
    """
    try:
        hits = retrieve(ROUTING_SPECIALTY, query, top_k)
        text = _format_hits(
            hits, "## 分诊参考证据（检索自知识库）", min_score=config.rel_min_score
        )
        if text:
            logger.info("RAG 路由证据命中 | %d 条", len(hits))
        return text
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAG 路由证据检索降级为空 | %s", exc)
        return ""


__all__ = [
    "guideline_for",
    "retrieve",
    "retrieve_hybrid",
    "retrieve_vector",
    "routing_evidence_for",
]
