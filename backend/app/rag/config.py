"""RAG 模块自己的配置（与系统 `app.config` 解耦）。

职责边界：只放 RAG 需要的东西——embedding 用谁、向量存哪、检索取几条。
**不 import `app.config`**：RAG 是一个可独立搬走的模板，它不该反过来依赖
业务系统的配置中心。

设计原则（与系统「换模型只改 .env」一致）：
    - embedding 后端：`EMBEDDER = "mock" | "bge-m3"`
    - 存储后端：`STORE = "memory" | "milvus"`
    - 检索模式：`MODE = "off" | "vector" | "hybrid"`
    换后端只改这里的环境变量，建库（indexer）与检索（retriever）代码不动。

检索模式（MODE）说明
---------------------
三值对应「论文对比实验」的三个对照组：
    - `off`    = 无 RAG（检索直接返回空，系统退化为无检索增强的基线）
    - `vector` = 一般 RAG（单通道向量检索，语义召回）
    - `hybrid` = 混合检索（BM25 关键词 + 向量语义，融合策略由 `RAG_FUSION` 决定）
这是「无 RAG vs 一般 RAG vs 混合检索」三者比对实验的总开关。

为什么默认 mock + memory
-------------------------
当前环境还没装 Milvus 和 sentence-transformers。为了让整个 RAG 链路
（建库 → 检索 → 注入）能先跑通，默认用「无需任何外部依赖」的
MockEmbedder + InMemoryStore。装上真实依赖后，把开关切过去即可。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_float_opt(name: str) -> float | None:
    """读可空浮点：空串/非法 → None（用于「空=自适应」的开关，如 alpha）。"""
    raw = _env(name)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in ("1", "true", "on", "yes", "y")


#: τ_v / β 的下界（防除零 / NaN / Inf，见设计文档 §2.6 反例 4）。
_EPS = 1e-6


#: rag 包自身目录（backend/app/rag）。
RAG_DIR = Path(__file__).resolve().parent

#: 种子知识数据文件（建库时读取）。后续可替换为真实指南语料。
DEFAULT_KNOWLEDGE_PATH = RAG_DIR / "data" / "knowledge.json"


@dataclass(frozen=True)
class RagConfig:
    """RAG 运行期配置快照。"""

    # ---- embedding ----
    embedder: str = "mock"
    #: mock 向量的维度。切真实 bge-m3 后此值无用（维度由模型决定）。
    mock_embed_dim: int = 256
    #: bge-m3 走 ollama 的 embedding 服务（模型也由 ollama 托管，权重随
    #: OLLAMA_MODELS 落盘，无需另装 torch/sentence-transformers）。
    embedder_model: str = "bge-m3"
    embedder_base_url: str = "http://127.0.0.1:11434"

    # ---- 检索模式 ----
    #: off = 无 RAG；vector = 一般 RAG（单通道向量）；hybrid = 混合检索。
    mode: str = "vector"

    # ---- 存储 ----
    store: str = "memory"
    milvus_host: str = "127.0.0.1"
    milvus_port: int = 19530
    #: 各知识库的 collection 名（含路由证据库 + 4 个专科库）。
    collections: tuple[str, ...] = field(
        default_factory=lambda: (
            "routing",
            "dermatology",
            "orthopedics",
            "ent",
            "ophthalmology",
        )
    )

    # ---- 检索 ----
    top_k: int = 3

    # ---- hybrid 融合策略（正交于 mode；mode≠hybrid 时被忽略）----
    #: rrf | weighted_rrf | convex | gated（默认 gated）。
    fusion: str = "gated"
    #: BM25 索引常驻开关（off 时回退「每请求 list_units + 重建」旧行为）。
    bm25_cache: bool = True
    #: 常驻索引 TTL（秒），到期惰性重建。
    bm25_cache_ttl: int = 300
    #: 启动预热范围：all | routing | none。
    bm25_warmup: str = "routing"
    #: convex 臂的固定 alpha；None = 自适应。
    convex_alpha: float | None = None
    #: 稀疏通道权重上界（routing 库）。CAL-1 标定 B 档锚点（2026-09）。
    sparse_wmax_routing: float = 0.60
    #: 稀疏通道权重上界（专科库）。
    sparse_wmax_specialty: float = 0.50
    #: 稠密校准中心 c_v。CAL-1 标定 B 档锚点（2026-09）。
    dense_center: float = 0.66
    #: 稠密校准温度 τ_v（≥ _EPS）。
    dense_temp: float = 0.08
    #: BM25 饱和尺度 β（≥ _EPS）。
    sparse_beta: float = 30.0
    #: 词元门控阈值 I_min。
    query_min_idf: float = 1.0
    #: RRF 平滑常数 k。
    rrf_k: int = 10
    #: _format_hits 相关性阈值（0=关，保 vector 路径不变）。
    rel_min_score: float = 0.0


# ---------------------------------------------------------------------------
# 合并检索视图（2026-09-28 五官科合并）
# ---------------------------------------------------------------------------

#: 「一个检索 key」→「实际存储的多个专科 collection」。
#:
#: 背景：眼科与耳鼻喉科在 Agent 层被合并成了 `ent_eye`（五官科），但**向量数据
#: 一个字节都没动**——Milvus 里仍然是 `rag_ent`(266 条) 与 `rag_ophthalmology`
#: (482 条) 两个 collection。`ent_eye` 在这里被声明成这两库的**并集视图**：
#: 查眼科知识仍命中眼科的向量，查耳鼻喉知识仍命中耳鼻喉的向量，两条都命中时
#: 按分数统一排序。既满足「五官科是一个知识库」的语义，又不重算任何向量。
#:
#: 为什么不物理合并成一个 collection：
#:   1. 零数据写入、零重灌、完全可回滚（删掉这张表就回到原状态）；
#:   2. `vector` 模式下与「单库 FLAT 检索」**数学等价**：同一 embedder、同一余弦
#:      度量下，并集的 top-k 必然落在「两库各自 top-k 的并集」之内，因此各取
#:      top-k 再统一排序，得到的就是精确的并集 top-k；
#:   3. 现有的检索类评测脚本（`scripts/eval_rag_channels.py`、
#:      `scripts/compare_hybrid.py`、两个 `verify_retrieval.py`）仍按物理库名
#:      工作，不必跟着改口径。
#:
#: ⚠ 合并视图只作用于**读**。建库脚本（`index_routing.py` / `index_diseasekg.py`）
#:   仍按 `unit.specialty` 的物理名写入，**不要**把 `ent_eye` 传给它们——那会
#:   新建一个空库，并与现有向量重复。
SPECIALTY_COLLECTION_GROUPS: dict[str, tuple[str, ...]] = {
    "ent_eye": ("ent", "ophthalmology"),
}


def collection_specialties(specialty: str) -> tuple[str, ...]:
    """把检索用的专科 key 展开成底层物理 collection 的专科名。

    未登记在 `SPECIALTY_COLLECTION_GROUPS` 里的 key 原样返回单元素元组，
    因此本函数对既有专科（dermatology / orthopedics / routing）完全透明。
    """
    return SPECIALTY_COLLECTION_GROUPS.get(specialty, (specialty,))


def is_grouped_specialty(specialty: str) -> bool:
    """该 key 是否是「多库合并视图」（如 ent_eye）。"""
    return specialty in SPECIALTY_COLLECTION_GROUPS


def load_config() -> RagConfig:
    """从环境变量装配 RAG 配置（带默认值，未配置也能跑）。"""
    # 检索模式做合法性校验，非法值回落 vector（避免手滑配错导致静默退化）
    raw_mode = _env("RAG_MODE", "vector").lower() or "vector"
    mode = raw_mode if raw_mode in ("off", "vector", "hybrid") else "vector"
    # 融合策略：与 mode 正交；非法值回落 gated
    raw_fusion = _env("RAG_FUSION", "gated").lower() or "gated"
    fusion = (
        raw_fusion
        if raw_fusion in ("rrf", "weighted_rrf", "convex", "gated")
        else "gated"
    )
    # 预热范围：非法值回落 routing
    raw_warmup = _env("RAG_BM25_WARMUP", "routing").lower() or "routing"
    bm25_warmup = raw_warmup if raw_warmup in ("all", "routing", "none") else "routing"
    return RagConfig(
        embedder=_env("RAG_EMBEDDER", "mock").lower() or "mock",
        mock_embed_dim=_env_int("RAG_MOCK_DIM", 256),
        embedder_model=_env("RAG_EMBED_MODEL", "bge-m3") or "bge-m3",
        embedder_base_url=_env("RAG_EMBED_BASE_URL", "http://127.0.0.1:11434")
        or "http://127.0.0.1:11434",
        mode=mode,
        store=_env("RAG_STORE", "memory").lower() or "memory",
        milvus_host=_env("RAG_MILVUS_HOST", "127.0.0.1"),
        milvus_port=_env_int("RAG_MILVUS_PORT", 19530),
        top_k=_env_int("RAG_TOP_K", 3),
        fusion=fusion,
        bm25_cache=_env_bool("RAG_BM25_CACHE", True),
        bm25_cache_ttl=max(_env_int("RAG_BM25_CACHE_TTL", 300), 0),
        bm25_warmup=bm25_warmup,
        convex_alpha=_env_float_opt("RAG_FUSION_ALPHA"),
        sparse_wmax_routing=_env_float("RAG_SPARSE_WMAX_ROUTING", 0.60),
        sparse_wmax_specialty=_env_float("RAG_SPARSE_WMAX_SPECIALTY", 0.50),
        dense_center=_env_float("RAG_DENSE_CENTER", 0.66),
        dense_temp=max(_env_float("RAG_DENSE_TEMP", 0.08), _EPS),
        sparse_beta=max(_env_float("RAG_SPARSE_BETA", 30.0), _EPS),
        query_min_idf=_env_float("RAG_QUERY_MIN_IDF", 1.0),
        rrf_k=max(_env_int("RAG_RRF_K", 10), 1),
        rel_min_score=_env_float("RAG_REL_MIN_SCORE", 0.0),
    )


#: 进程内单例配置（与系统 settings 类似，模块加载时构建一次）。
config = load_config()

__all__ = [
    "DEFAULT_KNOWLEDGE_PATH",
    "RAG_DIR",
    "SPECIALTY_COLLECTION_GROUPS",
    "RagConfig",
    "collection_specialties",
    "config",
    "is_grouped_specialty",
]
