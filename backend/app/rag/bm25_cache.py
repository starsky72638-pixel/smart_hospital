"""BM25 索引常驻内存缓存（工程加速，对应设计文档 §3 / §6.3）。

职责边界
--------
为每个专科维护一份**可复用的** `BM25` 索引 + 与之逐行对应的
`KnowledgeUnit` 列表，把 `retrieve_hybrid` 里「每请求 `list_units` + 重建
BM25」的 O(corpus) 成本，摊薄到「一次性构建」上；检索时只做 `score()`
（毫秒级）。

缓存键与失效
------------
`CacheKey = (specialty, corpus_fingerprint, store_backend)`：

- `corpus_fingerprint` **首选**读 `backend/app/rag/.corpus_stamp.json`
  （`indexer` 建库后写入，运行时只读这个小文件，微秒级）；
  缺失时**兜底**用 `store.count(specialty)` 并 `logger.warning`
  （count 无法察觉"同数量内容被改"，故仅开发期可接受）。
  **P1-D1-d 自愈**：`selfheal_stamp()` 会在重建路径上按实际条数补齐 stamp，
  使「条数变更」重新变为可察觉（只读库、不重算向量；详见该方法 docstring）。
- TTL 到期（`RAG_BM25_CACHE_TTL`）→ 惰性重建。
- `invalidate(specialty)` / `invalidate()` → 显式失效。

并发安全
--------
`BM25` 对象构建后不可变、`score*` 是只读纯函数 ⇒ 并发读安全。
构建路径用**双重检查锁**（`threading.Lock`）：无锁读 → miss 加锁 → 二次检查
→ 构建，保证同一库同时只跑一次构建。

「永不抛异常」
--------------
本模块所有对外方法内部 `try/except`：构建/get 失败一律返回 `None`，
由调用方（`retriever`）回退「每请求重建」的旧行为——服从
`retriever.py` 的「RAG 失败必须静默降级」铁律，绝不因缓存问题让问诊崩掉。

关于 `unit_text`
----------------
`unit_text(unit)`（keywords 拼接两遍以抬高术语权重）原先定义在
`retriever._doc_text`。为让索引构建（本模块）与回退路径（retriever）**共用
同一份**「文档文本」口径，将其上移到本模块；`retriever` 通过
`from app.rag.bm25_cache import unit_text` 复用，并保留 `_doc_text` 别名以免
破坏既有脚本（`scripts/compare_hybrid.py` 曾直接 import 该私有名）。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from app.logging_config import get_logger
from app.rag.bm25 import BM25
from app.rag.config import RAG_DIR, config
from app.rag.milvus_contect import get_store
from app.rag.schema import KnowledgeUnit

logger = get_logger(__name__)

#: 语料指纹文件（`indexer` 建库后写入）。
STAMP_PATH = RAG_DIR / ".corpus_stamp.json"


def unit_text(unit: KnowledgeUnit) -> str:
    """把一条知识单元渲染成 BM25 的「文档文本」。

    keywords 拼接两遍，让医学术语在关键词通道里权重更高——这正是混合检索
    里关键词通道的核心价值：冷门术语靠字面精确命中，不能被 content 稀释。
    """
    parts = [unit.title, unit.content]
    if unit.keywords:
        parts.append(" ".join(unit.keywords))
        parts.append(" ".join(unit.keywords))
    return " ".join(p for p in parts if p)


@dataclass
class BM25Index:
    """某专科库的一份常驻索引快照（不可变使用）。"""

    bm25: BM25
    units: list[KnowledgeUnit]
    doc_ids: list[str]
    key: tuple
    built_at: float
    n_units: int


class BM25Cache:
    """按专科缓存 BM25 索引（双重检查锁 + TTL + 语料指纹校验）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, BM25Index] = {}
        # 「stamp 缺失」的首次告警去重（避免热路径每请求刷日志）。
        # 独立于构建锁 `_lock`，因为 `_fingerprint` 会在持锁路径内被调用。
        self._warn_lock = threading.Lock()
        self._warned_no_stamp: set[str] = set()

    # ---- 语料指纹 ----

    def _warn_stamp_once(self, specialty: str, reason: str) -> None:
        """stamp 不可用（缺失/损坏）时，每个专科**首次**告警一次。"""
        with self._warn_lock:
            if specialty in self._warned_no_stamp:
                return
            self._warned_no_stamp.add(specialty)
        logger.warning(
            "语料 stamp 不可用（%s），退化为 TTL/count 兜底"
            "（同数量内容变更无法察觉；由真实建库脚本写入 stamp 可消除）| "
            "specialty=%s | 原因=%s",
            STAMP_PATH,
            specialty,
            reason,
        )

    # ---- stamp 自愈（P1-D1-d）----

    def selfheal_stamp(self, specialties: list[str] | None = None) -> dict[str, int]:
        """**stamp 缺失/不全时补齐**：按当前库实际条数补写语料指纹。

        背景（P1-D1-d）
        --------------
        实测 `backend/app/rag/.corpus_stamp.json` **不存在** —— 两个真实建库
        脚本虽然都调了 `write_stamp`，但历史上从未成功落盘（脚本跑的是加
        stamp 之前的版本，或 stamp 被清理后未重建）。后果：`_fingerprint()`
        永远走 `count:` 兜底，而 count **只反映条数** ⇒
        **「改一条内容但不改条数」的语料变更无法被察觉**，BM25 缓存会静默
        返回过期索引（仅在 `RAG_MODE=hybrid` 下有实际影响）。

        处置原则（严守 P1-D1 边界）
        --------------------------
        - **不重算任何 Embedding、不碰 Milvus 任何数据**：只 `count()` 读一个
          数字 + 落一个小 JSON，全程只读库、零写入向量库；
        - **只补「条数」这一层信号**：`sha1` 无法凭空恢复（源 JSON 未变时
          可算，但那是「重建」语义），故补出来的条目**明确标注**为自愈产物，
          不冒充建库指纹 —— 它能把「条数变了」这类变更恢复成**可察觉**，
          但「同条数改内容」仍需真实重建才可察觉。这是**能力上限的诚实声明**；
        - **绝不抛异常**：任何失败只 warning，绝不影响检索（服从本模块铁律）。

        Args:
            specialties: 要补齐的专科 key 列表；None = `config.collections`
                全量（含 routing + 4 专科库）。

        Returns:
            `{specialty: 补写的条数}`；失败的专科不出现在结果里。
        """
        healed: dict[str, int] = {}
        names = list(specialties) if specialties else list(config.collections)
        # 读回已有条目（可能只缺一部分专科），合并写、不覆盖其它专科
        stamp: dict = {}
        try:
            if STAMP_PATH.is_file():
                loaded = json.loads(STAMP_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    stamp = loaded
        except Exception:  # noqa: BLE001 - 损坏则整体重写
            stamp = {}

        try:
            store = get_store()
        except Exception as exc:  # noqa: BLE001 - 拿不到 store 就整批放弃
            logger.warning("stamp 自愈失败（取 store 失败）| %s", exc)
            return healed

        for name in names:
            if name in stamp:
                continue  # 已有真实建库指纹，不覆盖
            try:
                n = store.count(name)
            except Exception as exc:  # noqa: BLE001 - 单库失败不影响其它库
                logger.warning("stamp 自愈：count 失败 | specialty=%s | %s", name, exc)
                continue
            if not isinstance(n, int) or n <= 0:
                continue  # 空库/未知不写（避免把 0 条当成有效指纹）
            stamp[name] = {
                "n": n,
                "sha1": f"selfheal-no-source:{n}",
                "built_at": datetime.now(timezone.utc).isoformat(),
                "note": "自愈补写：仅条数信号（未重算向量/未读源 JSON）",
            }
            healed[name] = n

        if healed:
            try:
                STAMP_PATH.write_text(
                    json.dumps(stamp, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                logger.info("语料 stamp 已自愈补齐 | %s", healed)
            except Exception as exc:  # noqa: BLE001 - 写失败不影响检索
                logger.warning("stamp 自愈写入失败 | %s", exc)
                return {}
        return healed

    def _fingerprint(self, specialty: str, *, allow_count: bool = True) -> str | None:
        """返回该专科库的语料指纹。

        Args:
            allow_count: 是否允许在 stamp 缺失时用 `store.count()` 兜底。
                **热路径必须传 False**（count 是一次全量 `query`，routing 库
                实测 ~17ms/次）；只有在真正需要重建（cache miss/过期/首次）
                时才传 True。stamp 缺失且 `allow_count=False` 时返回 `None`，
                表示「无廉价变更信号，交由 TTL 兜底」。

        优先级：`.corpus_stamp.json`（微秒级）→（可选）`store.count` 兜底。
        """
        # 1) 首选：读建库时写入的 .corpus_stamp.json（微秒级，不碰 Milvus）
        try:
            if STAMP_PATH.is_file():
                data = json.loads(STAMP_PATH.read_text(encoding="utf-8"))
                entry = data.get(specialty)
                if entry:
                    return f"stamp:{entry.get('n')}:{entry.get('sha1')}"
        except Exception as exc:  # noqa: BLE001 - stamp 损坏则落兜底
            self._warn_stamp_once(specialty, f"读取失败: {exc}")

        if not allow_count:
            # 热路径：无廉价变更信号 ⇒ 只告警一次并交由 TTL 兜底。
            self._warn_stamp_once(specialty, "缺失")
            return None

        # 2) 兜底：store.count（无法察觉同数量内容变更，仅开发期可接受）
        self._warn_stamp_once(specialty, "缺失（重建路径）")
        n: int | str = "?"
        try:
            n = get_store().count(specialty)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "语料 fingerprint 兜底 count 失败 | specialty=%s | %s", specialty, exc
            )
        return f"count:{n}"

    # ---- 构建 ----

    def _build(self, specialty: str, key: tuple) -> BM25Index | None:
        """真正构建一份索引；任何失败返回 None（调用方回退旧行为）。"""
        try:
            units = get_store().list_units(specialty)
            if not units:
                return None
            t0 = time.perf_counter()
            # keep_tokenized=False：score* 不读逐词元列表，省约 60% 常驻内存（§3.2）
            bm25 = BM25([unit_text(u) for u in units], keep_tokenized=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "BM25 索引构建完成 | specialty=%s | n=%d | %.0fms",
                specialty,
                len(units),
                elapsed_ms,
            )
            return BM25Index(
                bm25=bm25,
                units=units,
                doc_ids=[u.doc_id for u in units],
                key=key,
                built_at=time.time(),
                n_units=len(units),
            )
        except Exception as exc:  # noqa: BLE001 - 构建失败必须静默降级
            logger.warning("BM25 索引构建失败 | specialty=%s | %s", specialty, exc)
            return None

    # ---- 公开接口 ----

    @staticmethod
    def _still_valid(cached: BM25Index | None, specialty: str, store_backend: str,
                     stamp_fp: str | None) -> bool:
        """判断已有条目是否仍可直接复用。

        - TTL 未过；且
        - stamp 缺失（`stamp_fp is None`，无廉价变更信号 ⇒ 信任 TTL）或
          stamp 与条目 key 一致。
        """
        if cached is None:
            return False
        if (time.time() - cached.built_at) >= config.bm25_cache_ttl:
            return False
        if stamp_fp is None:
            return True
        return cached.key == (specialty, stamp_fp, store_backend)

    def get(self, specialty: str) -> BM25Index | None:
        """取该专科的常驻索引；命中且未过期返回，否则（惰性）重建。

        热路径只做**廉价的 stamp 校验**（µs 级）；`count()` 兜底与 BM25 重建
        都只在 miss/过期时发生，避免每请求付出 ~17ms 的 `count()` 代价。

        Returns:
            `BM25Index`；构建失败或语料为空时返回 `None`（调用方回退旧行为）。
        """
        try:
            backend = config.store

            # 无锁快读：stamp-only 校验（若 stamp 缺失则信任 TTL）
            cached = self._store.get(specialty)
            if self._still_valid(
                cached, specialty, backend, self._fingerprint(specialty, allow_count=False)
            ):
                return cached

            # 双重检查锁：同一库同时只允许一次构建
            with self._lock:
                cached = self._store.get(specialty)
                if self._still_valid(
                    cached, specialty, backend,
                    self._fingerprint(specialty, allow_count=False),
                ):
                    return cached
                # 真正需要重建时，才允许 count() 兜底解析完整指纹
                key = (specialty, self._fingerprint(specialty, allow_count=True), backend)
                idx = self._build(specialty, key)
                if idx is not None:
                    self._store[specialty] = idx
                return idx
        except Exception as exc:  # noqa: BLE001 - 任何失败都降级为 None
            logger.warning(
                "BM25 缓存 get 失败，回退每请求重建 | specialty=%s | %s", specialty, exc
            )
            return None

    def invalidate(self, specialty: str | None = None) -> None:
        """失效指定专科（None 表示全部）。"""
        with self._lock:
            if specialty is None:
                self._store.clear()
            else:
                self._store.pop(specialty, None)

    def warmup(self, names: list[str], *, heal: bool = True) -> None:
        """预热给定专科的索引（供启动后台预热；忽略单个失败）。

        P1-D1-d：预热前先尝试自愈 stamp。**必须放在构建之前**——若在构建
        之后补 stamp，指纹会从 `count:N` 变成 `stamp:N:...`，缓存 key 立即
        失配，会白白触发一次多余重建（实测踩过）。放在构建前，本次构建就直接
        吃到 `stamp:` 指纹，且后续所有 `get()` 都能命中。

        自愈本身只读库、不重算向量；失败只 warning（`selfheal_stamp` 内部
        已兜底），绝不影响预热与检索。

        Args:
            names: 要预热的专科 key。
            heal: 是否在预热前自愈 stamp（测试可关，生产保持默认 True）。
        """
        if heal:
            try:
                self.selfheal_stamp(names)
            except Exception:  # noqa: BLE001 - 自愈失败绝不影响预热
                pass
        for name in names:
            self.get(name)


#: 进程内单例缓存（与 `config` 同为模块级单例）。
bm25_cache = BM25Cache()


__all__ = ["BM25Cache", "BM25Index", "STAMP_PATH", "bm25_cache", "unit_text"]