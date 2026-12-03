"""BM25 关键词检索通道（混合检索的「关键词」一臂）。

职责边界：只做「query 与一批文档的关键词相关性打分」，不含向量化、不含
存储、不含融合。它是 `retriever.retrieve_hybrid` 的第二个检索通道，
与向量通道（语义召回）互补：

    - 向量通道：抓「同义改写」——"胸口疼" vs "心前区痛" 写法不同但一个意思
    - BM25 通道：抓「术语精确命中」——"睑缘炎""水疱"这类冷门医学术语，
      语义向量容易把它和无关词混在一起，必须靠字面精确匹配兜底

关键词通道用于术语字面命中兜底，与语义通道互补：医学主诉写法太自由，
单一语义召回会漏掉关键术语，所以再用一路词面匹配补上。

为什么用标准 BM25 而非简单子串匹配
-----------------------------------
BM25 有明确的统计学含义（IDF 让稀有术语权重更高、TF 饱和、文档长度归一），
答辩时可解释、论文可引用；比「命中几个词给几分」的启发式严谨得多。

无外部依赖
----------
中文分词用「字符 bigram」近似（不引入 jieba 等依赖，保持模板低耦合），
英文/数字按连续字母数字切词。这对「关键词精确命中」场景足够，因为
BM25 通道本就不是为了做语义，而是为了字面/术语匹配。
"""

from __future__ import annotations

import math
from collections import Counter


def tokenize(text: str) -> list[str]:
    """把文本切成词元（无外部依赖的中文近似分词）。

    规则：
        - 连续中文字符 → 按重叠 bigram 切（"带状疱疹" → 带/状/疱/疹 相邻两两组合）
        - 连续英文/数字 → 整段作为一个词元（"alt"、"38"）
        - 其余字符（标点、空白）→ 跳过

    查询与文档用同一套分词，保证能对齐。
    """
    text = (text or "").lower()
    tokens: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if "\u4e00" <= c <= "\u9fff":
            # 中文字符：与下一个中文字符组成 bigram（重叠，步长 1）
            if i + 1 < n and "\u4e00" <= text[i + 1] <= "\u9fff":
                tokens.append(text[i : i + 2])
            else:
                tokens.append(c)
            i += 1
        elif c.isalnum():
            # 英文/数字：连续字母数字作为一个词元
            j = i
            while j < n and text[j].isalnum():
                j += 1
            tokens.append(text[i:j])
            i = j
        else:
            i += 1
    return tokens


class BM25:
    """标准 BM25 检索器（Okapi BM25）。

    公式：
        score(D, Q) = Σ_{qi∈Q} IDF(qi) * f(qi,D) * (k1+1)
                      / (f(qi,D) + k1 * (1 - b + b * |D|/avgdl))
        IDF(qi) = ln((N - n(qi) + 0.5) / (n(qi) + 0.5) + 1)

    参数：k1=1.5（词频饱和）、b=0.75（文档长度归一化），均为经典默认值。

    构造参数 `keep_tokenized`：默认 False。`score()` / `score_terms()` 只依赖
    `_n_docs/_postings/_idf/_doc_len/_avgdl`，**从不读 `_tokenized`**；因此
    索引建好后把逐词元字符串丢弃（`_tokenized=None`），单库可省下约 60% 的
    常驻内存（见设计文档 §3.2）。仅调试/自省场景才需要 `True`。

    按库内 IDF 过滤查询词元见 `score(min_idf=...)` / `score_terms(terms, min_idf=...)`。
    """

    def __init__(
        self,
        docs: list[str],
        k1: float = 1.5,
        b: float = 0.75,
        keep_tokenized: bool = False,
    ) -> None:
        self.k1 = k1
        self.b = b
        tokenized = [tokenize(d) for d in docs]
        self._doc_len = [len(t) for t in tokenized]
        self._avgdl = (
            sum(self._doc_len) / len(self._doc_len) if self._doc_len else 0.0
        )
        self._n_docs = len(tokenized)

        # 倒排索引：term -> {doc_idx: 词频}
        self._postings: dict[str, dict[int, int]] = {}
        for idx, tokens in enumerate(tokenized):
            tf = Counter(tokens)
            for term, freq in tf.items():
                self._postings.setdefault(term, {})[idx] = freq

        # IDF：term 越稀有，权重越高
        self._idf: dict[str, float] = {}
        for term, postings in self._postings.items():
            n = len(postings)
            self._idf[term] = math.log((self._n_docs - n + 0.5) / (n + 0.5) + 1.0)

        # `score*` 不读逐词元列表；默认丢弃以省内存（§3.2）。保留供调试用。
        self._tokenized: list[list[str]] | None = tokenized if keep_tokenized else None

    def idf_of(self, term: str) -> float:
        """返回词元在**本库内**的 IDF（未出现过的词元返回 0.0）。

        供 F5 词元级门控 `I(q) = { t ∈ T(q) : idf(t) ≥ I_min }` 取用。
        """
        return self._idf.get(term, 0.0)

    def score(self, query: str, min_idf: float = 0.0) -> list[float]:
        """对每个文档算 BM25 分数，返回与文档等长的分数列表。

        Args:
            query: 查询串（内部用 `tokenize` 切词元）。
            min_idf: 跳过库内 `idf < min_idf` 的词元（F5 词元级门控；
                默认 0.0 ⇒ 不过滤，行为与旧版一致）。

        Returns:
            `list[float]`，`scores[i]` 是第 i 个文档的得分（query 无命中词时为 0）。
        """
        return self.score_terms(tokenize(query), min_idf=min_idf)

    def score_terms(self, terms: list[str], min_idf: float = 0.0) -> list[float]:
        """对**已切好的词元列表**打分（供门控后直接传入 `I(q)`）。

        Args:
            terms: 查询词元列表（可已被 `min_idf` 门控过滤过）。
            min_idf: 跳过库内 `idf < min_idf` 的词元。

        Returns:
            与文档等长的分数列表。
        """
        if self._n_docs == 0:
            return []
        qtf = Counter(terms)

        scores = [0.0] * self._n_docs
        for term, q_freq in qtf.items():
            idf = self._idf.get(term, 0.0)
            if idf < min_idf:
                continue
            postings = self._postings.get(term)
            if not postings:
                continue
            for doc_idx, f in postings.items():
                dl = self._doc_len[doc_idx]
                norm = 1.0 - self.b + self.b * (dl / self._avgdl if self._avgdl else 0.0)
                numerator = f * (self.k1 + 1.0)
                denominator = f + self.k1 * norm
                scores[doc_idx] += idf * q_freq * (numerator / denominator)
        return scores


__all__ = ["BM25", "tokenize"]
