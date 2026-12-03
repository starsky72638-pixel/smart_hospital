# -*- coding: utf-8 -*-
"""混合集配额抽样回归测试。

锁死两个已修缺陷，防止回退：
  1) `sample_quota` 在「某分层条目少于均分配额」时必须补齐到 min(want, len(pool))，
     而不是静默少给（历史：val triage 该拿 960 只拿到 862）。
  2) 缺口回补（vision 库存不足时把余量让给文本任务）必须**不超发**，
     且只在未入集样本里补抽（历史：实得 29116 > 目标 24000）。
"""
from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

FT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FT_ROOT / "scripts"))

from build_sft_dataset import sample_quota  # noqa: E402


def _pool(spec: dict[str, int], prefix: str = "b") -> list[dict]:
    """构造 {label: n} 的池子，元素带唯一 id 与 label。"""
    out = []
    for lab, n in spec.items():
        for i in range(n):
            out.append({"id": f"{prefix}-{lab}-{i}", "labels": [lab]})
    return out


def _keyfn(r: dict) -> str:
    return "+".join(r["labels"]) or "NEG"


# ---------------------------------------------------------------- 1) 精确条数
def test_returns_exact_want_when_pool_large():
    pool = _pool({"a": 5000, "b": 5000})
    got = sample_quota(pool, 300, _keyfn, seed=42)
    assert len(got) == 300
    assert len({r["id"] for r in got}) == 300


def test_returns_whole_pool_when_want_ge_len():
    pool = _pool({"a": 10, "b": 5})
    assert len(sample_quota(pool, 15, _keyfn, seed=42)) == 15
    assert len(sample_quota(pool, 999, _keyfn, seed=42)) == 15


def test_short_bucket_is_topped_up():
    """核心回归：稀有层条目 << 均分配额，仍需凑满 want。"""
    # 6 层，均分配额 = 960/6 = 160，但最后两层各只有 60 / 2 条
    pool = _pool({"L1": 900, "L2": 900, "L3": 900, "L4": 900, "L5": 60, "L6": 2})
    got = sample_quota(pool, 960, _keyfn, seed=7)
    assert len(got) == 960, f"分层补齐失效：只取到 {len(got)} 条"
    assert len({r["id"] for r in got}) == 960


def test_short_bucket_capped_by_pool_size():
    """池子总量不足时，返回量 = 池子大小（不报错、不重复）。"""
    pool = _pool({"L1": 100, "L2": 3})
    got = sample_quota(pool, 500, _keyfn, seed=7)
    assert len(got) == 103


def test_all_layers_represented_when_possible():
    pool = _pool({"L1": 50, "L2": 50, "L3": 50, "L4": 50})
    got = sample_quota(pool, 100, _keyfn, seed=1)
    c = Counter(r["labels"][0] for r in got)
    assert set(c) == {"L1", "L2", "L3", "L4"}
    assert sum(c.values()) == 100


def test_deterministic_for_same_seed():
    pool = _pool({"a": 1000, "b": 20, "c": 1000})
    a = sample_quota(pool, 400, _keyfn, seed=42)
    b = sample_quota(pool, 400, _keyfn, seed=42)
    assert [r["id"] for r in a] == [r["id"] for r in b]
    c = sample_quota(pool, 400, _keyfn, seed=43)
    assert [r["id"] for r in c] != [r["id"] for r in a]


# ---------------------------------------------------------------- 2) 缺口回补
def _deficit_fill(records, target, seed=42):
    """复刻 build_sft_dataset.py 的缺口回补逻辑（与主流程保持同一算法）。"""
    taken, mix = {}, []
    for name, pool in records.items():
        want = min(target[name], len(pool))
        taken[name] = want
        mix += sample_quota(pool, want, _keyfn, seed + 7)
    deficit = sum(target.values()) - len(mix)
    if deficit > 0:
        donors = [n for n in records if taken.get(n, 0) < len(records[n])]
        while deficit > 0 and donors:
            progressed = False
            share = max(1, -(-deficit // len(donors)))
            for name in list(donors):
                if deficit <= 0:
                    break
                room = len(records[name]) - taken[name]
                if room <= 0:
                    continue
                step = min(deficit, share, room)
                existing = {r["id"] for r in mix}
                pool_left = [r for r in records[name] if r["id"] not in existing]
                extra = sample_quota(pool_left, step, _keyfn, seed + 11)
                if extra:
                    mix += extra
                    taken[name] += len(extra)
                    deficit -= len(extra)
                    progressed = True
            if not progressed:
                break
    return mix


def test_deficit_fill_does_not_overshoot():
    """核心回归：vision 库存不足时，回补后总量 == 目标，不得超发。"""
    records = {
        "vision": _pool({"v": 2396}, "v"),
        "consult": _pool({"c": 368731}, "c"),
        "triage": _pool({"t": 103628}, "t"),
    }
    target = {"vision": 4800, "consult": 9600, "triage": 9600}
    mix = _deficit_fill(records, target)
    assert len(mix) == 24000, f"总量超发/欠发：实得 {len(mix)}，目标 24000"
    assert len({r["id"] for r in mix}) == 24000, "出现重复样本"


def test_deficit_fill_balances_donors():
    """回补在捐赠者间均分，不应把全部缺口压给第一个任务。"""
    records = {"vision": _pool({"v": 100}, "v"),
               "consult": _pool({"c": 10000}, "c"),
               "triage": _pool({"t": 10000}, "t")}
    target = {"vision": 4000, "consult": 8000, "triage": 8000}
    mix = _deficit_fill(records, target)
    c = Counter(r["task"] if "task" in r else r["labels"][0] for r in mix)
    assert len(mix) == 20000
    # vision 只有 100，缺口 3900 应由 consult / triage 大致各半承担
    assert abs(c["c"] - c["t"]) <= 2, f"捐赠不均：{dict(c)}"


def test_deficit_fill_gives_up_gracefully_when_stock_short():
    """所有任务库存都不足时，返回全部库存且不报错。"""
    records = {"vision": _pool({"v": 10}, "v"),
               "consult": _pool({"c": 20}, "c"),
               "triage": _pool({"t": 30}, "t")}
    target = {"vision": 4000, "consult": 8000, "triage": 8000}
    mix = _deficit_fill(records, target)
    assert len(mix) == 60
    assert len({r["id"] for r in mix}) == 60


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
