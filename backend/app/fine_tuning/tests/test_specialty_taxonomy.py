# -*- coding: utf-8 -*-
"""专病映射表（方案 A）完备性与合法性单测。

运行：
    python -m unittest discover -s tests -v
    python tests/test_specialty_taxonomy.py      # 等价

覆盖的断言：
1. 映射值合法性 —— 全部映射值必须是四专科中文名之一；
2. 两张表不相交 —— 映射表与负样本表无同名条目；
3. 语料完备性 —— `data/text/label_3*.decon.csv` 里出现的**全部**专病名都已登记
   （映射表 ∪ 负样本表）。新增专病名而未登记时本测试失败，
   以确保该专病名不会被静默归入负样本池；
4. 查询函数一致性 —— `map_disease_keys()` 对映射项返回唯一 key、对负样本返回空列表；
5. 规模回归 —— 映射 36 项、负样本 85 项，防止后续编辑误删条目。

语料文件缺失时对应测试 **skip**（明确报出跳过原因），不记为通过。
"""
from __future__ import annotations

import csv
import importlib.util
import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
FT_ROOT = TESTS_DIR.parent
TAXONOMY_SRC = FT_ROOT / "configs" / "specialty_taxonomy.py"
TEXT_DIR = FT_ROOT / "data" / "text"
DISEASE_CSVS = ("label_3_train.decon.csv", "label_3_verylite_train.decon.csv")


def _load_taxonomy():
    spec = importlib.util.spec_from_file_location("_t_taxonomy", TAXONOMY_SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


TAX = _load_taxonomy()
VALID_SPECIALTIES = set(TAX.CN_TO_KEY)


def corpus_disease_names() -> set[str]:
    """从去污染后的 label_3 语料中取出全部专病名（标签列取自 `*_word`）。"""
    names: set[str] = set()
    for fn in DISEASE_CSVS:
        p = TEXT_DIR / fn
        if not p.exists():
            continue
        with p.open(encoding="utf-8-sig", newline="") as fh:
            rd = csv.DictReader(fh)
            cols = [c for c in (rd.fieldnames or []) if c.endswith("_word")]
            if not cols:
                continue
            col = cols[0]
            for row in rd:
                v = (row.get(col) or "").strip()
                if v:
                    names.add(v)
    return names


class TestTaxonomyValues(unittest.TestCase):
    def test_map_values_are_valid_specialties(self):
        """映射值必须落在四专科内（防止写成「风湿免疫科」等表外科室）。"""
        bad = {k: v for k, v in TAX.DISEASE_TO_SPECIALTY.items() if v not in VALID_SPECIALTIES}
        self.assertEqual(bad, {}, f"以下映射值不是四专科之一：{bad}")

    def test_no_overlap_between_tables(self):
        """同一专病名不得同时出现在映射表与负样本表。"""
        overlap = set(TAX.DISEASE_TO_SPECIALTY) & set(TAX.NON_SPECIALTY_DISEASES)
        self.assertEqual(overlap, set(), f"两表重叠：{sorted(overlap)}")

    def test_no_blank_keys_or_values(self):
        """键与值都不允许空白串。"""
        for k, v in TAX.DISEASE_TO_SPECIALTY.items():
            self.assertTrue(k and k.strip(), "存在空键")
            self.assertTrue(v and v.strip(), f"「{k}」映射值为空")

    def test_cn_to_key_covers_four_specialties(self):
        """中文名→key 索引必须恰好覆盖四专科。"""
        self.assertEqual(set(TAX.CN_TO_KEY), VALID_SPECIALTIES)
        self.assertEqual(set(TAX.KEY_TO_CN.values()), VALID_SPECIALTIES)
        self.assertEqual(len(TAX.KEY_ORDER), 4)


class TestMapDiseaseKeys(unittest.TestCase):
    def test_mapped_items_return_single_key(self):
        for name, cn in TAX.DISEASE_TO_SPECIALTY.items():
            keys = TAX.map_disease_keys(name)
            self.assertEqual(len(keys), 1, f"「{name}」应返回 1 个 key，实际 {keys}")
            self.assertEqual(keys[0], TAX.CN_TO_KEY[cn])

    def test_negative_items_return_empty(self):
        for name in TAX.NON_SPECIALTY_DISEASES:
            self.assertEqual(TAX.map_disease_keys(name), [],
                             f"负样本「{name}」不应映射到专科")

    def test_unknown_name_returns_empty(self):
        self.assertEqual(TAX.map_disease_keys("不存在的专病名XYZ"), [])
        self.assertEqual(TAX.map_disease_keys(""), [])
        self.assertEqual(TAX.map_disease_keys(None), [])

    def test_is_registered(self):
        sample = next(iter(TAX.DISEASE_TO_SPECIALTY))
        neg = next(iter(TAX.NON_SPECIALTY_DISEASES))
        self.assertTrue(TAX.is_registered(sample))
        self.assertTrue(TAX.is_registered(neg))
        self.assertFalse(TAX.is_registered("不存在的专病名XYZ"))


class TestCorpusCoverage(unittest.TestCase):
    """完备性核心：语料里出现过的每个专病名都必须已登记。"""

    def test_every_corpus_disease_is_registered(self):
        names = corpus_disease_names()
        if not names:
            self.skipTest(f"语料不存在或为空（查找 {[str(TEXT_DIR / f) for f in DISEASE_CSVS]}），"
                          "完备性未被验证")
        missing = sorted(names - TAX.all_registered())
        self.assertEqual(
            missing, [],
            f"以下 {len(missing)} 个专病名未登记，将被静默归入负样本：{missing}")

    def test_registered_names_all_appear_in_corpus(self):
        """反向检查：表里有、语料里没有的条目（可能是拼写漂移）。"""
        names = corpus_disease_names()
        if not names:
            self.skipTest("语料不存在，反向覆盖未验证")
        extra = sorted(TAX.all_registered() - names)
        self.assertEqual(extra, [], f"已登记但在语料中未出现（疑拼写漂移）：{extra}")

    def test_mapped_disease_yields_positive_in_corpus(self):
        """抽查：语料中确有映射类专病名的行（证明映射能真正解锁正样本）。"""
        names = corpus_disease_names()
        if not names:
            self.skipTest("语料不存在，未验证")
        mapped_present = sorted(names & set(TAX.DISEASE_TO_SPECIALTY))
        self.assertTrue(mapped_present,
                        "语料中未发现任何映射类专病名，映射表可能口径不符")


class TestScaleRegression(unittest.TestCase):
    def test_expected_counts(self):
        self.assertEqual(len(TAX.DISEASE_TO_SPECIALTY), 36, "映射表条目数变化，需同步更新报告")
        self.assertEqual(len(TAX.NON_SPECIALTY_DISEASES), 85, "负样本表条目数变化")
        self.assertEqual(len(TAX.all_registered()), 121)

    def test_per_specialty_counts(self):
        s = TAX.coverage_summary()["by_specialty"]
        self.assertEqual(s, {"皮肤科": 20, "骨科": 6, "耳鼻喉科": 6, "眼科": 4})


if __name__ == "__main__":
    unittest.main(verbosity=2)
