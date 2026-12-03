# -*- coding: utf-8 -*-
"""去污染「交叉比对」口径的回归单测。

保护的不变量
------------
`finetune_guard.scan_corpus` 与 `decontaminate.py` 必须对
「语料字段 的归一化文本」与「评测集三张指纹表」做 **3×3 交叉比对**，
而不是只比同名字段（`titles`↔`title`、`infos`↔`desc`）。

背景（实测）：`label_1_train` 第 118711 行、`label_3_train` 第 113007 行的 `infos`
归一化后恰等于评测样本 4597 的 `title`+`patient_desc` 拼接（joined 指纹）。
只比同名字段时该行**不命中**，泄漏文本会进入 SFT 训练集；改为交叉比对后命中。

本测试用**合成 CSV** 覆盖该场景：临时文件写在系统 temp 目录，不触碰任何真实语料。

运行：
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
FT_ROOT = TESTS_DIR.parent
PROJ_ROOT = FT_ROOT.parents[2]
GUARD_PATH = PROJ_ROOT / "scripts" / "finetune_guard.py"


def _load_guard():
    spec = importlib.util.spec_from_file_location("_t_guard", GUARD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


G = _load_guard()


def _first_eval_row(limit: int = 500) -> tuple[str, str, str]:
    """取评测集中第一条 title/patient_desc 都非空且互不包含的样本。"""
    with open(G.TESTDATA, encoding=G.detect_encoding(G.TESTDATA), newline="") as f:
        for r in csv.DictReader(f):
            ti = (r.get("title") or "").strip()
            de = (r.get("patient_desc") or "").strip()
            if len(ti) >= 6 and len(de) >= 20 and ti not in de:
                return str(r["sample_id"]).strip(), ti, de
            limit -= 1
            if limit <= 0:
                break
    raise unittest.SkipTest("评测集内未找到合适的样本，跳过")


def _scan(rows: list[tuple[str, str]]) -> dict:
    """把 (titles, infos) 写成临时 CSV 后交给守卫扫描。"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "probe.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["titles", "infos", "labels_3_word"])
            for ti, inf in rows:
                w.writerow([ti, inf, "探针"])
        return G.scan_corpus(p)


class TestCrossScopeDetection(unittest.TestCase):
    def test_detect_when_infos_equals_eval_joined(self):
        """① 语料 infos == 评测 title+desc 拼接（joined 指纹）——同名字段口径的盲区。"""
        sid, ti, de = _first_eval_row()
        infos = f"{ti} {de}"                       # 空格连接，norm 后等于 joined 的 norm
        st = _scan([("无关标题", infos)])
        self.assertEqual(st["hit_rows"], 1,
                         f"漏检：infos 与评测[{sid}]的 title+desc 拼接同形，应判为泄漏")

    def test_detect_when_infos_equals_eval_desc(self):
        """② 语料 infos == 评测 patient_desc（同名字段，基线能力不能被破坏）。"""
        sid, _ti, de = _first_eval_row()
        st = _scan([("无关标题", de)])
        self.assertEqual(st["hit_rows"], 1, f"漏检：infos 等于评测[{sid}]的 desc")

    def test_detect_when_titles_equals_eval_title(self):
        """③ 语料 titles == 评测 title。"""
        sid, ti, _de = _first_eval_row()
        st = _scan([(ti, "无关描述")])
        self.assertEqual(st["hit_rows"], 1, f"漏检：titles 等于评测[{sid}]的 title")

    def test_detect_when_titles_equals_eval_desc(self):
        """④ 语料 titles == 评测 desc（另一种交叉组合）。"""
        sid, _ti, de = _first_eval_row()
        st = _scan([(de, "无关描述")])
        self.assertEqual(st["hit_rows"], 1, f"漏检：titles 等于评测[{sid}]的 desc")

    def test_joined_field_still_detected(self):
        """⑤ titles+infos 拼接命中（原有 joined 口径保持有效）。"""
        sid, ti, de = _first_eval_row()
        st = _scan([(ti, de)])
        self.assertEqual(st["hit_rows"], 1, f"漏检：joined 口径失效（评测[{sid}]）")

    def test_unrelated_text_not_flagged(self):
        """⑥ 反例：无关文本不得被误判（防假阳性）。"""
        st = _scan([("今天早饭吃了两个包子喝了一碗粥", "昨晚睡眠质量一般般没什么特别的")])
        self.assertEqual(st["hit_rows"], 0, "假阳性：无关文本被判为泄漏")

    def test_empty_fields_not_flagged(self):
        """⑦ 反例：空字段不得被误判。"""
        st = _scan([("", ""), ("", "短")])
        self.assertEqual(st["hit_rows"], 0, "假阳性：空/极短字段被判为泄漏")


if __name__ == "__main__":
    unittest.main(verbosity=2)
