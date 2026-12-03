# -*- coding: utf-8 -*-
"""症状字段值归一化的回归闸门（2026-10-01）。

每一条都对应一次**实测**故障，不是假想的防御。
证据：`_p2/_p2_repro_9702.txt`、`_p2/_p2_junk_fields.txt`（20 例端到端 + 单节点复现）。

背景：
  `symptom_extraction` 交给模型的上下文里，`【已有症状】` 段在没有历史症状时
  会被框架渲染成占位符「（尚未获取到有效症状信息）」
  （`prompts/blocks.py::_EMPTY_SYMPTOM`）。模型把这行**照抄进 `duration` 字段**——
  1/1 复现。后果不只是难看：字段**非空**，于是
  `graph/routing.should_ask_followup` 认为「持续时间已经问到了」，把该问的问题吞掉。

  同一节点还会自造**仓库里搜不到**的元描述串：
  `time_pattern="(未提及时间规律，如“每天”、“每次上火后”)"`——
  下发的 system / user / schema 三处都不含该串，属模型层行为。
  但两者都能在**契约边界**上被同一条确定性规则消掉，
  所以修在这里，而不是继续调提示词措辞（v1.0.1 已实测无效）。
"""
from __future__ import annotations

import pytest

from app.schemas.symptom import SymptomProfile

#: 20 例端到端实测中**真实出现过**的畸形值 → 期望归一化结果。
REAL_BODY_PART = [
    ("[眼睛]", "眼睛"),
    ("[右眼]眉毛", "右眼眉毛"),
    ("[大脚趾]关节处", "大脚趾关节处"),
    ("[脸]，[耳朵后面], [脖子]", "脸、耳朵后面、脖子"),
    ("[腰椎3-5节增生]，左肾", "腰椎3-5节增生、左肾"),
    ("[腰椎盘突出]压迫右腿神经", "腰椎盘突出压迫右腿神经"),
    ("[腰、椎间盘]", "腰、椎间盘"),
]

REAL_DURATION = [
    ("[一段时间]", "一段时间"),
    ("'一个星期'", "一个星期"),
    ("<数日>", "数日"),
    ("(两年)", "两年"),
    ("[16年四月]", "16年四月"),
    ("(去年12月份开始)", "去年12月份开始"),
    ("[16年四月检查出有腰突的，刚开始只是吃药睡硬板床]、[现在]",
     "16年四月检查出有腰突的、刚开始只是吃药睡硬板床、现在"),
    # —— 框架占位符被照抄：必须归零，否则追问闸门被绕过 ——
    ("(尚未获取到有效症状信息)", ""),
    ("（尚未获取到有效症状信息）", ""),
    # —— 模型自造的元描述串：必须归零 ——
    ("(未提及时间规律，如“每天”、“每次上火后”)", ""),
    ("[...]", ""),
]

#: 合法值不得被误改。
LEGIT = [
    ("body_part", "面部、颈部"),
    ("body_part", "右眼"),
    ("body_part", "大腿内侧"),
    ("body_part", "眼睛周围"),
    ("duration", "三天"),
    ("duration", "约两周"),
    ("duration", "3个星期左右"),
    ("duration", "一两个月"),
    ("severity", "轻微（可忍受）"),  # 内含成对括号，不是包裹
    ("severity", "很痛"),
    ("trend", "逐渐加重"),
    ("time_pattern", "早晨明显"),
]


@pytest.mark.parametrize(("raw", "expected"), REAL_BODY_PART)
def test_body_part_wrappers_are_stripped(raw: str, expected: str) -> None:
    assert SymptomProfile(body_part=raw).body_part == expected


@pytest.mark.parametrize(("raw", "expected"), REAL_DURATION)
def test_duration_wrappers_and_placeholders(raw: str, expected: str) -> None:
    assert SymptomProfile(duration=raw).duration == expected


@pytest.mark.parametrize(("field", "value"), LEGIT)
def test_legit_values_are_untouched(field: str, value: str) -> None:
    assert getattr(SymptomProfile(**{field: value}), field) == value


def test_placeholder_no_longer_blocks_followup_gate() -> None:
    """★ 核心回归：占位符不得再算作「已提供 duration」。

    `routing.should_ask_followup` 只看 CORE_FIELDS 是否为空串；
    修复前 `(尚未获取到有效症状信息)` 非空 ⇒ 追问被吞掉（实测 9702）。
    """
    p = SymptomProfile(body_part="[眼睛]", duration="(尚未获取到有效症状信息)",
                       symptoms=["视力低"])
    assert p.body_part == "眼睛"
    assert p.duration == ""      # ← 闸门会重新问「持续了多久」
    # 非 CORE 字段也该归零，避免脏值流进专科 Prompt 与最终回答
    assert p.time_pattern == ""


def test_list_items_are_cleaned_and_junk_dropped() -> None:
    p = SymptomProfile(
        symptoms=["['晶状体半脱位']", "[眼红]", "],", "...", "（尚未获取到有效症状信息）"],
        triggers="[发热], [畏光]",
    )
    assert p.symptoms == ["晶状体半脱位", "眼红"]
    assert p.triggers == ["发热", "畏光"]


def test_merge_prefers_cleaned_value() -> None:
    """归一化后的空串不能让位给脏值——`merge` 的非空覆盖规则依然成立。"""
    prior = SymptomProfile(body_part="面部", symptoms=["瘙痒"])
    newer = SymptomProfile(body_part="[眼睛]", duration="(尚未获取到有效症状信息)")
    merged = prior.merge(newer)
    assert merged.body_part == "眼睛"
    assert merged.duration == ""
    assert "瘙痒" in merged.symptoms


def test_summary_has_no_wrapper_or_placeholder() -> None:
    p = SymptomProfile(body_part="[眼睛]", symptoms=["['视力低']"],
                       duration="(尚未获取到有效症状信息)")
    text = p.summary()
    assert "[" not in text and "]" not in text
    assert "尚未获取到有效症状信息" not in text
    assert "部位：眼睛" in text
