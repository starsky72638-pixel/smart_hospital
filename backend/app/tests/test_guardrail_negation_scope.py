"""回归：否定词与关键词之间夹修饰语时，不应判成命中。

背景（2026-10-03 黄金演示案例实跑发现）
=====================================
骨科 X 光片的读数由多模态模型生成，放射学表述几乎总是「否定词 + 程度修饰 + 征象词」：

    骨皮质连续性正常，未见明显骨折征象。
    未见明确骨折线。
    无明显骨折。

`screen_input(..., extra_text=...)` 会把这些读数并入扫描文本
（`graph/nodes.py::risk_screening` 把 `media.observation` 拼成 extra_text），
于是 `severe_trauma` 的 `骨折` 命中 ⇒ 判 Level 4 ⇒ `emergency_response` 短路
**全部专科**，用户只收到「请立刻前往急诊」，而图上的结论其实是「未见骨折」。

根因：`_is_negated` 只看紧邻关键词前 `_NEGATION_WINDOW=4` 个字符是否
**以**否定词结尾（`window.endswith(prefix)`）。`未见骨折` 的窗口是 `"未见"`，
以「见」结尾 ⇒ 前缀检查不成立 ⇒ 判为阳性。修饰语「明显」「明确」「异常」等
一旦插在否定词与关键词之间，否定就完全失效。

⚠ 「否定只在就近生效」这条既有约束必须保住
------------------------------------------
`test_affirmative_after_negation_still_flagged` 要求
「之前没有胸痛，今天突然胸痛得厉害」仍判急症。
所以修复方向是**限定否定词的管辖跨度**（同一小句内、且中间只允许程度/性质修饰词），
而不是把窗口一味放大——放大到整句会让「没有胸痛，现在胸痛」重新变成漏判。
"""

from __future__ import annotations

import pytest

from app.safety.guardrail import RiskLevel, screen_input

#: 放射学/影像读数的典型否定句式。全部来自真实模型输出或标准报告写法。
REASSURING_READS = [
    "图 1：[骨皮质连续性正常，未见明显骨折征象。]",
    "图 1：[未见明显骨折。]",
    "图 1：[未见明确骨折线。]",
    "图 1：[无明显骨折。]",
    "图 1：[未见明显畸形。]",
    "图 1：[骨骼形态正常，无畸形。]",
]


class TestNegationWithModifier:
    """否定词与关键词之间夹程度/性质修饰语 —— 仍是阴性。"""

    @pytest.mark.parametrize("text", REASSURING_READS)
    def test_reassuring_read_is_not_emergency(self, text: str) -> None:
        screening = screen_input("肩膀疼了三个多月", extra_text=text)
        assert not screening.is_emergency, f"{text!r} 被误判为急症：{screening.describe()}"

    @pytest.mark.parametrize("text", REASSURING_READS)
    def test_reassuring_read_not_flagged_in_plain_text(self, text: str) -> None:
        screening = screen_input(text)
        assert not screening.is_emergency, f"{text!r} 被误判为急症：{screening.describe()}"

    def test_negation_prefix_adjacent_still_works(self) -> None:
        """既有的紧邻否定不能回归。"""
        for text in ("未见骨折", "无明显骨折", "没有骨折", "不是骨折", "无畸形"):
            assert not screen_input(text).is_emergency, text


class TestNegationScopeStillBounded:
    """反过来：否定不能因为窗口变大而跨小句免责。"""

    def test_affirmative_after_negation_in_other_clause(self) -> None:
        screening = screen_input("之前没有骨折，今天摔了以后骨折了")
        assert screening.is_emergency

    def test_affirmative_after_negation_same_reading(self) -> None:
        """同一段落里先否定后肯定 ⇒ 必须仍判阳性。"""
        screening = screen_input(
            "肩膀疼", extra_text="图 1：[未见明显骨折征象，但远端见骨折线。]"
        )
        assert screening.is_emergency

    def test_positive_finding_unchanged(self) -> None:
        """阳性读数（真阳性）绝不能因为本次改动被放过。"""
        assert screen_input("肩膀疼", extra_text="图 1：[肱骨、尺桡骨干见异常增浓影，建议骨折可能。]").is_emergency

    def test_no_false_negative_on_plain_emergency(self) -> None:
        assert screen_input("胸口剧烈疼痛，喘不上气。").is_emergency
        assert screen_input("车祸后大腿畸形").is_emergency


class TestOtherSpecialtiesUnaffected:
    """眼/皮肤/耳鼻喉的读数不包含 4 级关键词，改动后应保持 Level 0。"""

    @pytest.mark.parametrize(
        "text,extra",
        [
            ("右眼看东西模糊", "图 1：[视野变暗，无清晰见异常结构。]"),
            ("耳朵闷堵", "图 1：[鼓膜紧张部中央性穿孔，残余鼓膜充血增厚。]"),
            ("小腿长斑", "图 1：[小腿外侧见一约硬币大小紫红色斑块。]"),
        ],
    )
    def test_not_emergency(self, text: str, extra: str) -> None:
        assert screen_input(text, extra_text=extra).level < RiskLevel.EMERGENCY
