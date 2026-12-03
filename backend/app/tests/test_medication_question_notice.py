"""用户问用药时，正文必须有交代（第 41 节安全底线允许的方向性意见）。

2026-10-01 实测背景：会话 `ca5de1db…` 里用户问「你建议我吃什么药」，
落库正文一个字都没提用药。提示词补了规则后仍然不提（三臂 A/B 实测），
所以改由代码兜底，见 `answer.py::MEDICATION_NOTICE`。

这组用例守两件事：
1. 用户问了 → 第七节必须出现「不能推荐药品」的交代；
2. 用户没问 → **不得**凭空多出用药内容（也不能把「对××过敏」这类陈述误判成询问）。
"""

from __future__ import annotations

import pytest

from app.graph.answer import (
    MEDICATION_NOTICE,
    is_medication_question,
    render_markdown,
    render_sections,
)
from app.schemas.agent_io import FinalAnswer

#: 用户真正在问用药的说法（含 2026-10-01 线上原文）。
ASKING = [
    "我嗓子有点干有点痒，没有其他症状，你建议我吃什么药",
    "给我说说买哪些药",
    "要不要吃点消炎药",
    "喉咙痛可以用药吗",
    "这种情况该吃什么药呢",
]

#: 只是提到药、并没有问用药的说法——不能被误判。
NOT_ASKING = [
    "我嗓子干痒三天了",
    "我对青霉素过敏",
    "右臂疼了三天，抬手的时候更明显",
    "已经吃了三天的感冒冲剂，还是没好",
    "",
]


@pytest.mark.parametrize("text", ASKING)
def test_detects_medication_question(text: str) -> None:
    assert is_medication_question(text) is True


@pytest.mark.parametrize("text", NOT_ASKING)
def test_does_not_over_detect(text: str) -> None:
    assert is_medication_question(text) is False


def test_prior_summary_also_counts() -> None:
    """用户最初那句问药在上一轮，本轮只补了症状——照样要算问到过。"""
    assert is_medication_question("", "我嗓子干痒，你建议我吃什么药") is True


def _sections(**kwargs):  # type: ignore[no-untyped-def]
    answer = FinalAnswer(
        symptom_summary="嗓子干痒3天",
        analysis_direction="考虑咽炎表现",
        care_advice="尽快就诊",
    )
    return render_sections(answer, None, risk_level=1, **kwargs)


def test_notice_added_when_asked() -> None:
    sections = _sections(user_text="你建议我吃什么药")
    assert MEDICATION_NOTICE in sections["care_advice"]
    assert "不能推荐具体药品" in sections["care_advice"]
    # 必须在用户读得到的地方（第七节），而不是只活在结构里
    assert "不能推荐具体药品" in render_markdown(sections)


def test_notice_not_added_when_not_asked() -> None:
    sections = _sections(user_text="我嗓子干痒三天了")
    assert MEDICATION_NOTICE not in sections["care_advice"]
    assert "用药" not in sections["care_advice"]


def test_notice_not_duplicated_when_model_said_it() -> None:
    """模型自己写到位时保持它的措辞，不追第二句。"""
    answer = FinalAnswer(care_advice="不能推荐具体药品，请到耳鼻喉科就诊。")
    sections = render_sections(
        answer, None, risk_level=1, user_text="你建议我吃什么药"
    )
    assert sections["care_advice"].count("不能推荐") == 1


def test_notice_survives_empty_care_advice() -> None:
    """第七节被模型整段留空（实测常见）时，兜底 + 用药交代都要在。"""
    sections = render_sections(
        FinalAnswer(), None, risk_level=1, user_text="买什么药好"
    )
    assert "建议观察变化" in sections["care_advice"]  # risk_advice 兜底
    assert MEDICATION_NOTICE in sections["care_advice"]
