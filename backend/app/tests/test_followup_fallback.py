"""追问兜底（第 12 节）：模型判「不必追问」而核心字段仍缺时的确定性补位。

背景（2026-09-30 实测）：本地 SFT 7B 对「我的头很昏，鼻子有点堵，嗓子疼并且
还觉得干涩」判 `needs_followup=False`，尽管 `body_part` / `duration` 都还空着。
`should_ask_followup()` 是独立的一道门槛，两者背离时不能静默放行。

这里只测纯函数——话术选择不依赖模型、不依赖网络，是确定性逻辑。
"""

from __future__ import annotations

from app.graph import nodes as N
from app.graph import routing as R
from app.schemas.symptom import SymptomProfile


def _state(**overrides):
    base = {
        "session_id": "s",
        "user_id": "u",
        "user_nickname": "n",
        "trace_id": "t",
        "user_text": "我的头很昏，鼻子有点堵，嗓子疼并且还觉得干涩",
        "round_index": 1,
        "asked_fields": [],
    }
    base.update(overrides)
    return base


class TestFallbackQuestions:
    def test_缺部位与时长时给出两条追问(self):
        state = _state(symptom=SymptomProfile(symptoms=["头昏", "鼻塞"]))
        questions = N._fallback_questions(state)
        assert len(questions) == 2
        assert any("部位" in q for q in questions)
        assert any("持续多久" in q for q in questions)

    def test_已经问过的字段不再追问(self):
        state = _state(
            symptom=SymptomProfile(symptoms=["头昏"]),
            asked_fields=["body_part"],
        )
        questions = N._fallback_questions(state)
        assert len(questions) == 1
        assert all("部位" not in q for q in questions)

    def test_全部问过则返回空(self):
        state = _state(
            symptom=SymptomProfile(symptoms=["头昏"]),
            asked_fields=["body_part", "duration"],
        )
        assert N._fallback_questions(state) == []

    def test_核心字段齐了就没有兜底问题(self):
        state = _state(
            symptom=SymptomProfile(body_part="头部", symptoms=["头昏"], duration="三天")
        )
        assert N._fallback_questions(state) == []

    def test_话术覆盖全部核心字段(self):
        """CORE_FIELDS 里新增了字段却忘了配话术 ⇒ 该字段永远兜底不到。"""
        assert set(R.CORE_FIELDS) <= set(N._FIELD_QUESTIONS)

    def test_症状为空时不抛异常(self):
        assert isinstance(N._fallback_questions(_state()), list)
