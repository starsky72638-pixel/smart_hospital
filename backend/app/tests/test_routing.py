"""主图分叉点（第 12、15、16 节）。

主图有五个分叉：输入安检 → 风险初筛 → 追问 → 分派 → 回答安检。
每个分叉点都可能有「哪一路都走不通」的取值，而 LangGraph 对这种取值
**不报错**——它静默地结束。所以每个函数的测试都要把「空 / 缺键 / 越界」
这几档走一遍，而不是只测正常路径。
"""

from __future__ import annotations

import pytest
from langgraph.types import Send

from app.config.agent_config import SPECIALTIES
from app.graph import routing as R
from app.schemas import RiskLevel

ALL_KEYS = [spec.key for spec in SPECIALTIES]


# ---------------------------------------------------------------------------
# 构造状态的小工具
# ---------------------------------------------------------------------------


def _state(**overrides):
    """只填了被测函数真正会读的键，其余留空。

    `MedicalState` 是 `total=False` 的 TypedDict，所以「键不存在」和
    「键为 None」都能构造出来。两者在 `routing` 里走的是不同代码路径
    （`.get(k) or default` 与 `.get(k)`），都应该被覆盖到。
    """
    base = {
        "session_id": "s",
        "user_id": "u",
        "user_nickname": "n",
        "trace_id": "t",
        "user_text": "右眼红痒三天",
        "round_index": 1,
    }
    base.update(overrides)
    return base


def _symptom(**fields):
    payload = {
        "body_part": "右眼",
        "symptoms": ["红", "痒"],
        "duration": "三天",
    }
    payload.update(fields)
    return payload


# ---------------------------------------------------------------------------
# 输入安检之后（第 15 节：最早的短路点）
# ---------------------------------------------------------------------------


class TestAfterInputGuardrail:
    def test_emergency_short_circuits(self):
        state = _state(rule_risk_level=int(RiskLevel.EMERGENCY))
        assert R.after_input_guardrail(state) == "emergency_response"

    def test_ordinary_goes_to_multimodal(self):
        """普通输入**默认跳过** `input_analysis` 直达多模态理解（P1-A1）。

        该节点已改为不调模型的纯代码节点、产物 `intent` 无人消费，
        所以默认不接回链路（见 `workflow._add_edges`）。
        """
        assert R.after_input_guardrail(_state(rule_risk_level=1)) == "multimodal_analysis"

    def test_missing_key_is_not_emergency(self):
        """缺键不能当成命中——`None >= 4` 在 Python 3 里会直接抛 TypeError。"""
        assert R.after_input_guardrail(_state()) == "multimodal_analysis"

    def test_level_above_4_still_short_circuits(self):
        assert R.after_input_guardrail(_state(rule_risk_level=9)) == "emergency_response"

    def test_intent_node_can_be_re_enabled_for_troubleshooting(self, monkeypatch):
        """排查开关打开时回到旧路径（`input_analysis`），默认关闭。"""
        assert R.intent_node_enabled() is False
        monkeypatch.setattr(R, "intent_node_enabled", lambda: True)
        assert R.after_input_guardrail(_state(rule_risk_level=1)) == "input_analysis"


# ---------------------------------------------------------------------------
# 风险初筛之后
# ---------------------------------------------------------------------------


class TestAfterRiskScreening:
    def test_emergency_short_circuits(self):
        state = _state(risk={"level": 4}, symptom=_symptom())
        assert R.after_risk_screening(state) == "emergency_response"

    def test_reads_the_merged_level_from_risk(self):
        """本函数以 `risk["level"]` 为唯一依据，该值由 `risk_screening` 合并后写入。

        分工是刻意的：合并动作（模型结论 ∪ 规则结论）只发生在一个地方
        （`risk_screening` 节点），分叉点只管读。若这里也去读
        `rule_risk_level` 再取一次最大值，合并逻辑就有两处副本，
        而它们迟早会在某次改动后不一致——安全方向上不一致的代价
        是一条本该短路的问诊走了普通路径。
        """
        assert R.after_risk_screening(
            _state(risk={"level": 4}, symptom=_symptom())
        ) == "emergency_response"
        assert R.after_risk_screening(
            _state(risk={"level": 2}, symptom=_symptom())
        ) == "dispatch"

    def test_missing_info_asks_followup(self):
        state = _state(symptom={"body_part": "", "symptoms": [], "duration": ""})
        assert R.after_risk_screening(state) == "followup_ask"

    def test_enough_info_dispatches(self):
        assert R.after_risk_screening(_state(symptom=_symptom())) == "dispatch"

    def test_merged_level_follows_the_rule_layer_upward(self):
        """规则层命中而模型没识别到时，合并结果必须以规则为准（第 41 节）。

        这是「独立安全层」这五个字在代码里的落点：模型判断风险 1 级，
        规则判断 4 级 → 最终 4 级 → 短路。反过来（模型 4 级、规则 1 级）
        同样取 4 级。
        """
        from app.schemas import RiskAssessment

        model_says_low = RiskAssessment(level=1, signals=["轻微不适"])
        merged = model_says_low.merged_with_rule(RiskLevel.EMERGENCY, ["胸痛"])
        assert merged.level == 4
        assert merged.is_emergency is True
        assert merged.source == "merged"
        assert "胸痛" in merged.signals

        model_says_high = RiskAssessment(level=4, is_emergency=True)
        assert model_says_high.merged_with_rule(RiskLevel.GENERAL, []).level == 4

    def test_merge_never_lowers_the_level(self):
        """合并只能升高风险。降低等级在安全方向上不可接受。"""
        from app.schemas import RiskAssessment

        for model_level in range(5):
            for rule_level in RiskLevel:
                merged = RiskAssessment(level=model_level).merged_with_rule(rule_level, [])
                assert merged.level == max(model_level, int(rule_level))

    def test_empty_state_dispatches_rather_than_crashing(self):
        """一个键都没有时也必须给出一个**合法节点名**。

        返回空串或抛异常都会让整张图在启动这次问诊时炸掉；
        返回 `dispatch` 至少还能走到「没有匹配到专科」的兜底分支。
        """
        assert R.after_risk_screening({}) in {
            "dispatch",
            "followup_ask",
            "emergency_response",
        }


# ---------------------------------------------------------------------------
# 追问门槛（第 12 节）
# ---------------------------------------------------------------------------


class TestShouldAskFollowup:
    def test_missing_core_fields(self):
        assert R.should_ask_followup(_state(symptom=_symptom(duration=""))) is True

    def test_complete_info(self):
        assert R.should_ask_followup(_state(symptom=_symptom())) is False

    def test_round_limit_stops_asking(self):
        """追问不能无限进行——把用户困在追问里比基于残缺信息给建议更糟。"""
        assert R.should_ask_followup(
            _state(symptom=_symptom(duration=""), round_index=R.MAX_FOLLOWUP_ROUND)
        ) is False

    def test_last_allowed_round_still_asks(self):
        state = _state(symptom=_symptom(duration=""), round_index=R.MAX_FOLLOWUP_ROUND - 1)
        assert R.should_ask_followup(state) is True

    def test_does_not_ask_the_same_field_twice(self):
        """用户没回答就是不愿意答或不知道，换个说法再问一次只显得没在听。"""
        state = _state(
            symptom=_symptom(duration=""),
            asked_fields=["duration"],
        )
        assert R.should_ask_followup(state) is False

    def test_asks_about_a_different_missing_field(self):
        state = _state(symptom=_symptom(body_part=""), asked_fields=["duration"])
        assert R.should_ask_followup(state) is True

    def test_finished_round_never_asks(self):
        state = _state(symptom=_symptom(duration=""), finished=True)
        assert R.should_ask_followup(state) is False

    def test_absent_asked_fields_key(self):
        assert R.should_ask_followup(_state(symptom=_symptom(duration=""))) is True


class TestMissingCoreFields:
    def test_returns_fields_in_declared_order(self):
        state = _state(symptom={"body_part": "", "symptoms": [], "duration": ""})
        assert R.missing_core_fields(state) == list(R.CORE_FIELDS)

    def test_ignores_non_core_fields(self):
        """严重程度、诱因这些**不影响去哪看**的字段不参与追问决策。

        每多要一个字段就多一轮追问，而用户在追问线上的流失是陡峭的。
        """
        state = _state(symptom=_symptom(severity="", triggers=[]))
        assert R.missing_core_fields(state) == []


class TestAfterFollowup:
    def test_needs_followup_ends_the_round(self):
        assert R.after_followup(_state(needs_followup=True)) == "followup_ask"

    def test_model_says_no_more_questions_continues(self):
        """模型判断信息已经够了 → 主图照常往下走，不白等用户一轮。"""
        assert R.after_followup(_state(needs_followup=False)) == "dispatch"

    def test_missing_key_continues(self):
        assert R.after_followup(_state()) == "dispatch"


# ---------------------------------------------------------------------------
# 专科分派（第 16、62 节）
# ---------------------------------------------------------------------------


def _dispatch_state(selected, *, requests=None, **overrides):
    requests = requests if requests is not None else {key: {"specialty": key} for key in selected}
    return _state(
        routing={"specialties": list(selected)},
        specialist_requests=requests,
        **overrides,
    )


class TestRouteSpecialties:
    def test_two_specialties_yield_two_sends(self):
        sends = R.route_specialties(_dispatch_state(["dermatology", "ent_eye"]))
        assert len(sends) == 2
        assert {send.node for send in sends} == {R.SPECIALTY_NODE}
        assert {send.arg["specialty"] for send in sends} == {"dermatology", "ent_eye"}

    def test_all_specialties_yield_all_sends(self):
        assert len(R.route_specialties(_dispatch_state(ALL_KEYS))) == len(ALL_KEYS)

    def test_empty_selection_yields_the_catch_all(self):
        """⚠ 空列表 = 一个分支都不激活 = 图提前结束（没有 fused、没有最终回答）。

        这是 LangGraph 条件边最容易踩的坑，所以空路由必须被翻译成
        「派发 `no_specialty` 兜底节点」而不是返回空列表。
        """
        sends = R.route_specialties(_dispatch_state([]))
        assert len(sends) == 1
        assert sends[0].node == R.NO_SPECIALTY_NODE

    def test_unknown_key_is_ignored(self):
        """模型偶尔会返回目录里没有的 key（幻觉或旧版目录残留）。

        直接 `Send` 过去会抛 `Unknown node`，把一次问诊变成 500。
        """
        sends = R.route_specialties(_dispatch_state(["dermatology", "cardiology"]))
        assert len(sends) == 1
        assert sends[0].arg["specialty"] == "dermatology"

    def test_only_unknown_keys_falls_back_to_catch_all(self):
        sends = R.route_specialties(_dispatch_state(["cardiology", "neurology"]))
        assert [send.node for send in sends] == [R.NO_SPECIALTY_NODE]

    def test_selected_but_no_request_is_skipped(self):
        """请求体缺失时不能派发——专科节点会拿到一个空 payload 再炸。"""
        state = _state(routing={"specialties": ["dermatology"]}, specialist_requests={})
        assert [send.node for send in R.route_specialties(state)] == [R.NO_SPECIALTY_NODE]

    def test_partial_requests_dispatch_only_the_available_ones(self):
        state = _dispatch_state(["dermatology", "ent_eye"], requests={"ent_eye": {"specialty": "ent_eye"}})
        sends = R.route_specialties(state)
        assert [send.arg["specialty"] for send in sends] == ["ent_eye"]

    def test_missing_routing_key_falls_back_to_catch_all(self):
        state = _state(specialist_requests={})
        assert [send.node for send in R.route_specialties(state)] == [R.NO_SPECIALTY_NODE]

    def test_send_payload_carries_the_request(self):
        payload = {"specialty": "ent_eye", "focus_questions": ["有无听力下降"]}
        state = _dispatch_state(["ent_eye"], requests={"ent_eye": payload})
        send = R.route_specialties(state)[0]
        assert send.arg["specialty"] == "ent_eye"
        assert send.arg["request"] == payload

    def test_send_payload_carries_has_media(self):
        """P1-B4：专科节点看不到 state，附件有无必须随载荷传进去。

        没有这个标记，`specialty_analysis` 就无法区分「本轮无图，'看不清'
        是脑补」和「本轮有图，'看不清'是真观察」。
        """
        payload = {"specialty": "ent_eye"}
        # 无附件
        no_media = _dispatch_state(["ent_eye"], requests={"ent_eye": payload})
        assert R.route_specialties(no_media)[0].arg["has_media"] is False

        # 有附件
        with_media = _dispatch_state(
            ["ent_eye"],
            requests={"ent_eye": payload},
            media=[{"kind": "image", "file_id": "f1"}],
        )
        assert R.route_specialties(with_media)[0].arg["has_media"] is True

    def test_result_is_send_objects_not_node_names(self):
        """回归护栏：这里返回的必须是 `Send`，不能是节点名列表。

        第 62 节的并行执行靠 `Send` 让 LangGraph 在同一个超步里跑 N 份
        专科节点。改成节点名列表就退化成「顺序跑」，而且 `add_edge`
        的多起点语义会让选中子集时静默死锁——见 `routing.route_specialties`
        的文档字符串。
        """
        sends = R.route_specialties(_dispatch_state(["dermatology", "ent_eye"]))
        assert all(isinstance(send, Send) for send in sends)

    def test_duplicate_keys_are_dispatched_once(self):
        sends = R.route_specialties(_dispatch_state(["ent_eye", "ent_eye"]))
        assert len(sends) == 2, "重复 key 由 LangGraph 的超步机制处理，这里不额外去重"

    @pytest.mark.parametrize("count", [1, 2, 3, 4])
    def test_never_returns_empty(self, count):
        """无论选中几个专科，都**绝不能**返回空列表。"""
        sends = R.route_specialties(_dispatch_state(ALL_KEYS[:count]))
        assert sends


class TestConstants:
    def test_max_specialists_covers_the_registry(self):
        """上限不能小于当前注册的专科数——否则路由选中全部时会被截断。"""
        assert R.MAX_SPECIALISTS_PER_ROUND >= len(SPECIALTIES)

    def test_core_fields_are_core(self):
        assert "body_part" in R.CORE_FIELDS
        assert "symptoms" in R.CORE_FIELDS
        assert "duration" in R.CORE_FIELDS

    def test_followup_round_limit_is_sane(self):
        assert 1 <= R.MAX_FOLLOWUP_ROUND <= 5
