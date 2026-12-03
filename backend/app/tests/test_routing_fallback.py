"""医疗安全补偿层（P1-c 方案 A）的单元测试。

只测纯函数 `_keyword_fallback`，覆盖补偿层的四条硬规则：
1. 耳部症状关键词命中 + 模型漏选 ent_eye → 补选 ent_eye；
2. 模型已选 ent_eye → 幂等，不重复补；
3. ent_eye 不在 allowed → 不补（补了也会被派发层丢）；
4. 无耳部关键词 → 不补（骨科/皮肤科/眼科既有路由保持不变）。

末尾另附 `_sanitize_routing` 对 `unmatched_reason` 的示例值净化（2026-09-30 新增）。
"""

from app.agents.main_agent.agent import _keyword_fallback, _sanitize_routing
from app.schemas.agent_io import RoutingDecision


def _dec(specialties: list[str]) -> RoutingDecision:
    return RoutingDecision(specialties=specialties)


def test_ear_keyword_supplements_ent_eye():
    """耳部关键词命中且模型漏选 → 补选 ent_eye，且不删原有专科。"""
    decision = _dec(["orthopedics"])  # 复现「耳痛 → 骨科」的误派
    out = _keyword_fallback(
        decision,
        user_text="耳朵疼两天，有点耳鸣",
        symptom_text="耳痛、耳鸣",
        allowed=["dermatology", "orthopedics", "ent_eye"],
    )
    assert "ent_eye" in out.specialties
    assert "orthopedics" in out.specialties  # 只补不删


def test_ear_keyword_in_symptom_text_only():
    """关键词只出现在 symptom_text（用户文字为空）也应命中。"""
    decision = _dec(["dermatology"])
    out = _keyword_fallback(
        decision,
        user_text="",
        symptom_text="右侧耳痛",
        allowed=["dermatology", "ent_eye"],
    )
    assert "ent_eye" in out.specialties


def test_no_duplicate_when_already_selected():
    """模型已选 ent_eye → 幂等，不重复补。"""
    decision = _dec(["ent_eye", "orthopedics"])
    out = _keyword_fallback(
        decision,
        user_text="耳朵疼耳鸣",
        symptom_text="耳痛",
        allowed=["orthopedics", "ent_eye"],
    )
    assert out.specialties.count("ent_eye") == 1
    assert out.specialties == ["ent_eye", "orthopedics"]


def test_not_added_when_ent_eye_not_allowed():
    """ent_eye 不在本轮 allowed 内 → 不补。"""
    decision = _dec(["orthopedics"])
    out = _keyword_fallback(
        decision,
        user_text="耳朵疼",
        symptom_text="耳痛",
        allowed=["orthopedics", "dermatology"],  # 无 ent_eye
    )
    assert "ent_eye" not in out.specialties


def test_no_keyword_keeps_original_routing():
    """无耳部关键词 → 骨科/皮肤科/眼科既有路由原样保留。"""
    # 骨科：腰疼
    d_ortho = _dec(["orthopedics"])
    assert _keyword_fallback(
        d_ortho, user_text="腰疼一周", symptom_text="腰背痛",
        allowed=["orthopedics", "dermatology", "ent_eye"],
    ).specialties == ["orthopedics"]

    # 皮肤科：红疹
    d_derm = _dec(["dermatology"])
    assert _keyword_fallback(
        d_derm, user_text="身上起红疹发痒", symptom_text="皮疹瘙痒",
        allowed=["orthopedics", "dermatology", "ent_eye"],
    ).specialties == ["dermatology"]

    # 眼科：视物模糊（眼是 ent_eye 的另一个子类，但关键词表只认耳部词，不应误触发补选）
    d_eye = _dec(["ent_eye"])  # 眼科已由模型选入 ent_eye
    out_eye = _keyword_fallback(
        d_eye, user_text="眼睛红痒视力下降", symptom_text="视物模糊",
        allowed=["orthopedics", "dermatology", "ent_eye"],
    )
    assert out_eye.specialties == ["ent_eye"]


def test_ambiguous_vertigo_not_triggered():
    """「头晕/眩晕」不在耳部白名单 → 不误补五官科。"""
    decision = _dec(["orthopedics"])
    out = _keyword_fallback(
        decision,
        user_text="头晕站不稳",
        symptom_text="眩晕",
        allowed=["orthopedics", "dermatology", "ent_eye"],
    )
    assert "ent_eye" not in out.specialties
    assert out.specialties == ["orthopedics"]


def test_empty_specialties_ear_symptom():
    """模型漏选为空 + 耳部症状 → 仍补 ent_eye（兜底空路由）。"""
    decision = _dec([])
    out = _keyword_fallback(
        decision,
        user_text="耳鸣很响",
        symptom_text="耳鸣",
        allowed=["orthopedics", "dermatology", "ent_eye"],
    )
    assert out.specialties == ["ent_eye"]


# ---------------------------------------------------------------------------
# unmatched_reason 的「示例值照抄」（2026-09-30 真实问诊）
# ---------------------------------------------------------------------------


def test_placeholder_unmatched_reason_is_cleared():
    """模型把 `routing.md` 示例里的**字段说明**当值抄回来 → 清空。

    实测值 `"没有任何专科命中时的说明，否则为空字符串"` 来自
    `app/prompts/main_agent/routing.md:68` 的输出 JSON 示例。
    它是个非空字符串，会骗过下面那条「没匹配到专科就补说明」的兜底判断。
    """
    decision = RoutingDecision(
        specialties=["dermatology"],
        unmatched_reason="没有任何专科命中时的说明，否则为空字符串",
    )
    out = _sanitize_routing(decision, ["dermatology", "orthopedics", "ent_eye"])
    assert out.unmatched_reason == ""


def test_placeholder_reason_plus_empty_routing_gets_fallback_text():
    """照抄示例 + 真的没选到专科 → 落到兜底文案，用户至少能看到一句说明。"""
    decision = RoutingDecision(
        specialties=[],
        unmatched_reason="没有任何专科命中时的说明，否则为空字符串",
    )
    out = _sanitize_routing(decision, ["dermatology", "orthopedics", "ent_eye"])
    assert out.unmatched_reason == "本次没有匹配到合适的专科"


def test_real_unmatched_reason_is_kept():
    """模型自己写的说明不能被误清。"""
    decision = RoutingDecision(
        specialties=[],
        unmatched_reason="腹痛属于当前系统未覆盖的方向。",
    )
    out = _sanitize_routing(decision, ["dermatology", "orthopedics", "ent_eye"])
    assert out.unmatched_reason == "腹痛属于当前系统未覆盖的方向。"
