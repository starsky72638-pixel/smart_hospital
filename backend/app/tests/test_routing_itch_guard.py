"""`_itch_site_guard`（部位优先于字面词）的单元测试。

覆盖 2026-09-30 真实误派：用户主诉「嗓子干痒」，7B 因「痒」字派到皮肤科，
用户收到「请拍摄清晰的局部照片」这类与主诉无关的建议。

守卫是**删**一个专科，所以每个用例都在钉住「什么时候不许删」：
- 有皮肤部位词 ⇒ 不删（「痒」可由皮肤科解释）；
- 体表关节部位（膝/腰/背）⇒ 不删（那些位置的痒常是皮肤问题）；
- 没出现「痒」⇒ 不删；
- 皮肤科本来就没入选 ⇒ 幂等不动。
"""

from app.agents.main_agent.agent import (
    _ITCH_SITE_TO_AGENT,
    _itch_site_guard,
)
from app.config.agent_config import SPECIALTIES
from app.schemas.agent_io import RoutingDecision

ALLOWED = ["dermatology", "orthopedics", "ent_eye"]


def _dec(specialties: list[str], **kwargs) -> RoutingDecision:
    return RoutingDecision(specialties=specialties, **kwargs)


# ---------------------------------------------------------------------------
# 应当介入：非皮肤部位 + 痒 + 无任何皮肤部位词
# ---------------------------------------------------------------------------


def test_real_misdirected_case_is_corrected():
    """真实误派原案：与真实落库的 SymptomProfile 逐字一致。"""
    decision = _dec(["dermatology"])
    out = _itch_site_guard(
        decision,
        user_text="我的嗓子干痒，但是没有其他症状，我可以吃什么药，需不需要去医院",
        symptom_text="症状：嗓子干痒\n诱因：喉咙",
        allowed=ALLOWED,
    )
    assert out.specialties == ["ent_eye"]


def test_throat_itch_keeps_already_selected_ent_eye():
    """已选 ent_eye 时只删皮肤科，不重复补。"""
    decision = _dec(["ent_eye", "dermatology"])
    out = _itch_site_guard(
        decision,
        user_text="嗓子干痒三天了",
        symptom_text="症状：干痒",
        allowed=ALLOWED,
    )
    assert out.specialties == ["ent_eye"]


def test_ear_itch_drops_dermatology_keeps_orthopedics():
    """「耳朵痒」：只删皮肤科，其它被选专科不受影响。"""
    decision = _dec(["dermatology", "orthopedics"])
    out = _itch_site_guard(
        decision,
        user_text="耳朵痒，膝盖也疼",
        symptom_text="症状：耳痒、膝痛",
        allowed=ALLOWED,
    )
    assert "dermatology" not in out.specialties
    assert "orthopedics" in out.specialties
    assert "ent_eye" in out.specialties


def test_reasons_and_focus_questions_are_pruned():
    """理由/关注问题里残留的皮肤科条目一并摘掉，其它键保留。"""
    decision = _dec(
        ["dermatology", "orthopedics"],
        reasons={"dermatology": "有瘙痒", "orthopedics": "膝盖疼"},
        focus_questions={"dermatology": ["是否扩散"], "orthopedics": ["疼痛时间"]},
    )
    out = _itch_site_guard(
        decision,
        user_text="嗓子干痒",
        symptom_text="症状：干痒",
        allowed=ALLOWED,
    )
    assert out.reasons == {"orthopedics": "膝盖疼"}
    assert out.focus_questions == {"orthopedics": ["疼痛时间"]}


def test_empty_after_drop_gets_fallback_reason():
    """五官科不在 allowed 时只删不补 ⇒ 落兜底说明，不出现空理由。"""
    decision = _dec(["dermatology"])
    out = _itch_site_guard(
        decision,
        user_text="嗓子干痒",
        symptom_text="症状：干痒",
        allowed=["dermatology", "orthopedics"],  # 无 ent_eye
    )
    assert out.specialties == []
    assert out.unmatched_reason == "本次没有匹配到合适的专科"


# ---------------------------------------------------------------------------
# 不许介入的四种情形
# ---------------------------------------------------------------------------


def test_skin_site_present_keeps_dermatology():
    """脸上/皮肤等皮肤部位词在场 ⇒ 「痒」可由皮肤科解释，不介入。"""
    for text, symptom in (
        ("脸上起红疹发痒", "症状：红疹、瘙痒"),
        ("身上起红疹发痒", "皮疹瘙痒"),
        ("头皮痒得厉害", "症状：头皮瘙痒"),
        ("皮肤干痒", "症状：皮肤瘙痒"),
    ):
        decision = _dec(["dermatology"])
        out = _itch_site_guard(
            decision, user_text=text, symptom_text=symptom, allowed=ALLOWED
        )
        assert out.specialties == ["dermatology"], text


def test_surface_joint_site_not_touched():
    """体表关节/躯干部位的痒不删——那些位置的痒常是皮肤问题。"""
    for text in ("膝盖痒", "腰上痒", "后背痒", "肚子痒"):
        decision = _dec(["dermatology"])
        out = _itch_site_guard(
            decision, user_text=text, symptom_text=text, allowed=ALLOWED
        )
        assert out.specialties == ["dermatology"], text


def test_no_itch_word_not_touched():
    """没有「痒」字 ⇒ 不介入（禁止把守卫扩大成「咽喉主诉一律删皮肤科」）。"""
    decision = _dec(["dermatology", "ent_eye"])
    out = _itch_site_guard(
        decision,
        user_text="嗓子疼三天，咽口水都疼",
        symptom_text="症状：咽痛",
        allowed=ALLOWED,
    )
    assert out.specialties == ["dermatology", "ent_eye"]


def test_idempotent_when_dermatology_absent():
    """皮肤科不在选择里 ⇒ 原样返回（幂等）。"""
    decision = _dec(["ent_eye"])
    out = _itch_site_guard(
        decision,
        user_text="嗓子干痒",
        symptom_text="症状：干痒",
        allowed=ALLOWED,
    )
    assert out.specialties == ["ent_eye"]


def test_mock_output_not_touched():
    """Mock/离线联调输出不介入。

    `_mock_routing` 有意返回全部专科来验证「多专科并行 → 汇聚 → 融合」，
    删掉一个会让 `test_graph` 的链路测试检查不到完整路径（2026-09-30 实测：
    不加这条跳过分支时，`test_graph.py` 有两个用例变红）。
    """
    decision = _dec(
        ["dermatology", "orthopedics", "ent_eye"],
        reasons={
            "dermatology": "（Mock）未做真实路由，为验证多专科链路而选中",
            "orthopedics": "（Mock）未做真实路由，为验证多专科链路而选中",
            "ent_eye": "（Mock）未做真实路由，为验证多专科链路而选中",
        },
    )
    out = _itch_site_guard(
        decision,
        user_text="嗓子干痒",
        symptom_text="症状：干痒",
        allowed=ALLOWED,
    )
    assert out.specialties == ["dermatology", "orthopedics", "ent_eye"]


# ---------------------------------------------------------------------------
# 配置守卫：防止把白名单写成不存在的专科 key
# ---------------------------------------------------------------------------


def test_mapping_targets_are_real_specialty_keys():
    """`_ITCH_SITE_TO_AGENT` 的取值必须都是真实专科 key。

    写错 key（如 `ent`）不会报错，只会让守卫「删了皮肤科却补不上任何专科」，
    静默产生空路由。这条守卫把配置错误挡在测试阶段。
    """
    valid = {spec.key for spec in SPECIALTIES}
    for keywords, agent_key in _ITCH_SITE_TO_AGENT:
        assert agent_key in valid, f"{keywords} → {agent_key} 不是有效专科 key"
        assert keywords, "部位关键词列表不能为空"
