"""D-1 路由守卫 + D-8 追问去重的单元测试（2026-10-03）。

D-1 病灶（逐阶段探针 `_probe_d1_routing.out.txt`）：

    输入 `大腿内侧很痒，然后肤色也有点发红，除此之外身体没有什么其他的不适，
          出现这个症状大概有一两个月了`
    模型**原始输出** = `['耳鼻喉科', '眼科']`（`reasons` 的键还写成
    `{'骨科': '', '皮肤科 ': ''}` —— 键与选中的专科完全对不上）；
    同族输入的短句版 `大腿内侧皮肤发红瘙痒持续一两个月了` 则正确判给皮肤科。
    ⇒ **纯模型层不稳定**，三个既有后处理层（`_sanitize_routing` /
      `_keyword_fallback` / `_itch_site_guard`）一层都没动它。

`_skin_site_guard` 与 `_itch_site_guard` **方向相反、互为补集**：
前者删「非皮肤部位的痒给皮肤科」，后者修「体表皮肤问题被判给五官科」。
本文件同时钉住两个方向，防止它们互相抵消。

D-8：`_dedupe_questions` 只挡「同一句话问过两遍」，挡不住换个说法再要一遍
已经抽到的字段（实测 5333：正文已写「16 年四月检查出有腰突」，仍问「持续多久」）。
"""

from app.agents.main_agent.agent import (
    _drop_questions_for_known_fields,
    _itch_site_guard,
    _skin_site_guard,
)
from app.schemas.agent_io import FollowUpDecision, RoutingDecision
from app.schemas.symptom import SymptomProfile

ALLOWED = ["dermatology", "orthopedics", "ent_eye"]

#: 真实落库的输入（07:00:14 那次分析与 06:24 的单例），逐字不改。
REAL_BAD_INPUT = (
    "大腿内侧很痒，然后肤色也有点发红，除此之外身体没有什么其他的不适，"
    "出现这个症状大概有一两个月了"
)
REAL_SHORT_INPUT = "大腿内侧皮肤发红瘙痒持续一两个月了"


def _dec(specialties: list[str], **kwargs) -> RoutingDecision:
    return RoutingDecision(specialties=specialties, **kwargs)


# ---------------------------------------------------------------------------
# D-1：应当介入 —— 体表皮肤部位 + 皮肤表现 + 无任何五官证据
# ---------------------------------------------------------------------------


def test_real_misdirected_case_is_corrected():
    """真实误派原案：模型判 ent_eye，守卫应改成 dermatology。"""
    out = _skin_site_guard(
        _dec(["ent_eye"]),
        user_text=REAL_BAD_INPUT,
        symptom_text="部位：大腿内侧\n症状：发红、瘙痒\n时长：一个月",
        allowed=ALLOWED,
    )
    assert out.specialties == ["dermatology"]


def test_guard_adds_dermatology_without_removing_unknown_specialty():
    """模型多选了一个不相干的专科时：只摘 ent_eye、补皮肤科，不动骨科。"""
    out = _skin_site_guard(
        _dec(["ent_eye", "orthopedics"]),
        user_text=REAL_BAD_INPUT,
        symptom_text="",
        allowed=ALLOWED,
    )
    assert out.specialties == ["orthopedics", "dermatology"]


def test_guard_cleans_reasons_and_focus_questions():
    """摘掉 ent_eye 时，理由与关注问题里的残影要一起摘（Trace 不能留残影）。"""
    out = _skin_site_guard(
        _dec(
            ["ent_eye"],
            reasons={"ent_eye": "耳部症状"},
            focus_questions={"ent_eye": ["是否听力下降"]},
        ),
        user_text=REAL_BAD_INPUT,
        symptom_text="",
        allowed=ALLOWED,
    )
    assert "ent_eye" not in (out.reasons or {})
    assert "ent_eye" not in (out.focus_questions or {})


def test_guard_keeps_dermatology_already_selected():
    """皮肤科已在选择里 ⇒ 只摘 ent_eye，不重复补。"""
    out = _skin_site_guard(
        _dec(["dermatology", "ent_eye"]),
        user_text=REAL_BAD_INPUT,
        symptom_text="",
        allowed=ALLOWED,
    )
    assert out.specialties == ["dermatology"]


# ---------------------------------------------------------------------------
# D-1：不应当介入（误删/误补的代价大于漏判，故逐个钉死）
# ---------------------------------------------------------------------------


def test_ent_eye_evidence_keeps_selection():
    """有五官证据就绝不摘 ent_eye —— 「脸上和眼睛四周都红痒」是真实并存的场景。

    注意这里**仍然补上皮肤科**：面部与上眼皮的红痒本身就是皮肤表现，
    「哪个专科都不该漏」正是这条守卫的取向（只补有依据的、只删无依据的）。
    """
    out = _skin_site_guard(
        _dec(["ent_eye"]),
        user_text="脸上和眼睛四周都红痒，上眼皮脱皮",
        symptom_text="部位：面部",
        allowed=ALLOWED,
    )
    assert out.specialties == ["ent_eye", "dermatology"]


def test_no_skin_symptom_does_not_trigger():
    """只有体表部位词、没有皮肤表现（「胸前区疼痛」）⇒ 不介入。"""
    out = _skin_site_guard(
        _dec(["orthopedics"]),
        user_text="胸前区疼痛，活动后加重两天了",
        symptom_text="",
        allowed=ALLOWED,
    )
    assert out.specialties == ["orthopedics"]


def test_history_word_does_not_trigger():
    """病史词（腰突）不构成皮肤表现 ⇒ 不补皮肤科。"""
    out = _skin_site_guard(
        _dec(["orthopedics"]),
        user_text="16 年四月检查出有腰突，现在腰疼",
        symptom_text="",
        allowed=ALLOWED,
    )
    assert out.specialties == ["orthopedics"]


def test_short_real_input_already_correct_is_untouched():
    """同族短句本来就判对了 ⇒ 守卫不动（幂等）。"""
    out = _skin_site_guard(
        _dec(["dermatology"]),
        user_text=REAL_SHORT_INPUT,
        symptom_text="部位：大腿内侧",
        allowed=ALLOWED,
    )
    assert out.specialties == ["dermatology"]


def test_mock_path_is_skipped():
    """Mock / 离线联调路径不介入（与 `_itch_site_guard` 同一取向）。"""
    out = _skin_site_guard(
        _dec(["ent_eye"], reasons={"ent_eye": "（Mock）占位输出"}),
        user_text=REAL_BAD_INPUT,
        symptom_text="",
        allowed=ALLOWED,
    )
    assert out.specialties == ["ent_eye"]


def test_guard_respects_allowed_set():
    """皮肤科不在本轮允许范围内 ⇒ 既不删也不补（否则补了也会被派发层丢）。"""
    out = _skin_site_guard(
        _dec(["ent_eye"]),
        user_text=REAL_BAD_INPUT,
        symptom_text="",
        allowed=["ent_eye", "orthopedics"],
    )
    assert out.specialties == ["ent_eye"]


# ---------------------------------------------------------------------------
# 两条守卫互不抵消（方向相反，必须能共存）
# ---------------------------------------------------------------------------


def test_two_guards_do_not_cancel_each_other():
    """「嗓子干痒」走 `_itch_site_guard` 后，`_skin_site_guard` 必须原样放行。"""
    first = _itch_site_guard(
        _dec(["dermatology"]),
        user_text="嗓子干痒三天了",
        symptom_text="症状：干痒",
        allowed=ALLOWED,
    )
    assert first.specialties == ["ent_eye"]
    second = _skin_site_guard(
        first, user_text="嗓子干痒三天了", symptom_text="症状：干痒", allowed=ALLOWED
    )
    assert second.specialties == ["ent_eye"]


# ---------------------------------------------------------------------------
# D-8：追问不再重复索要已提供的信息
# ---------------------------------------------------------------------------


def _followup(*questions: str) -> FollowUpDecision:
    return FollowUpDecision(needs_followup=True, questions=list(questions))


def test_known_duration_is_not_asked_again():
    symptom = SymptomProfile(body_part="大腿内侧", symptoms=["瘙痒"], duration="一两个月")
    out = _drop_questions_for_known_fields(
        _followup("这个症状持续多久了？", "有没有发烧？"), symptom
    )
    assert out.questions == ["有没有发烧？"]
    assert out.needs_followup is True


def test_unknown_field_question_is_kept():
    """症状还没抽到 ⇒ 该问的照问（不能因为误删而漏问）。"""
    symptom = SymptomProfile(body_part="大腿内侧", symptoms=["瘙痒"])
    out = _drop_questions_for_known_fields(_followup("这个症状持续多久了？"), symptom)
    assert out.questions == ["这个症状持续多久了？"]


def test_all_questions_dropped_clears_needs_followup():
    """想问的都已经有了 ⇒ 直接放行去专科分析，不白问一轮。"""
    symptom = SymptomProfile(body_part="大腿内侧", symptoms=["瘙痒"], duration="一两个月")
    out = _drop_questions_for_known_fields(_followup("持续多久了？"), symptom)
    assert out.questions == []
    assert out.needs_followup is False


def test_no_symptom_profile_is_passthrough():
    out = _drop_questions_for_known_fields(_followup("持续多久了？"), None)
    assert out.questions == ["持续多久了？"]


def test_unrelated_question_containing_time_word_is_kept():
    """「多久洗一次澡」不是在问 duration ⇒ 保留（问法关键词取得很窄）。"""
    symptom = SymptomProfile(body_part="大腿内侧", symptoms=["瘙痒"], duration="一两个月")
    out = _drop_questions_for_known_fields(_followup("多久洗一次澡？"), symptom)
    assert out.questions == ["多久洗一次澡？"]
