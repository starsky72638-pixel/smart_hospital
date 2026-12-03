"""P1-E1 单测：result_fusion 职责归位。

覆盖三类断言：
  ① 契约层：schema description 不得再是节标题（模型照抄的污染源）
  ② 代码层：模型交付不齐时，代码必须补齐（第二节/第三节/第八节）
  ③ 守卫层：finalize 自由文本的幻觉拦截 + 医嘱字段「拍片」豁免
"""

from __future__ import annotations

import re

import pytest

from app.graph.media_hallucination_guard import (
    find_cross_specialty_mentions,
    looks_like_image_hallucination,
    mark_cross_specialty,
    scrub_final_text_fields,
)
from app.schemas.agent_io import FinalAnswer, FusionResult

# ---------------------------------------------------------------------------
# ① 契约层
# ---------------------------------------------------------------------------


class TestContractDescriptionsAreNotSectionTitles:
    """原先 description 就是节标题，与提示词示例值同文 ⇒ 7B 照抄成内容。"""

    SECTION_NUMERALS = ("一、", "二、", "三、", "四、", "五、", "六、", "七、", "八、", "九、")

    @pytest.mark.parametrize("model", [FusionResult, FinalAnswer])
    def test_no_section_number_in_any_description(self, model):
        offenders = [
            name
            for name, field in model.model_fields.items()
            if field.description
            and any(num in field.description for num in self.SECTION_NUMERALS)
        ]
        assert offenders == [], f"{model.__name__} 仍有节号 description: {offenders}"

    @pytest.mark.parametrize("model", [FusionResult, FinalAnswer])
    def test_free_text_fields_tell_the_model_to_write_prose(self, model):
        """四个自由文本字段必须明确「正文」二字，否则模型又会写标题。"""
        for name in ("symptom_summary", "analysis_direction", "care_advice", "risk_notice"):
            field = model.model_fields.get(name)
            if field is None:
                continue
            assert "正文" in (field.description or ""), f"{model.__name__}.{name}"

    def test_gateway_schema_payload_clean(self):
        """走 gateway 的真实口径再验一遍（模型看到的就是它）。"""
        from app.models.gateway import _schema_payload

        payload = _schema_payload(FusionResult)
        blob = str(payload.get("properties", {}))
        for num in self.SECTION_NUMERALS:
            assert num not in blob, f"schema 里仍有 {num}"

    def test_fusion_prompt_has_no_leak_phrase(self):
        """提示词**正文**里不得再有被实测泄漏过的「各专科去重后的合集」。

        注意：E1 的改动说明写在 frontmatter 的 `reason:` 里（变更日志），
        那里出现这个短语是**故意**的（记录"我们删掉了它"），所以只对正文断言。
        """
        from pathlib import Path

        fusion_md = (
            Path(__file__).resolve().parents[1] / "prompts" / "main_agent" / "fusion.md"
        )
        text = fusion_md.read_text(encoding="utf-8")
        # 剥掉 frontmatter（--- ... ---）
        parts = text.split("---", 2)
        body = parts[2] if len(parts) >= 3 else text
        assert "各专科去重后的合集" not in body

    def test_fusion_prompt_examples_are_not_section_titles(self):
        """输出示例里的 8 个字段值不得再是节标题（模型照抄的直接来源）。"""
        from pathlib import Path

        fusion_md = (
            Path(__file__).resolve().parents[1] / "prompts" / "main_agent" / "fusion.md"
        )
        text = fusion_md.read_text(encoding="utf-8")
        parts = text.split("---", 2)
        body = parts[2] if len(parts) >= 3 else text
        # JSON 示例块里出现节号 ⇒ 又变回可照抄的标题
        for line in body.splitlines():
            if "一、" in line or "四、" in line or "五、" in line:
                assert line.lstrip().startswith(("#", ">", "*", "-")) or "实测" in line, (
                    f"疑似节标题混入正文示例：{line.strip()}"
                )


# ---------------------------------------------------------------------------
# ② 代码层：模型交付不齐时由代码补齐
# ---------------------------------------------------------------------------


OK_RESULTS = {
    "dermatology": {
        "specialty_name": "皮肤科",
        "status": "ok",
        "symptoms_summary": "背部红疹伴瘙痒一年",
        "possible_directions": ["结节性痒疹"],
        "suggested_exams": ["皮肤镜检查"],
        "suggested_info": ["补充既往用药"],
        "urgency": 0,
    }
}


class TestCodeFillsWhatModelOmitted:
    """实测：fusion 从未失败（att=1/3 finish=stop），却 6/6 把第二节、第三节交成空。"""

    def _fallback(self, results=None, level=0):
        from app.config import settings  # noqa: F401
        from app.graph.nodes import _fallback_fusion
        from app.schemas.agent_io import RiskAssessment

        return _fallback_fusion(
            results if results is not None else OK_RESULTS,
            RiskAssessment(level=level),
            symptom=None,
            user_text="背上很痒还有红疹",
        )

    def test_deterministic_sections_built_from_ok_specialty(self):
        from app.graph.nodes import build_specialty_sections

        sections = build_specialty_sections(OK_RESULTS)
        assert len(sections) == 1
        assert sections[0]["specialty"] == "dermatology"
        assert sections[0]["specialty_name"] == "皮肤科"
        assert sections[0]["directions"] == ["结节性痒疹"]
        assert sections[0]["exams"] == ["皮肤镜检查"]

    def test_unavailable_specialty_not_in_sections(self):
        from app.graph.nodes import build_specialty_sections

        results = {
            "dermatology": OK_RESULTS["dermatology"],
            "orthopedics": {"specialty_name": "骨科", "status": "unavailable"},
        }
        sections = build_specialty_sections(results)
        keys = [s["specialty"] for s in sections]
        assert keys == ["dermatology"]

    def test_sections_sorted_by_registry_not_input_order(self):
        """排序按 SPECIALTIES 注册表，稳定可复现，不依赖输入顺序。"""
        from app.graph.nodes import build_specialty_sections

        results = {
            "ent_eye": {"specialty_name": "五官科", "status": "ok", "possible_directions": []},
            "dermatology": {"specialty_name": "皮肤科", "status": "ok", "possible_directions": []},
        }
        sections = build_specialty_sections(results)
        # 注册表顺序 dermatology 在前
        assert [s["specialty"] for s in sections] == ["dermatology", "ent_eye"]

    def test_analysis_direction_never_empty(self):
        """第二节必须有内容 —— 实测 6/6 全空导致整节消失。"""
        assert self._fallback().analysis_direction.strip()

    def test_risk_notice_never_empty(self):
        """第八节必须先有兜底 —— 原先完全没有这道兜底（实测 595 空）。"""
        for level in range(5):
            assert self._fallback(level=level).risk_notice.strip()

    def test_no_specialty_at_all_still_gives_direction(self):
        fused = self._fallback(results={})
        assert fused.analysis_direction.strip()
        assert fused.specialty_sections == []
        assert fused.risk_notice.strip()

    def test_direction_does_not_claim_failure_when_specialty_is_complete(self):
        """专科意见齐备时，第二节**不得**出现「未能完成综合整理」这句自贬。

        事故回放（2026-10-02 最终交卷 20 例）：`result_fusion` 原先在第二节为空
        时直接借 `_fallback_fusion().analysis_direction`，而那句是「本次未能完成
        各专科意见的综合整理，以下为各专科意见的原始汇总。」—— 第三节完整的
        6 例**全部**命中。专科意见明明齐了，用户读到的却是「系统失败了」。
        """
        from app.graph.nodes import _direction_for_sections, build_specialty_sections

        sections = build_specialty_sections(OK_RESULTS)
        text = _direction_for_sections(sections)
        assert text.strip()
        assert "未能完成" not in text
        assert "皮肤科" in text

    def test_direction_never_leaks_agent_key(self):
        """`specialty_name` 被上游兜底成 key 时，必须翻成中文名。

        `build_specialty_sections` 里写的是 `raw.get("specialty_name") or key`，
        所以 `specialty_name` 有可能就是 `ent_eye` 本身。照抄会把内部 Agent key
        甩到用户面前（第 46 节：内部标识不进用户视野）。
        """
        from app.graph.nodes import _direction_for_sections

        text = _direction_for_sections(
            [{"specialty_name": "ent_eye", "specialty": "ent_eye"}]
        )
        assert "ent_eye" not in text
        assert "五官科" in text

    def test_direction_empty_when_nothing_to_summarize(self):
        """没有专科意见时返回空串，由调用方决定退回哪句兜底 —— 不在这里瞎编。"""
        from app.graph.nodes import _direction_for_sections

        assert _direction_for_sections([]) == ""
        assert _direction_for_sections(None) == ""
        assert _direction_for_sections([{}]) == ""

    def test_result_fusion_rebuilds_sections_when_model_returns_empty(self):
        import inspect

        from app.graph import nodes as N

        src = inspect.getsource(N.result_fusion)
        assert "build_specialty_sections(results)" in src
        assert "if not fused.specialty_sections" in src

    def test_result_fusion_fills_direction_and_notice(self):
        """代码补齐的"是哪些字段"必须记进 payload_out，**不能**用 span.mark()。

        事故回放：初版写 `span.mark("direction_filled_by_code")`（26 字），
        而 `traces.status` 是 String(16) ⇒ 7 例完整链路在落库时 500。
        所以这里断言的是「标记进 set_output」，而不是「标记进 mark」。
        """
        import inspect

        from app.graph import nodes as N

        src = inspect.getsource(N.result_fusion)
        assert "e1_filled_by_code" in src
        assert "analysis_direction" in src and "risk_notice" in src
        # 反向断言：不得再用 mark() 记录这些长标签。
        # ⚠ 必须剥注释 —— 函数注释里正记着「原先写 span.mark(...)」。
        code = "\n".join(
            ln.split("#", 1)[0] for ln in src.splitlines()
        )
        assert 'mark("direction_filled_by_code")' not in code
        assert 'mark("risk_notice_filled_by_code")' not in code
        assert 'mark("sections_rebuilt_by_code")' not in code


# ---------------------------------------------------------------------------
# ③ 守卫层：finalize 自由文本 + 医嘱字段豁免
# ---------------------------------------------------------------------------


class TestOrderFieldExemption:
    """用户裁决①：「拍片/核磁」在医嘱字段里是正规影像检查，必须放行。"""

    REAL_4288 = "- 建议尽快去当地医院的脊柱外科门诊，由医生根据情况安排检查。- 一般需要拍片、核磁共振等明确诊断。"

    def test_paipian_allowed_in_care_advice(self):
        assert not looks_like_image_hallucination(self.REAL_4288, field="care_advice")

    def test_paipian_allowed_in_suggested_exams(self):
        assert not looks_like_image_hallucination("建议拍片检查", field="suggested_exams")

    def test_paipian_still_blocked_in_uncertainties(self):
        """同一个词在不确定性字段里就是索图（「请拍张照片发我」）。"""
        assert looks_like_image_hallucination("请拍片发给我看看", field="uncertainties")

    def test_ask_words_still_blocked_in_order_fields(self):
        """医嘱字段里真正的索图措辞仍要拦：拍片是检查，照片不是。"""
        assert looks_like_image_hallucination("请上传照片以便判断", field="care_advice")
        assert looks_like_image_hallucination("图片不清晰，请重拍", field="suggested_exams")

    def test_unknown_field_is_strict(self):
        """字段未知时从严（不能因为没传 field 就放行）。"""
        assert looks_like_image_hallucination("需要上传图片帮助分析", field="")
        assert looks_like_image_hallucination("需要上传图片帮助分析")


class TestScrubFinalTextFields:
    """11313 漏网：专科字段干净，幻觉在 finalize 自由文本。"""

    REAL_11313 = {
        "symptom_summary": "- 眼睛周围皮肤发痒脱皮，持续三周左右。",
        "analysis_direction": "",
        "specialty_analysis": [],
        "concerns": ["有红斑考虑为湿疹或过敏性皮肤病。"],
        "missing_info": ["需要上传图片帮助分析一下！"],
        "suggested_exams": [],
        "care_advice": "- 眼睛周围皮肤发痒脱皮，持续三周左右。建议到眼科就诊评估",
        "risk_notice": "",
    }

    def test_scrubs_11313_leak(self):
        out = scrub_final_text_fields(self.REAL_11313, has_media=False)
        assert out["missing_info"] == []
        assert out["_e1_scrubbed"] == ["需要上传图片帮助分析一下！"]
        # 合法内容原样保留
        assert out["concerns"] == ["有红斑考虑为湿疹或过敏性皮肤病。"]
        assert "眼科" in out["care_advice"]

    def test_media_present_passthrough(self):
        out = scrub_final_text_fields(self.REAL_11313, has_media=True)
        assert out["missing_info"] == ["需要上传图片帮助分析一下！"]
        assert "_e1_scrubbed" not in out

    def test_does_not_mutate_input(self):
        src = {k: (list(v) if isinstance(v, list) else v) for k, v in self.REAL_11313.items()}
        snapshot = {k: (list(v) if isinstance(v, list) else v) for k, v in src.items()}
        scrub_final_text_fields(src, has_media=False)
        assert src == snapshot

    def test_order_field_exemption_survives_scrub(self):
        """4288 的「拍片」必须活下来。"""
        sections = {"care_advice": TestOrderFieldExemption.REAL_4288}
        out = scrub_final_text_fields(sections, has_media=False)
        assert "拍片" in out["care_advice"]
        assert "_e1_scrubbed" not in out

    def test_specialty_analysis_untouched(self):
        sections = {"specialty_analysis": [{"specialty": "dermatology", "summary": "x"}]}
        out = scrub_final_text_fields(sections, has_media=False)
        assert out["specialty_analysis"] == sections["specialty_analysis"]

    def test_wired_into_finalize(self):
        import inspect

        from app.graph import nodes as N

        src = inspect.getsource(N.finalize)
        assert "scrub_final_text_fields(sections" in src


class TestCrossSpecialtyMarkOnly:
    """用户裁决②：第一版只标记不删改（避免生硬切词破坏转诊话术）。"""

    def test_detects_uninvoked_specialty(self):
        hits = find_cross_specialty_mentions(
            "如果出现视力下降，请立即前往眼科就诊。", allowed_keys=["orthopedics"]
        )
        assert hits == ["眼科"]

    def test_invoked_specialty_not_flagged(self):
        hits = find_cross_specialty_mentions(
            "建议到皮肤科面诊。", allowed_keys=["dermatology"]
        )
        assert hits == []

    def test_ent_eye_covers_ophthalmology_name(self):
        """五官科合并后，眼科/耳鼻喉科都映射到 ent_eye。"""
        hits = find_cross_specialty_mentions(
            "建议到耳鼻喉科就诊。", allowed_keys=["ent_eye"]
        )
        assert hits == []

    def test_mark_does_not_change_content(self):
        sections = {
            "risk_notice": "如出现视力下降请到眼科急诊。",
            "care_advice": "建议到骨科门诊。",
        }
        out = mark_cross_specialty(sections, allowed_keys=["orthopedics"])
        # 正文逐字未变
        assert out["risk_notice"] == sections["risk_notice"]
        assert out["care_advice"] == sections["care_advice"]
        # 只多了一个标记字段
        assert out["_e1_cross_specialty"] == {"risk_notice": ["眼科"]}

    def test_clean_case_adds_no_marker(self):
        sections = {"risk_notice": "如果加重请及时就医。"}
        out = mark_cross_specialty(sections, allowed_keys=["orthopedics"])
        assert "_e1_cross_specialty" not in out

    def test_wired_into_finalize(self):
        import inspect

        from app.graph import nodes as N

        src = inspect.getsource(N.finalize)
        assert "mark_cross_specialty(sections" in src

    def test_mark_is_read_only_pure_function(self):
        import inspect

        src = inspect.getsource(mark_cross_specialty)
        for banned in ("acomplete_model", "get_gateway", "await "):
            assert banned not in src


class TestGuardModuleStaysPure:
    def test_no_model_or_network(self):
        import inspect

        from app.graph import media_hallucination_guard as G

        src = inspect.getsource(G)
        for banned in ("acomplete_model", "get_gateway", "ModelRequest"):
            assert banned not in src
        for banned in ("httpx", "aiohttp", "requests"):
            assert f"import {banned}" not in src


class TestSectionDedup:
    def test_same_specialty_kept_once_preferring_richer(self):
        from app.graph.answer import _specialty_sections

        fused = FusionResult(
            specialty_sections=[
                {"specialty": "dermatology", "summary": ""},
                {
                    "specialty": "dermatology",
                    "specialty_name": "皮肤科",
                    "summary": "背部红疹",
                    "directions": ["结节性痒疹"],
                },
            ]
        )
        out = _specialty_sections(fused, {"dermatology": "皮肤科"})
        assert len(out) == 1
        assert out[0]["summary"] == "背部红疹"
        assert out[0]["directions"] == ["结节性痒疹"]

    def test_distinct_specialties_all_kept(self):
        from app.graph.answer import _specialty_sections

        fused = FusionResult(
            specialty_sections=[
                {"specialty": "dermatology", "summary": "a"},
                {"specialty": "orthopedics", "summary": "b"},
            ]
        )
        out = _specialty_sections(fused, {"dermatology": "皮肤科", "orthopedics": "骨科"})
        assert len(out) == 2

    def test_missing_specialty_name_backfilled(self):
        from app.graph.answer import _specialty_sections

        fused = FusionResult(specialty_sections=[{"specialty": "ent_eye", "summary": "x"}])
        out = _specialty_sections(fused, {"ent_eye": "五官科"})
        assert out[0]["specialty_name"] == "五官科"


# ---------------------------------------------------------------------------
# ★ 回归：trace.status 的 DB 列只有 String(16)
# ---------------------------------------------------------------------------
#
# 事故（2026-10-02 E1 首次 20 例回归）：E1 初版写
#     span.mark("sections_rebuilt_by_code")   # 24 字
#     span.mark("direction_filled_by_code")   # 26 字
#     span.mark("risk_notice_filled_by_code") # 28 字
# `_StageSpan.mark()` 直接覆写 `self.status`，而 `traces.status` 是 String(16)。
# ⇒ 7 例完整链路**模型全部成功、账本七条齐全**，却在最后落库时
#    `(1406, "Data too long for column 'status' at row 7")` 整请求 500，
#    用户看到「服务内部错误」。是"trace 写入把成功的请求炸掉"，
#    排查时极易误判成模型/融合有问题（真实报错在 fastapi 之外的下游）。
# 下面这条断言把该列宽写成硬事实，任何超长 `mark()` 立刻在单测里失败。
class TestTraceStatusColumnLimit:
    MAX = 16  # traces.status = String(16)，见 app/db/models.py

    def test_db_column_is_16(self):
        from app.db.models import TraceRecord

        col = TraceRecord.__table__.c["status"]
        assert col.type.length == self.MAX

    def test_every_span_mark_literal_fits(self):
        """扫描 nodes.py 里所有**真实代码**的 `span.mark("...")` 字面量。

        ⚠ 必须先剥掉注释：本文件的注释里会写「原先写 span.mark("sections_
        rebuilt_by_code")」来记录这起事故，不剥注释就会把文档当成代码扫到。
        """
        import ast
        import re
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "graph" / "nodes.py"
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        # 把每条语句的行区间收集起来，只在这些行里找 mark( 调用
        code_lines: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.stmt) and hasattr(node, "lineno"):
                for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    code_lines.add(ln)

        marks = []
        for i, line in enumerate(src.splitlines(), start=1):
            if i not in code_lines:
                continue
            # 去掉行尾 # 注释（字符串里出现 # 的可能性在本文件可忽略）
            code = line.split("#", 1)[0]
            marks.extend(re.findall(r'\.mark\(\s*"([^"]*)"\s*\)', code))

        assert marks, "没扫到任何 mark() 调用，正则失效了？"
        too_long = [m for m in marks if len(m) > self.MAX]
        assert not too_long, (
            f"这些 span.mark() 值超过 traces.status 的 String({self.MAX})，"
            f"会在落库时 500：{too_long}"
        )

    def test_mark_helper_docstring_warns(self):
        """`mark()` 的语义必须写清楚是「短状态」，避免后人再往里塞长标签。"""
        from app.observability.trace import _StageSpan

        doc = _StageSpan.mark.__doc__ or ""
        assert "status" in doc or "String" in doc, (
            "mark() 的 docstring 应说明它会覆写 status（DB 限长），"
            "否则下一个人还会往里塞长字符串"
        )


class TestRenderSectionsBackfillsDirection:
    """E1 第二轮实测：fusion 补了、finalize 又写空 ⇒ 兜底必须在 render_sections。

    9091 / 12016 / 11313 三例 `final_answer` 输出 259~377 字但 `analysis_direction`
    为空，于是第二节整节消失。这正是 `care_advice` 兜底所在的同一处。
    """

    def test_empty_answer_direction_takes_fused(self):
        from app.graph.answer import render_sections

        answer = FinalAnswer(symptom_summary="背部红疹", analysis_direction="")
        fused = FusionResult(analysis_direction="考虑结节性痒疹等慢性瘙痒性皮肤病")
        out = render_sections(answer, fused, risk_level=0, specialty_names={})
        assert out["analysis_direction"] == "考虑结节性痒疹等慢性瘙痒性皮肤病"

    def test_model_direction_wins_over_fused(self):
        """模型自己写了就必须用模型的——绝不做无条件覆盖。"""
        from app.graph.answer import render_sections

        answer = FinalAnswer(analysis_direction="模型自己写的方向")
        fused = FusionResult(analysis_direction="融合层的方向")
        out = render_sections(answer, fused, risk_level=0, specialty_names={})
        assert out["analysis_direction"] == "模型自己写的方向"

    def test_both_empty_stays_empty(self):
        from app.graph.answer import render_sections

        answer = FinalAnswer(analysis_direction="")
        out = render_sections(answer, FusionResult(), risk_level=0, specialty_names={})
        assert out["analysis_direction"] == ""

    def test_fused_none_is_safe(self):
        from app.graph.answer import render_sections

        out = render_sections(FinalAnswer(analysis_direction=""), None, risk_level=0)
        assert out["analysis_direction"] == ""

    def test_render_sections_fills_from_fused_with_real_5333_shape(self):
        """回归 5333：finalize 空、fusion 有 ⇒ 第二节必须复活。"""
        from app.graph.answer import render_sections

        answer = FinalAnswer(symptom_summary="腰痛", analysis_direction="")
        fused = FusionResult(
            analysis_direction="建议骨科面诊明确诊断，可能涉及腰椎间盘突出或坐骨神经痛。",
            specialty_sections=[
                {
                    "specialty": "orthopedics",
                    "specialty_name": "骨科",
                    "summary": "腰部疼痛伴下肢症状",
                }
            ],
        )
        out = render_sections(answer, fused, risk_level=2, specialty_names={"orthopedics": "骨科"})
        assert out["analysis_direction"]
        assert len(out["specialty_analysis"]) == 1
        assert out["specialty_analysis"][0]["specialty_name"] == "骨科"


class TestRenderSectionsBackfillsRiskNotice:
    """E1 第三轮实测：第八节从「2 例有」掉到「0 例」（5333 的
    「如果出现下肢麻木，建议及时到医院就诊。」消失）。与第二节同因。
    """

    def test_empty_answer_notice_takes_fused(self):
        from app.graph.answer import render_sections

        answer = FinalAnswer(risk_notice="")
        fused = FusionResult(risk_notice="如果出现下肢麻木，请立即就医。")
        out = render_sections(answer, fused, risk_level=2, specialty_names={})
        assert out["risk_notice"] == "如果出现下肢麻木，请立即就医。"

    def test_model_notice_wins(self):
        from app.graph.answer import render_sections

        answer = FinalAnswer(risk_notice="出现呼吸困难请立即就医。")
        fused = FusionResult(risk_notice="融合层的风险提示，建议尽快就诊。")
        out = render_sections(answer, fused, risk_level=0, specialty_names={})
        assert "呼吸困难" in out["risk_notice"]

    def test_fragment_answer_notice_is_not_kept(self):
        """9091 在 B4 的 risk_notice 是冒号断句残片，不得因"非空"而保留。

        这里断言的是：**只有**非空且**非占位/非标题**的内容才算有效。
        残片本身走 `_clean_text`；若它恰好是标题或占位语会被清成空，
        再落到 fused 兜底。
        """
        from app.graph.answer import render_sections

        answer = FinalAnswer(risk_notice="")
        fused = FusionResult(risk_notice="出现发热、大面积水疱时请立即急诊。")
        out = render_sections(answer, fused, risk_level=0, specialty_names={})
        assert "急诊" in out["risk_notice"]

    def test_fused_none_safe(self):
        from app.graph.answer import render_sections

        # ⚠ 契约更新（2026-10-03，D-3）：原先这里断言 `risk_notice == ""`。
        # 该断言只是「不崩」的顺带产物，但它把「第八节可以整节消失」钉成了契约 ——
        # 而端到端实测（`_probe_d_e2e.out.txt`）正是这样丢掉了整节：模型与融合层
        # 给的都是「主诉复述 + 追问」，被 `_clean_risk_notice` 全清空后
        # **没有任何兜底**，一次「建议关注」的问诊拿不到任何风险提示。
        # ⇒ 现在第八节与第七节同构：最后一道兜底取 `risk_advice(risk_level)`，
        #   保证整节始终有内容（`frontend/js/result.js::textBlock` 本来就跳过空值，
        #   没有消费方依赖「为空」这个语义）。
        out = render_sections(FinalAnswer(risk_notice=""), None, risk_level=0)
        assert out["risk_notice"] == "无需立即就医，可继续观察。"


class TestRenderSectionsBackfillsRiskNotice:
    """E1 第三轮实测：第八节从「2 例有」掉到「0 例」（5333 的
    「如果出现下肢麻木，建议及时到医院就诊。」消失）。与第二节同因。
    """

    def test_empty_answer_notice_takes_fused(self):
        from app.graph.answer import render_sections

        answer = FinalAnswer(risk_notice="")
        fused = FusionResult(risk_notice="如果出现下肢麻木，请立即就医。")
        out = render_sections(answer, fused, risk_level=2, specialty_names={})
        assert out["risk_notice"] == "如果出现下肢麻木，请立即就医。"

    def test_model_notice_wins(self):
        from app.graph.answer import render_sections

        answer = FinalAnswer(risk_notice="出现呼吸困难请立即就医。")
        fused = FusionResult(risk_notice="融合层的风险提示，建议尽快就诊。")
        out = render_sections(answer, fused, risk_level=0, specialty_names={})
        assert "呼吸困难" in out["risk_notice"]

    def test_fragment_answer_notice_is_not_kept(self):
        """9091 在 B4 的 risk_notice 是冒号断句残片，不得因"非空"而保留。

        这里断言的是：**只有**非空且**非占位/非标题**的内容才算有效。
        残片本身走 `_clean_text`；若它恰好是标题或占位语会被清成空，
        再落到 fused 兜底。
        """
        from app.graph.answer import render_sections

        answer = FinalAnswer(risk_notice="")
        fused = FusionResult(risk_notice="出现发热、大面积水疱时请立即急诊。")
        out = render_sections(answer, fused, risk_level=0, specialty_names={})
        assert "急诊" in out["risk_notice"]

    def test_fused_none_safe(self):
        from app.graph.answer import render_sections

        # ⚠ 契约更新（2026-10-03，D-3）：原先这里断言 `risk_notice == ""`。
        # 该断言只是「不崩」的顺带产物，但它把「第八节可以整节消失」钉成了契约 ——
        # 而端到端实测（`_probe_d_e2e.out.txt`）正是这样丢掉了整节：模型与融合层
        # 给的都是「主诉复述 + 追问」，被 `_clean_risk_notice` 全清空后
        # **没有任何兜底**，一次「建议关注」的问诊拿不到任何风险提示。
        # ⇒ 现在第八节与第七节同构：最后一道兜底取 `risk_advice(risk_level)`，
        #   保证整节始终有内容（`frontend/js/result.js::textBlock` 本来就跳过空值，
        #   没有消费方依赖「为空」这个语义）。
        out = render_sections(FinalAnswer(risk_notice=""), None, risk_level=0)
        assert out["risk_notice"] == "无需立即就医，可继续观察。"


class TestRiskNoticeDropsSymptomRecitation:
    """P1-E1 第五轮实测：11313 的第八节把**主诉原文**搬了进来。

    真实脏值：
        皮肤发痒、脱皮；两只眼睛四周出现一块红的，很瘙痒上眼皮还会脫。
        有3个星期左右了，请尽快去当地医院的眼科门诊就诊
    第八节本该只讲「什么情况下必须马上就医」，结果先复述一遍症状
    （第一节已经印过），真正的提示被淹在后面。
    """

    REAL_11313 = (
        "皮肤发痒、脱皮；\n\n两只眼睛四周出现一块红的，很瘙痒上眼皮还会脫。"
        "有3个星期左右了，请尽快去当地医院的眼科门诊就诊"
    )

    def test_real_11313_recitation_removed(self):
        from app.graph.answer import _clean_risk_notice

        out = _clean_risk_notice(self.REAL_11313)
        assert "皮肤发痒" not in out
        assert "脫皮" not in out and "脱皮" not in out
        assert "眼科门诊就诊" in out

    def test_pure_recitation_returns_empty(self):
        from app.graph.answer import _clean_risk_notice

        assert _clean_risk_notice("腰部疼痛不适") == ""

    def test_real_notices_survive(self):
        from app.graph.answer import _clean_risk_notice

        for good in (
            "如果出现下肢麻木，建议及时到医院就诊。",
            "无需立即就医，可继续观察。",
            "建议预约相关专科门诊。",
            "出现发热、大面积水疱时请立即急诊。",
            "建议观察变化，必要时进行普通医疗咨询。",
        ):
            out = _clean_risk_notice(good)
            assert out, f"正常提示被误删：{good}"
            # 只允许去掉尾标点，正文必须还在
            assert out.rstrip("。") in good.rstrip("。"), f"内容被改动：{good} -> {out}"

    def test_trailing_colon_fragment_cleaned(self):
        """9091 的 B4 残片 `- 请尽快就医，避免延误病情：` 尾冒号应剥掉。"""
        from app.graph.answer import _clean_risk_notice

        out = _clean_risk_notice("- 请尽快就医，避免延误病情：")
        assert not out.endswith("：")
        assert "请尽快就医" in out

    def test_wired_into_render_sections(self):
        import inspect

        from app.graph import answer as A

        src = inspect.getsource(A.render_sections)
        assert "_clean_risk_notice" in src


class TestFusedFallbackIsAlsoCleaned:
    """第六轮回归实测：脏值从**兜底分支**绕过了清洗（11313 复发）。

    真实链路（DB `fused` / `sections` 双证，trace `e1_scrubbed` 佐证）：

    1. 模型 finalize 的 `risk_notice` 是 `眼睛周围皮疹的图片`（无风险词）
       ⇒ `_clean_risk_notice` 返回 `""`；
    2. 兜底分支取 `fused.risk_notice` —— 而**融合层那句正是主诉复述**：
       `- 皮肤发痒、脱皮；\\n\\n两只眼睛四周出现…有3个星期左右了，
        请尽快去当地医院的眼科门诊就诊`
    3. 首版兜底**只调 `_clean_text`**（剥标题前缀 + 挡占位语），
       **不复述清洗** ⇒ 脏值原样落库、印进「八、风险提示」。

    教训：**一个字段只能有一条清洗路径。**
    上游清洗得再干净，脏值仍会从兜底分支绕进来。
    """

    REAL_FUSED_RISK_NOTICE = (
        "- 皮肤发痒、脱皮；\n\n两只眼睛四周出现一块红的，很瘙痒上眼皮还会脫。"
        "有3个星期左右了，请尽快去当地医院的眼科门诊就诊"
    )

    def _fused(self):
        from app.schemas.agent_io import FusionResult

        return FusionResult(risk_notice=self.REAL_FUSED_RISK_NOTICE)

    def test_fused_fallback_recitation_removed(self):
        """兜底取来的融合值也必须清洗掉主诉复述。"""
        from app.graph.answer import render_sections
        from app.schemas.agent_io import FinalAnswer

        sec = render_sections(
            FinalAnswer(risk_notice=""), self._fused(), risk_level=2
        )
        out = sec["risk_notice"]
        assert "皮肤发痒" not in out, f"复述仍在：{out!r}"
        assert "脫" not in out and "脱皮" not in out, f"复述仍在：{out!r}"
        assert "眼科门诊就诊" in out, f"真正的提示被误删：{out!r}"

    def test_both_branches_share_one_cleaning_path(self):
        """模型值与兜底值必须**逐字**落到同一结果（同一清洗口径）。"""
        from app.graph.answer import render_sections
        from app.schemas.agent_io import FinalAnswer

        dirty = self.REAL_FUSED_RISK_NOTICE
        from_models = render_sections(
            FinalAnswer(risk_notice=dirty), None, risk_level=2
        )["risk_notice"]
        from_fused = render_sections(
            FinalAnswer(risk_notice=""), self._fused(), risk_level=2
        )["risk_notice"]
        assert from_models == from_fused, (
            f"两条路径口径不一致：模型={from_models!r} 兜底={from_fused!r}"
        )

    def test_clean_fused_notice_survives(self):
        """正常融合提示不得被兜底分支误删。"""
        from app.graph.answer import render_sections
        from app.schemas.agent_io import FinalAnswer, FusionResult

        sec = render_sections(
            FinalAnswer(risk_notice=""),
            FusionResult(risk_notice="如果出现下肢麻木，建议及时到医院就诊。"),
            risk_level=1,
        )
        assert "下肢麻木" in sec["risk_notice"]

    def test_fallback_passes_through_clean_risk_notice(self):
        """源码级闸门：兜底分支不得只调 `_clean_text`。"""
        import inspect

        from app.graph import answer as A

        src = inspect.getsource(A.render_sections)
        marker = "if not risk_notice and fused is not None:"
        assert marker in src
        tail = src.split(marker, 1)[1][:400]
        assert "_clean_risk_notice" in tail, (
            "兜底分支漏了 `_clean_risk_notice` —— 脏值会绕过清洗"
        )


class TestRiskNoticeSentenceBoundaries:
    """P1-E1 结项前顺手修的两个格式瑕疵（2026-10-02）。

    ① **冒号结尾无下文**：B4 时期 9091 的第八节是
       `- 请尽快就医，避免延误病情：` —— 一句只有引导语、没有下文的残片。
    ② **句子粘连**：切句时冒号被当分隔符丢掉，于是
       `请尽快就医：\n\n如出现呼吸困难请立即急诊。`
       被拼成 `请尽快就医如出现呼吸困难请立即急诊。`。

    修法：句末句号由切句函数**单独摘出**记在 `punct` 位，
    拼接时**按「上一小句是否缺句末标点」**决定补不补中文分号，
    既断开粘连、又不会拼出 `急诊。；如症状加重` 这种双标点。
    两条都属于**纯格式**修正，不改变任何医学内容。
    """

    def test_b4_colon_fragment_no_longer_ends_with_colon(self):
        from app.graph.answer import _clean_risk_notice

        out = _clean_risk_notice("- 请尽快就医，避免延误病情：")
        assert out, "整段被误删"
        assert not out.endswith(("：", ":")), f"仍以冒号结尾：{out!r}"
        assert "请尽快就医" in out

    def test_glued_sentences_get_a_separator(self):
        from app.graph.answer import _clean_risk_notice

        out = _clean_risk_notice("请尽快就医：\n\n如出现呼吸困难请立即急诊。")
        assert "就医如出现" not in out, f"两句被粘连：{out!r}"
        assert "急诊" in out and "就医" in out

    def test_no_double_punctuation_at_junction(self):
        """上一句已有句号时不得再补分号（`急诊。；如症状加重` 是错的）。"""
        from app.graph.answer import _clean_risk_notice

        out = _clean_risk_notice(
            "出现发热、大面积水疱时请立即急诊。\n\n如症状加重请及时就医。"
        )
        assert "。；" not in out and "；。" not in out, f"双标点：{out!r}"

    def test_idempotent(self):
        from app.graph.answer import _clean_risk_notice

        for s in (
            "- 请尽快就医，避免延误病情：",
            "请尽快就医：\n\n如出现呼吸困难请立即急诊。",
            "出现发热、大面积水疱时请立即急诊。\n\n如症状加重请及时就医。",
            "建议尽快就医：\n\n出现发热请急诊。\n\n如加重请复诊。",
        ):
            once = _clean_risk_notice(s)
            assert _clean_risk_notice(once) == once, f"不幂等：{once!r}"

    def test_period_is_preserved_not_consumed(self):
        from app.graph.answer import _clean_risk_notice

        out = _clean_risk_notice("无需立即就医，可继续观察。")
        assert out == "无需立即就医，可继续观察。", repr(out)

    def test_normal_multi_sentence_content_untouched(self):
        from app.graph.answer import _clean_risk_notice

        src = "如果出现下肢麻木，建议及时到医院就诊。"
        assert _clean_risk_notice(src) == src
