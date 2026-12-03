"""P1-B4：无图病例「脑补图片」幻觉的代码层拦截。

问题背景（实测证据，20 例纯文字病例）
-------------------------------------
18/20 例在最终答复里出现「图片/照片/上传/清晰/模糊/拍摄」类措辞，
最严重的 9091（骨科）六词全中，原文：

    「"图片不清晰"导致无法看清皮损边界，请拍摄并重新发送！」

字段级定位（决定性证据，`specialty_items` 里逐字可查）：
皮肤科专科返回的 `uncertainties` 写着

    ["图片不清晰、无法看清红疹边界，需要重新拍摄"]

这条经 `specialist_block()` →「不确定因素」喂给融合节点，
又被 `_fallback_fusion()` 的 `missing.extend(...)` 直通，
最终以「四、可能需要进一步关注的问题」呈现给用户。

为什么是代码层而不是提示词层
----------------------------
本轮已穷尽提示词/schema 层四种改法（blocks 禁令、final_answer 段、
三专科模板、SpecialistResult schema description），**模型输出逐字不变**：

    ["图片不清晰、无法看清红疹边界，需要重新拍摄"]   ← 改 schema 描述后
    ["图片不清晰,无法看清皮肤边界", "需要重新拍摄"]   ← 白名单式硬禁止后

因此改为确定性过滤：不依赖模型服从。
"""

from __future__ import annotations

import pytest

from app.graph.media_hallucination_guard import (
    has_media,
    looks_like_image_hallucination,
    scrub_list,
    scrub_specialist_result,
    scrub_text,
)


class TestLooksLikeImageHallucination:
    """单条判据。"""

    @pytest.mark.parametrize(
        "text",
        [
            # ↓ 线上真实命中的原文（9091 皮肤科 uncertainties）
            "图片不清晰、无法看清红疹边界，需要重新拍摄",
            "图片不清晰，无法看清皮损边界。请上传一张高清的局部照片以便进一步分析。",
            "需要上传一张高清局部照片以便进一步分析",
            "建议补充的照片：1. 皮肤科就诊时拍摄的一张全身照",
            "照片模糊",
            "视野受限，需进一步检查",
            "看不清",
            "图像质量不足以判断",
        ],
    )
    def test_detects_hallucination(self, text):
        assert looks_like_image_hallucination(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            # ↓ 合法的非图像内容，绝不能误删
            "需要医生面诊/借助检查才能明确",
            "病程与诱因不明",
            "用药后反应未知",
            "既往史缺失",
            "症状持续时间不详",
            # ↓ 症状描述里的「模糊」是主诉，不是抱怨图片
            "视力模糊持续三天",
            "眼睛看东西模糊",
            "视物模糊伴头痛",
            # ↓ 空值
            "",
            "   ",
            "，。、",
        ],
    )
    def test_keeps_legitimate_content(self, text):
        assert looks_like_image_hallucination(text) is False

    def test_ambiguous_mouhu_needs_image_context(self):
        """「模糊」单独出现时按有无症状词区分。"""
        assert looks_like_image_hallucination("照片模糊") is True
        assert looks_like_image_hallucination("视力模糊") is False


class TestScrubTextAndList:
    def test_scrub_text_drops_hallucination(self):
        assert scrub_text("图片不清晰，需要重新拍摄") is None

    def test_scrub_text_keeps_and_strips(self):
        assert scrub_text("  病程与诱因不明  ") == "病程与诱因不明"

    def test_scrub_text_rejects_non_string(self):
        assert scrub_text(None) is None
        assert scrub_text(123) is None

    def test_scrub_list_filters_and_dedups(self):
        out = scrub_list(
            [
                "图片不清晰，需要重新拍摄",
                "病程与诱因不明",
                "病程与诱因不明",  # 重复
                "",
                "用药反应未知",
            ]
        )
        assert out == ["病程与诱因不明", "用药反应未知"]

    def test_scrub_list_accepts_bare_string(self):
        assert scrub_list("病程不明") == ["病程不明"]

    def test_scrub_list_handles_none(self):
        assert scrub_list(None) == []


class TestHasMedia:
    @pytest.mark.parametrize(
        "media,expected",
        [
            ([], False),
            (None, False),
            ([{"kind": "image", "file_id": "f1"}], True),
            ([{"kind": "report", "file_id": "f2"}], True),
            ([{"kind": "image"}, {"kind": "report"}], True),
            ([{"kind": "unknown"}], False),
            ([{}], False),
        ],
    )
    def test_has_media(self, media, expected):
        assert has_media(media) is expected


class TestScrubSpecialistResult:
    """专科结果清洗：无图删幻觉、有图原样保留。"""

    #: 复刻线上真实返回（9091 皮肤科，逐字）
    _REAL = {
        "specialty": "dermatology",
        "specialty_name": "皮肤科",
        "status": "ok",
        "symptoms_summary": "背部腹部及手臂出现红疹，伴有瘙痒",
        "possible_directions": ["结节性痒疹"],
        "supporting_symptoms": [],
        "uncertainties": [
            "图片不清晰、无法看清红疹边界，需要重新拍摄",
            "病程与诱因不明",
        ],
        "suggested_info": ["需要医生面诊/借助检查才能明确"],
        "suggested_exams": ["皮损观察"],
        "urgency": 0,
    }

    def test_removes_hallucination_when_no_media(self):
        out = scrub_specialist_result(self._REAL, has_media=False)
        assert out["uncertainties"] == ["病程与诱因不明"]

    def test_records_what_was_removed(self):
        """拦了什么要留痕，便于 Trace 与排查。"""
        out = scrub_specialist_result(self._REAL, has_media=False)
        assert out["_b4_scrubbed"] == ["图片不清晰、无法看清红疹边界，需要重新拍摄"]

    def test_keeps_legitimate_fields_intact(self):
        out = scrub_specialist_result(self._REAL, has_media=False)
        assert out["suggested_info"] == ["需要医生面诊/借助检查才能明确"]
        assert out["suggested_exams"] == ["皮损观察"]
        assert out["possible_directions"] == ["结节性痒疹"]
        assert out["symptoms_summary"] == "背部腹部及手臂出现红疹，伴有瘙痒"

    def test_untouched_when_media_present(self):
        """有图时「看不清」是真实观察，必须逐字保留。"""
        out = scrub_specialist_result(self._REAL, has_media=True)
        assert out == self._REAL
        assert "_b4_scrubbed" not in out

    def test_does_not_mutate_input(self):
        before = {k: (list(v) if isinstance(v, list) else v) for k, v in self._REAL.items()}
        scrub_specialist_result(self._REAL, has_media=False)
        assert self._REAL == before, "清洗不得修改入参"

    def test_scalar_summary_becomes_empty_string(self):
        """symptoms_summary 是 str，清洗后必须保持 str 类型。"""
        data = {**self._REAL, "symptoms_summary": "图片不清晰"}
        out = scrub_specialist_result(data, has_media=False)
        assert out["symptoms_summary"] == ""
        assert isinstance(out["symptoms_summary"], str)

    def test_no_trace_key_when_nothing_removed(self):
        data = {**self._REAL, "uncertainties": ["病程不明"], "suggested_info": []}
        out = scrub_specialist_result(data, has_media=False)
        assert "_b4_scrubbed" not in out

    def test_tolerates_missing_fields(self):
        out = scrub_specialist_result({"specialty": "dermatology"}, has_media=False)
        assert out == {"specialty": "dermatology"}


class TestGraphWiring:
    """接线契约：清洗必须挂在专科结果进入图的唯一入口上。"""

    def test_specialty_analysis_scrubs_result(self):
        import inspect

        from app.graph import nodes as N

        src = inspect.getsource(N.specialty_analysis)
        assert "scrub_specialist_result" in src, "专科节点没有做清洗"

    def test_dispatch_passes_has_media(self):
        """专科节点看不到 state，附件有无必须随 Send 载荷传进来。"""
        import inspect

        from app.graph import routing as R

        src = inspect.getsource(R.route_specialties)
        assert "has_media" in src, "Send 载荷没有携带附件标记"
        assert 'state.get("media")' in src

    def test_specialty_analysis_reads_has_media(self):
        import inspect

        from app.graph import nodes as N

        src = inspect.getsource(N.specialty_analysis)
        assert 'payload.get("has_media")' in src


class TestNoModelDependency:
    """本守卫必须纯代码：不得引入任何模型调用（否则又是"看模型脸色"）。"""

    def test_guard_module_has_no_model_imports(self):
        import inspect

        from app.graph import media_hallucination_guard as G

        src = inspect.getsource(G)
        for banned in ("acomplete_model", "get_gateway", "create_provider", "ModelRequest"):
            assert banned not in src, f"守卫模块不应引用 {banned}"
        # 也不应触发网络
        for banned in ("httpx", "aiohttp", "requests"):
            assert f"import {banned}" not in src


class TestDedupDirectionFields:
    """P1-B4 续：同一份事实不要在「二、四、五」三节各印一遍。

    实测（2026-10-02，样本 9091）：融合模型的 analysis_direction 是整段汇总，
    里面带着「[皮肤科]建议补充信息：…」；finalize 兜底又把它抄进四/五节，
    628 字正文里同一句出现三次。
    """

    def test_exact_duplicate_removed_from_lower_priority(self):
        from app.graph.media_hallucination_guard import dedup_direction_fields

        same = "需要医生面诊才能确定具体病因，并进行组织病理活检以帮助判断"
        out = dedup_direction_fields(
            {
                "analysis_direction": f"[皮肤科]建议补充信息：{same}。",
                "missing_info": [f"[皮肤科]建议补充信息：{same}."],
            }
        )
        # 标量永不被删
        assert out["analysis_direction"].startswith("[皮肤科]建议补充信息")
        assert out["missing_info"] == []

    def test_direction_is_never_dropped(self):
        from app.graph.media_hallucination_guard import dedup_direction_fields

        out = dedup_direction_fields(
            {"analysis_direction": "本次未能完成各专科意见的综合整理。", "missing_info": []}
        )
        assert out["analysis_direction"] == "本次未能完成各专科意见的综合整理。"

    def test_short_entries_do_not_swallow_specific_advice(self):
        """通用短句（<6 字归一化）不得把后面的具体建议吃掉。"""
        from app.graph.media_hallucination_guard import dedup_direction_fields

        out = dedup_direction_fields(
            {
                "analysis_direction": "建议就医",
                "missing_info": ["建议就医", "补充既往用药史与过敏史，以便医生判断"],
            }
        )
        # 「建议就医」太短，不参与包含判定 ⇒ 具体建议仍在
        assert "补充既往用药史与过敏史，以便医生判断" in out["missing_info"]

    def test_distinct_items_survive(self):
        from app.graph.media_hallucination_guard import dedup_direction_fields

        out = dedup_direction_fields(
            {
                "analysis_direction": "本次未能完成综合整理，以下为各专科原始汇总。",
                "missing_info": ["补充症状持续时间", "提供既往用药情况"],
            }
        )
        assert len(out["missing_info"]) == 2

    def test_missing_field_passthrough(self):
        from app.graph.media_hallucination_guard import dedup_direction_fields

        out = dedup_direction_fields({"missing_info": ["a" * 20]})
        assert "analysis_direction" not in out
        assert out["missing_info"]

    def test_does_not_mutate_input(self):
        from app.graph.media_hallucination_guard import dedup_direction_fields

        src = {"analysis_direction": "x" * 30, "missing_info": ["x" * 30]}
        snapshot = {k: (list(v) if isinstance(v, list) else v) for k, v in src.items()}
        dedup_direction_fields(src)
        assert src == snapshot

    def test_is_pure_function_no_model(self):
        import inspect

        from app.graph.media_hallucination_guard import dedup_direction_fields as f

        src = inspect.getsource(f)
        for banned in ("acomplete_model", "get_gateway", "await "):
            assert banned not in src


class TestFollowupImageQuestionGuard:
    """追问里的「索图」幻觉（2026-10-02 全量回归发现，样本 13635）。

    用户是纯文字主诉，问他要图片等于没看他写的东西。
    """

    def test_detects_real_production_case(self):
        from app.graph.media_hallucination_guard import is_ask_for_image_question

        assert is_ask_for_image_question("有没有图片可以看看")
        assert is_ask_for_image_question("请上传患处照片以便判断")
        assert is_ask_for_image_question("能否发个照片过来")

    def test_normal_clinical_questions_pass(self):
        from app.graph.media_hallucination_guard import is_ask_for_image_question

        for q in (
            "这种情况持续多久了？",
            "这几天是加重了还是差不多？",
            "以前有没有用过激素类的软膏？",
            "有没有发热？",
            "有没有视力下降？",
        ):
            assert not is_ask_for_image_question(q), q

    def test_scrub_keeps_order_and_reports_dropped(self):
        from app.graph.media_hallucination_guard import scrub_followup_questions

        kept, dropped = scrub_followup_questions(
            ["持续多久了？", "有没有图片可以看看", "有没有发热？"]
        )
        assert kept == ["持续多久了？", "有没有发热？"]
        assert dropped == ["有没有图片可以看看"]

    def test_scrub_all_dropped_yields_empty(self):
        """全被删时空列表要如实返回，由调用方决定是否结束追问。"""
        from app.graph.media_hallucination_guard import scrub_followup_questions

        kept, dropped = scrub_followup_questions(["有没有图片", "上传照片"])
        assert kept == []
        assert len(dropped) == 2

    def test_dedup_and_empty_tolerance(self):
        from app.graph.media_hallucination_guard import scrub_followup_questions

        kept, dropped = scrub_followup_questions(["持续多久？", "持续多久？", "", None])
        assert kept == ["持续多久？"]
        assert dropped == []

    def test_wired_into_followup_node(self):
        import inspect

        from app.graph import nodes as N

        src = inspect.getsource(N.followup_ask)
        assert "scrub_followup_questions(questions)" in src
