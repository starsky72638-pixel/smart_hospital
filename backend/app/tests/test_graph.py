"""主图整体行为（第 12、15、62、64 节）。

本文件里最重要的一类是 `TestBranchReachability`：它验证的是**每条分支
都能走到终点**。这类 bug 之所以值得专门写测试，是因为 LangGraph 在
「某个节点等不到前置节点」时不报错——图静默结束，状态里没有
`final_answer`、没有 `fused`，前端一片空白，而日志干干净净。

最快的定位手段是**跑一遍真实路径**（而不是断言边表），所以这里全部走
`ainvoke`，看的是状态里最终有什么。
"""

from __future__ import annotations

import pytest

from app.config.agent_config import SPECIALTIES
from app.graph.workflow import GRAPH_NAME, build_graph, get_graph
from app.schemas import RiskLevel

ALL_KEYS = [spec.key for spec in SPECIALTIES]
SECTION_KEYS = (
    "symptom_summary",
    "analysis_direction",
    "specialty_analysis",
    "concerns",
    "missing_info",
    "suggested_exams",
    "care_advice",
    "risk_notice",
    "disclaimer",
)


def _fail_every_call(monkeypatch, sink: list[str]) -> None:
    """让每一次模型调用都抛 `ModelError`，并把任务名记进 `sink`。"""
    from app.models import ModelError
    from app.models.gateway import ModelGateway

    async def _boom(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        sink.append(str(kwargs.get("task", "?")))
        raise ModelError("模拟模型服务不可用")

    monkeypatch.setattr(ModelGateway, "acomplete_model", _boom)


# ---------------------------------------------------------------------------
# 结构
# ---------------------------------------------------------------------------


class TestGraphStructure:
    def test_graph_has_all_main_nodes(self):
        builder = build_graph()
        expected = {
            "input_guardrail",
            "input_analysis",
            "multimodal_analysis",
            "symptom_extraction",
            "risk_screening",
            "emergency_response",
            "followup_ask",
            "dispatch",
            "specialty_analysis",
            "no_specialty",
            "result_fusion",
            "risk_review",
            "finalize",
            "output_guardrail",
        }
        assert expected <= set(builder.nodes)

    def test_specialties_share_one_node(self):
        """四个专科共用 `specialty_analysis` 一个节点，靠 `Send` 派发 N 份。

        ⚠ 见 `routing.route_specialties` 的说明：改成「每专科一个节点 +
        `add_edge([四个], 'result_fusion')`」会让选中子集时静默死锁，
        因为 `add_edge` 的多起点语义是等**全部**起点完成。
        """
        builder = build_graph()
        # 没有任何一个节点是以专科命名的——这就是「没有 per-specialty 节点」的定义
        per_specialty = [
            name for name in builder.nodes if any(spec.key in name for spec in SPECIALTIES)
        ]
        assert per_specialty == []
        assert "specialty_analysis" in builder.nodes

    def test_compiles_with_a_name(self):
        assert get_graph().name == GRAPH_NAME

    def test_describe_graph_reports_agent_state(self):
        from app.graph.workflow import describe_graph

        info = describe_graph()
        assert info["name"] == GRAPH_NAME
        assert set(ALL_KEYS) <= set(info["specialties"])


# ---------------------------------------------------------------------------
# 分支可达性
# ---------------------------------------------------------------------------


class TestBranchReachability:
    """每条分支都必须能走到 `finished=True`，且拿到九段式结果。"""

    async def test_happy_path_reaches_the_end(self, graph, make_state):
        final = await graph.ainvoke(make_state())

        assert final["finished"] is True
        assert final["final_answer"].strip()
        assert final["result_sections"]["symptom_summary"]

    async def test_subset_routing_still_reaches_the_end(self, graph, make_state, fake_routing):
        """⚠ 本文件最重要的一条。

        路由只选中**部分**专科时必须照样跑完。曾经的拓扑
        （`add_edge([全部专科], 'result_fusion')`）在这种输入下会静默死锁：
        `result_fusion` 等的是全部起点，没被选中的那些永远不运行，
        于是图终止在 `dispatch` 之后——没有 `fused`、没有 `final_answer`。

        这个 bug 在 mock 默认行为下**看不见**，因为 mock 路由永远返回
        全部专科，正好凑齐等待条件。所以这里必须显式注入子集。
        """
        fake_routing(ALL_KEYS[:2])
        final = await graph.ainvoke(make_state())

        assert final["finished"] is True
        assert final["final_answer"].strip()
        assert set(final["completed_specialties"]) == set(ALL_KEYS[:2])
        assert set(final["specialist_results"]) == set(ALL_KEYS[:2])

    @pytest.mark.parametrize("count", range(1, len(ALL_KEYS) + 1))
    async def test_every_arity_reaches_the_end(self, graph, make_state, fake_routing, count):
        # 参数范围取自注册表而不是写死 1..4：专科数变化（如 2026-09-28 的四并三）
        # 不该让这条「任意并行度都能收敛」的护栏失效或误报。
        fake_routing(ALL_KEYS[:count])
        final = await graph.ainvoke(make_state())
        assert final["finished"] is True
        assert len(final["specialist_results"]) == count

    async def test_zero_specialties_still_reaches_the_end(
        self, graph, make_state, fake_routing
    ):
        """空路由必须走 `no_specialty` 兜底节点，而不是提前结束。

        条件边返回空列表 = 一个分支都不激活 = 图终止——这是 LangGraph
        最容易踩的坑，而「没有匹配到专科」恰恰是很常见的输入。
        """
        fake_routing([], unmatched_reason="本次没有匹配到合适的专科方向。")
        final = await graph.ainvoke(make_state())

        assert final["finished"] is True
        assert final["final_answer"].strip()
        assert final["specialist_results"] == {}

    async def test_zero_specialties_does_not_fabricate(self, graph, make_state, fake_routing):
        """第 64 节：没有专科意见时**如实说明**，不能编一段出来。

        断言落在 `fused`（确定性层）而不是 `result_sections` 上，因为
        `analysis_direction` 那一段最终由 `finalize` 的模型输出覆盖——
        用 mock 跑时它是占位文案。**「没有匹配到」是融合层给出的结论**，
        这里要测的正是那一层；模型有没有照着说，是 Prompt 的事，不是本用例的事。
        """
        fake_routing([], unmatched_reason="本次没有匹配到合适的专科方向。")
        final = await graph.ainvoke(make_state())

        fused = final["fused"]
        assert fused["specialty_sections"] == []
        assert "没有匹配到" in fused["analysis_direction"]
        assert final["result_sections"]["specialty_analysis"] == []
        assert fused["unavailable_specialties"] == [], (
            "「没匹配到」与「匹配到了但失败」是两回事，不能都记进 unavailable"
        )
        assert "本次未能提供的专科意见" not in final["final_answer"], (
            "一个专科都没派发时不该出现「有专科失败」的提示——那会让人以为系统试过"
        )

    async def test_followup_branch_skips_specialists(self, graph, make_state):
        """信息不足时只追问，不调专科（第 12 节）——省一次没用的分析。

        追问轮**不产出九段式结果**：`finished` 停留在 False，
        `result_sections` 不存在，`final_answer` 里放的是一句
        「请补充这几点」而不是结论。这个区分很重要——
        给一个「症状部位待补充」的完整九段式，用户会当成已经咨询完了。
        """
        from app.schemas import MedicalContext

        # 空白的 `MedicalContext` → 症状全空 → `should_ask_followup()` 判为值得追问
        state = make_state(user_text="", medical_context=MedicalContext())
        final = await graph.ainvoke(state)

        assert final["needs_followup"] is True
        assert final["followup_questions"]
        assert final["specialist_results"] == {}
        assert final["finished"] is False
        assert "result_sections" not in final
        # 问句要真的送到用户面前，而不是只躺在状态里
        assert final["followup_questions"][0] in final["final_answer"]

    async def test_emergency_short_circuit_skips_everything(self, graph, make_state):
        """第 15 节硬要求：高风险不进入专科分析，直接给就医指引。"""
        final = await graph.ainvoke(make_state(user_text="胸口剧烈疼痛，出冷汗，喘不上气"))

        assert final["finished"] is True
        assert int(final["rule_risk_level"]) == int(RiskLevel.EMERGENCY)
        assert final["specialist_results"] == {}, "急症短路不能顺带跑专科"
        assert not final["specialist_requests"]
        assert "120" in final["final_answer"]


# ---------------------------------------------------------------------------
# 状态与结果
# ---------------------------------------------------------------------------


class TestResultShape:
    async def test_nine_sections_present(self, graph, make_state):
        """第 39 节要求最终回答分九段，缺段会让前端少一块内容。"""
        final = await graph.ainvoke(make_state())
        sections = final["result_sections"]
        assert set(SECTION_KEYS) <= set(sections)
        assert sections["specialty_analysis"]

    async def test_disclaimer_is_filled_by_the_safety_layer(self, graph, make_state):
        from app.safety import DISCLAIMER_TEXT

        final = await graph.ainvoke(make_state())
        assert final["result_sections"]["disclaimer"] == DISCLAIMER_TEXT

    async def test_emergency_round_also_has_a_disclaimer(self, graph, make_state):
        """急症短路**绕过了 `output_guardrail`**，这一支没人补就真没有。

        而这是风险最高的一轮，最不能缺免责声明。
        """
        from app.safety import DISCLAIMER_TEXT

        final = await graph.ainvoke(make_state(user_text="胸口剧烈疼痛，出冷汗"))
        assert DISCLAIMER_TEXT in final["final_answer"]

    async def test_risk_level_is_never_lowered_by_the_review(self, graph, make_state):
        """风险复核只能维持或提高等级（第 40 节取最大值）。"""
        final = await graph.ainvoke(make_state(user_text="胸口剧烈疼痛，出冷汗"))
        assert int(final["risk"]["level"]) >= int(RiskLevel.EMERGENCY)

    async def test_completed_specialties_are_recorded(self, graph, make_state):
        final = await graph.ainvoke(make_state())
        assert set(final["completed_specialties"]) == set(ALL_KEYS)

    async def test_symptom_is_extracted(self, graph, make_state):
        final = await graph.ainvoke(make_state())
        symptom = final["symptom"]
        assert symptom["raw_text"] == "右眼红痒三四天，早上分泌物多"

    async def test_stage_is_set_for_the_frontend(self, graph, make_state):
        final = await graph.ainvoke(make_state())
        assert final["current_stage"]


class TestNoFabrication:
    """第 64 节的统一断言：降级可以，编造不行。"""

    async def test_all_specialists_failing_is_reported_not_hidden(
        self, graph, make_state, monkeypatch
    ):
        from app.agents.specialist import SpecialistAgent

        async def _boom(self, request):  # noqa: ANN001, ANN202
            raise RuntimeError("模拟全部专科不可用")

        monkeypatch.setattr(SpecialistAgent, "analyze", _boom)
        final = await graph.ainvoke(make_state())

        assert final["finished"] is True
        assert final["final_answer"].strip()
        # 全部失败必须落到 unavailable 名单里，让融合节点如实告知
        assert set(final["fused"]["unavailable_specialties"]) == {
            spec.name for spec in SPECIALTIES
        }
        assert final["result_sections"]["specialty_analysis"] == []
        # 而且这句话要真的出现在用户看得到的地方，不能只存在于状态里
        assert "本次未能提供的专科意见" in final["final_answer"]

    async def test_failed_specialists_are_not_reported_as_no_match(
        self, graph, make_state, monkeypatch
    ):
        """回归：专科**匹配到了**却全失败，第二节不能说「没有匹配到合适的专科方向」。

        这两句话此前共用一个分支（`has_sections` 为假），于是同一页上
        第二节说"没匹配到专科"、第七节却列着"本次未能提供的专科意见：眼科"，
        前后自相矛盾——用户会觉得系统连自己做了什么都不知道。
        """
        _fail_every_call(monkeypatch, [])
        final = await graph.ainvoke(make_state())

        unavailable = list(final["fused"]["unavailable_specialties"])
        assert unavailable, "本用例的前提是「匹配到了专科但调用失败」"

        direction = final["result_sections"]["analysis_direction"]
        assert "没有匹配到合适的专科方向" not in direction, direction
        # 而且要如实点名是哪些专科没返回，而不是含糊带过
        assert unavailable[0] in direction, direction

    async def test_fallback_answer_keeps_the_users_own_words(
        self, graph, make_state, monkeypatch
    ):
        """模型全挂时，第一节要保住**用户原话**，不能是「尚未获取到有效症状信息」。

        回归：`_fallback_fusion` 曾把 `symptom_summary` 写死成空串，`finalize`
        再退回 `symptom.summary()`——而抽取失败时它返回
        「（尚未获取到有效症状信息）」。用户打了「右眼红痒三四天」，
        结果页却说他没提供有效信息。话一直躺在 `user_text` 里，没人用。
        """
        _fail_every_call(monkeypatch, [])
        text = "右眼红痒三四天，早上分泌物多"
        final = await graph.ainvoke(make_state(text))

        summary = final["result_sections"]["symptom_summary"]
        assert text in summary, f"结果页把用户原话弄丢了：{summary!r}"
        assert "尚未获取到有效症状信息" not in summary

    async def test_model_failure_still_produces_an_answer(
        self, graph, make_state, monkeypatch
    ):
        """模型全挂时不能给用户一个错误页——退回规则层结论与结构化拼接。

        ⚠ 这里要断言**真的拦到了调用**。安全类用例最容易写成假通过：
        某一层在更前面就短路了，模型从头到尾没被叫过，测试仍然绿。
        """
        calls: list[str] = []
        _fail_every_call(monkeypatch, calls)
        final = await graph.ainvoke(make_state())

        # 主图每个调用模型的节点都真的失败了一次。不写死总数：
        # 专科 Agent 也走同一个网关，选中几个专科会让总数浮动，
        # 断言「关键节点一个不落」才是有意义的那个约束。
        #
        # ⚠ `input_analysis` **不在此列**（P1-A1，2026-10-02）：它已改为
        # 不调模型的纯代码节点（`infer_intent`），模型全挂时它照样正常产出。
        # 它的"失败降级"分支随之消失——由 `test_input_analysis_skip.py`
        # 接手证明它压根不发请求。
        assert {"symptom_extraction", "risk_analysis", "risk_review",
                "fusion", "final_answer"} <= set(calls), f"有节点没走到模型：{calls}"
        assert "input_analysis" not in calls, "input_analysis 已不应再调模型"
        assert final["finished"] is True
        assert final["final_answer"].strip()
        # 模型挂了，但规则层仍然给出了结论（第 41 节独立安全层）
        assert final["risk"]["source"] in {"rule", "merged"}

    async def test_risk_model_failure_does_not_lower_the_rule_level(
        self, graph, make_state, monkeypatch
    ):
        """⚠ 安全性回归：风险模型失败**绝不能**默认成「风险 0」。

        曾经的降级路径会写回一个默认的 `RiskAssessment()`，
        于是规则层判为「需要尽快就医」的用户，在模型服务故障时
        被降级成「一般咨询」。

        输入刻意选**规则 3 级**（肢体神经血管受损）而不是 4 级：
        4 级在 `input_guardrail` 就短路了，模型一次都不会被叫到，
        那样测的是短路逻辑，跟本节要验的降级路径完全无关——
        这条用例曾经就是这么写的，绿得很安心，其实什么都没测。
        """
        from app.models import ModelError

        seen: list[str] = []

        def _fail_risk_only(monkeypatch_):  # noqa: ANN202
            from app.models.gateway import ModelGateway

            original = ModelGateway.acomplete_model

            async def _selective(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                task = kwargs.get("task", "")
                if task in {"risk_analysis", "risk_review"}:
                    seen.append(task)
                    raise ModelError("模拟风险模型不可用")
                return await original(self, *args, **kwargs)

            monkeypatch_.setattr(ModelGateway, "acomplete_model", _selective)

        _fail_risk_only(monkeypatch)
        final = await graph.ainvoke(make_state(user_text="小腿发紫冰凉，使不上劲，已经三天了"))

        assert seen == ["risk_analysis", "risk_review"], (
            f"两个风险节点都必须被真的调用并失败，实际 {seen}"
        )
        assert int(final["rule_risk_level"]) == int(RiskLevel.URGENT)
        assert int(final["risk"]["level"]) >= int(RiskLevel.URGENT), (
            "模型失败后风险等级掉了——这正是「降级不能降风险」要拦的 bug"
        )
        assert final["finished"] is True


class TestTraceability:
    """第 55、56 节：一次问诊要能回答「用了哪个 Prompt 版本的模型」。"""

    async def test_prompt_versions_are_collectable(self, graph, make_state):
        from app.prompts import get_prompt_manager

        manager = get_prompt_manager()
        versions = manager.versions_of(
            [spec.prompt_id for spec in SPECIALTIES]
        )
        assert all(versions.values()), f"有专科 Prompt 缺版本号：{versions}"

    async def test_trace_records_stages(self, graph, make_state):
        """节点通过 `node_span` 记录阶段；Collector 由 Service 层绑定。

        这里直接验证 Collector 本身，因为图不负责持久化——
        落库在 `services/conversation_service.py`。
        """
        from app.observability.trace import TraceCollector

        collector = TraceCollector(trace_id="t", session_id="s")
        with collector.stage("input_guardrail", "input_guardrail") as span:
            span.set_output({"ok": True})
        with collector.stage("risk_screening", "risk_screening"):
            pass

        stages = [item[0] for item in collector.stages()]
        assert stages == ["input_guardrail", "risk_screening"]
        assert [item[1] for item in collector.stages()] == ["ok", "ok"]
        assert collector.summary()["stages"] == ["input_guardrail", "risk_screening"]

    async def test_trace_records_failures_without_swallowing_them(self, graph, make_state):
        """节点抛异常时 Trace 记一笔**再原样抛出**。

        吞掉异常会让「专科失败了」变成「专科完成了但没内容」，
        而这两件事对用户的意义完全不同（第 64 节）。
        """
        from app.observability.trace import TraceCollector

        collector = TraceCollector(trace_id="t", session_id="s")
        with pytest.raises(RuntimeError):
            with collector.stage("specialty_analysis", "ent_eye"):
                raise RuntimeError("模拟失败")

        stage, status, _ = collector.stages()[0]
        assert (stage, status) == ("specialty_analysis", "error")
        assert collector.summary()["errors"] == ["ent_eye"]

    async def test_specialty_results_carry_prompt_versions(self, graph, make_state):
        """第 55 节：每个专科结果要能追溯到具体 Prompt 版本与耗时。"""
        final = await graph.ainvoke(make_state())
        for key, payload in final["specialist_results"].items():
            assert payload.get("prompt_id"), f"{key} 未记录 prompt_id"
            assert payload.get("prompt_version"), f"{key} 未记录 prompt_version"


# ---------------------------------------------------------------------------
# 14. 用户问用药时正文必须有交代（2026-10-01 线上回归）
# ---------------------------------------------------------------------------


class TestMedicationQuestionIsAnswered:
    """用户问「吃什么药」，正文一个字都没提——安全，但等于没回答。

    根因不是模型不听话这一层能兜住的：补了提示词规则后 7B 仍然不提
    （见 `answer.py::MEDICATION_NOTICE` 的实测记录），所以改由代码兜底。
    这组用例守的是**最终那个字符串**，不是某个中间字段。
    """

    async def test_asked_in_current_round(self, graph, make_state):
        from app.graph.answer import MEDICATION_NOTICE

        final = await graph.ainvoke(
            make_state(user_text="右眼红痒三四天，早上分泌物多，我该买什么药")
        )
        assert final["finished"] is True
        assert MEDICATION_NOTICE in final["final_answer"]
        # 必须落在第七节（用户读得到的位置），不是只活在结构里
        assert MEDICATION_NOTICE in final["result_sections"]["care_advice"]

    async def test_asked_in_a_previous_round(self, graph, make_state):
        """最初的问药留在上一轮、本轮只补症状——照样要回答。

        这是框架层修复（`memory/conversation.py::summary()` 退回用户首条消息 +
        finalize 注入 `{{prior_summary}}`）在真实链路上的体现：
        本轮 `user_text` 里完全没有「药」字。
        """
        from app.graph.answer import MEDICATION_NOTICE

        final = await graph.ainvoke(
            make_state(
                user_text="具体是哪个部位不舒服？：嗓子\n这种情况持续多久了？：3天",
                prior_summary="我嗓子有点干有点痒，你建议我吃什么药",
                round_index=2,
            )
        )
        assert "药" not in str(final["user_text"]).replace("什么药", "")
        assert MEDICATION_NOTICE in final["final_answer"]

    async def test_not_added_when_nobody_asked(self, graph, make_state):
        """没人问用药就不许加——否则每份回答都多一句废话。"""
        from app.graph.answer import MEDICATION_NOTICE

        final = await graph.ainvoke(make_state())
        assert final["finished"] is True
        assert MEDICATION_NOTICE not in final["final_answer"]
