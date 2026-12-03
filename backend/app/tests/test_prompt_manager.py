"""Prompt 管理层（第 30-33 节）。

本文件里最值钱的两个用例是 `TestIntegrity` 下的：

  1. Agent 声明的每个 prompt id 都真的在磁盘上；
  2. 每个模板都有合法的 frontmatter。

它们盯的是同一类事故：**改文件名 / 忘记写 frontmatter**。
这类改动不会让任何一行代码报错，只在某次真实调用时以
`PromptNotFoundError` 的形式炸在用户面前——那是最迟的发现时机。
"""

from __future__ import annotations

import pytest

from app.agents import list_agents, list_specialties
from app.agents.main_agent import build_main_agent
from app.prompts import (
    CONTEXT_MARKER,
    PROMPT_DISCLAIMER,
    PROMPT_SAFETY,
    PROMPT_UNCERTAINTY,
    PromptManager,
    PromptNotFoundError,
    PromptRenderError,
    get_prompt_manager,
)
from app.prompts import blocks as prompt_blocks


@pytest.fixture
def manager() -> PromptManager:
    # 每次新建实例：`get_prompt_manager()` 是 lru_cache 单例，
    # 而实例内部的模板缓存会让「删掉文件后仍然读得到」——测不到缺失分支。
    return PromptManager()


class TestParseAndRender:
    def test_get_returns_metadata(self, manager):
        template = manager.get(PROMPT_SAFETY)
        assert template.id == PROMPT_SAFETY
        assert template.version, "版本号是第 33 节的硬要求，不能为空"
        assert template.body.strip()

    def test_unknown_id_raises(self, manager):
        with pytest.raises(PromptNotFoundError):
            manager.get("specialist.nonexistent")

    def test_exists(self, manager):
        assert manager.exists(PROMPT_SAFETY)
        assert not manager.exists("specialist.nonexistent")

    def test_version_of_missing_is_empty_not_error(self, manager):
        """版本追踪是观测手段，不该让一次问诊失败（第 55 节）。"""
        assert manager.version_of("specialist.nonexistent") == ""

    def test_render_substitutes_placeholders(self, manager):
        rendered = manager.render_text("症状：{{text}} / 时长：{{duration}}",
                                      text="眼红", duration="三天")
        assert rendered == "症状：眼红 / 时长：三天"

    def test_render_text_missing_variable_raises(self, manager):
        with pytest.raises(PromptRenderError):
            manager.render_text("症状：{{text}}")

    def test_render_text_none_becomes_empty(self, manager):
        assert manager.render_text("值=[{{v}}]", v=None) == "值=[]"

    def test_render_requires_all_placeholders(self, manager):
        """`render()` 比 `render_text()` 严格：模板自己声明了要什么就必须给。"""
        package = _first_template_with_placeholders(manager)
        if package is None:
            pytest.skip("当前模板集没有带占位符的模板")
        prompt_id, placeholders = package
        with pytest.raises(PromptRenderError):
            manager.render(prompt_id)
        assert placeholders

    def test_render_ignores_extra_variables(self, manager):
        package = _first_template_with_placeholders(manager)
        if package is None:
            pytest.skip("当前模板集没有带占位符的模板")
        prompt_id, placeholders = package
        values = {name: "x" for name in placeholders}
        values["与模板无关的变量"] = "y"
        assert manager.render(prompt_id, **values)


class TestCompose:
    def test_compose_joins_in_order(self, manager):
        combined = manager.compose(PROMPT_SAFETY, PROMPT_UNCERTAINTY)
        safety = manager.get(PROMPT_SAFETY).body
        uncertainty = manager.get(PROMPT_UNCERTAINTY).body
        # 第 32 节：顺序即层级（System → Safety → Specialist），不能被重排
        assert combined.index(safety) < combined.index(uncertainty)

    def test_compose_and_render_skips_missing_layer(self, manager):
        """某一层缺失时降级为「少一层」，而不是整个 Prompt 组不出来。"""
        combined = manager.compose_and_render(
            [PROMPT_SAFETY, "specialist.nonexistent"], 什么="不存在的变量"
        )
        assert manager.get(PROMPT_SAFETY).body in combined

    def test_split_context_returns_two_parts(self, manager):
        static, context = manager.split_context(PROMPT_SAFETY)
        assert static
        # 没有 `<!-- context -->` 的模板第二项为空串，表示没有动态部分
        assert isinstance(context, str)
        if context:
            assert CONTEXT_MARKER not in static


class TestIntegrity:
    """结构性检查——发现的不是「逻辑写错了」而是「文件不见了」。"""

    def test_all_agents_prompts_exist(self, manager):
        missing: list[str] = []
        for agent in [build_main_agent(), *list_agents()]:
            for prompt_id in agent.prompt_ids:
                if not manager.exists(prompt_id):
                    missing.append(f"{agent.key}: {prompt_id}")
        assert not missing, "以下 Agent 声明的 Prompt 在磁盘上不存在：\n" + "\n".join(missing)

    def test_every_template_has_frontmatter(self, manager):
        bad: list[str] = []
        for template in manager.list_prompts():
            if not template.version or not template.updated:
                bad.append(f"{template.id}（version={template.version!r}）")
        assert not bad, "以下模板缺少 frontmatter 的 version/updated：" + "、".join(bad)

    def test_list_prompts_is_not_empty(self, manager):
        assert len(manager.list_prompts()) >= 10

    def test_specialty_prompts_exist(self, manager):
        for spec in list_specialties():
            assert manager.exists(spec.prompt_id), (
                f"专科 {spec.key} 声明的 prompt {spec.prompt_id} 不存在"
            )

    def test_shared_layers_are_referenced_by_agents(self, manager):
        """安全检查层被每个 Agent 引用（第 41 节：不完全依赖模型守规矩）。

        这里的断言只能到「Prompt 里确实写了安全层」这一层；
        真正的兜底在 `safety/guardrail.py`——独立于模型的代码层。
        """
        for agent in [build_main_agent(), *list_agents()]:
            assert PROMPT_SAFETY in agent.prompt_ids, (
                f"{agent.key} 没有引用公共安全层"
            )


class TestBlocks:
    """`prompts/blocks.py` 的模板片段渲染。"""

    def test_catalog_lists_keys_and_names(self, specialties):
        rendered = prompt_blocks.specialty_catalog_block(specialties)
        for spec in specialties:
            assert spec.key in rendered
            assert spec.name in rendered

    def test_catalog_never_leaks_prompt_body(self, specialties):
        """第 26 节：路由节点不需要知道各专科怎么分析。

        目录里只该有 key / 中文名 / 能力范围。把专科提示词正文塞进去，
        既撑大 token，也让路由节点被各专科的措辞牵着走。
        """
        rendered = prompt_blocks.specialty_catalog_block(specialties)
        manager = get_prompt_manager()
        for spec in specialties:
            body = manager.get(spec.prompt_id).body.strip()
            if len(body) < 40:
                continue
            assert body not in rendered

    def test_catalog_marks_analyzed_but_keeps_them_listed(self, specialties):
        """已分析过的专科**仍留在目录里**，只是被标注。

        ⚠ 这是回归测试，对应一个真实修过的 bug：曾经把已分析过的专科
        从候选集里**剔除**，导致一轮问诊跑完全部专科后，用户补充
        「眼睛比昨天更红了，还开始疼」时候选集为空、路由压根不被调用，
        用户收到「本次没有匹配到合适的专科方向」。
        """
        key = specialties[0].key
        rendered = prompt_blocks.specialty_catalog_block(specialties, analyzed=[key])
        assert key in rendered, "已分析过的专科不能从目录里消失"
        assert "已分析过" in rendered
        assert key in rendered.split("已分析过")[0].splitlines()[-1]

    def test_catalog_without_specialties(self):
        assert prompt_blocks.specialty_catalog_block([])


def _first_template_with_placeholders(manager: PromptManager):
    for template in manager.list_prompts():
        if template.placeholders:
            return template.id, list(template.placeholders)
    return None
