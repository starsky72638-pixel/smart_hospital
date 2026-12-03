"""专科子 Agent（对应完善程序文档第 18、19、20、21-24、28、63 节）。

职责边界：**一个专科的完整分析流程**——组装四层 Prompt、调用文本模型、
把结果规整成第 20 节的统一输出、失败时如实标记不可用。

第 28 节画的子 Agent 内部结构是：

```text
Base Specialist Agent
   ├── Context Analyzer
   ├── Medical Reasoning
   ├── Risk Analyzer
   ├── Result Formatter
   └── Safety Validator
```

本项目的落地方式
----------------
前四项由**一次模型调用 + 一份结构化输出契约**共同完成，不开五个内部节点：

- Context Analyzer —— 主 Agent 已经在 `symptom_extraction` / `multimodal_analysis`
  里做完了（第 14.2、14.3 节）。专科 Agent 拿到的是**已经结构化的**输入，
  再分析一遍上下文就是重复劳动，还会引入两个版本的「症状理解」。
- Medical Reasoning / Risk Analyzer / Result Formatter —— 这三件事在
  `medical_reasoning` 与 `result_format` 之间共享同样的上下文，拆成三次模型调用
  只会让成本翻三倍，并让「分析结论」和「风险等级」有机会互相矛盾。
  一份 Prompt 一次输出，内部一致性反而更强。
- Safety Validator —— **刻意不放在这里**。第 41 节要求安全层必须独立、
  不能依赖 LLM 守规矩；把它做进专科 Agent 内部就变成了「让模型自审」。
  真正的安全校验在 `safety/guardrail.py`，对全体专科的输出统一生效，
  且包含不依赖模型的规则判断。

关于图片
--------
专科 Agent **不直接读图**：`medical_context.media` 里已经是 Multimodal Analyzer
产出的客观观察文本。这样做的两个理由：

1. 第 11 节把多模态定为**系统能力**，同一张图只应被理解一次；
   四个专科各读一遍既贵又可能给出四种互相矛盾的照片描述。
2. 第 36 节要求专科角色用文本模型（成本更低），传图会强制升级为视觉模型。
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.agents.base_agent import AgentTimer, AgentUsage, BaseAgent
from app.config.agent_config import SPECIALTIES, SpecialtySpec, get_specialty
from app.logging_config import get_logger
from app.models import ModelError, ModelRole
from app.prompts import (
    PROMPT_OUTPUT_FORMAT,
    PROMPT_SAFETY,
    PROMPT_UNCERTAINTY,
    focus_questions_block,
    media_block,
    symptom_block,
)
from app.rag import guideline_for
from app.schemas.agent_io import SpecialistRequest, SpecialistResult
from app.schemas.common import RiskLevel

logger = get_logger(__name__)

#: 专科 Agent 的公共策略层（第 32 节 Level 2）。
#: 顺序即层级：安全 → 不确定性 → 输出规范。
_POLICY_PROMPTS: tuple[str, ...] = (
    PROMPT_SAFETY,
    PROMPT_UNCERTAINTY,
    PROMPT_OUTPUT_FORMAT,
)


class SpecialistAgent(BaseAgent):
    """一个专科方向的分析 Agent。

    由 `SpecialtySpec` 参数化——专科之间的全部差异都在配置与 Prompt 模板里，
    见 `base_agent.py` 的说明。
    """

    def __init__(self, spec: SpecialtySpec, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.spec = spec
        self.key = f"specialist.{spec.key}"
        self.name = spec.name

    @property
    def prompt_ids(self) -> tuple[str, ...]:
        return (*_POLICY_PROMPTS, self.spec.prompt_id)

    @property
    def model_role(self) -> ModelRole:
        """专科用文本模型（第 36 节）。"""
        return ModelRole.SPECIALIST

    # ---- Prompt 组装（第 31、32 节）----

    def build_prompt(self, request: SpecialistRequest) -> tuple[str, str]:
        """组装本次调用的 system 与 user 两条消息。

        system = 公共策略层（安全 + 不确定性 + 输出规范） + 专科角色说明
        user   = 本次病例数据（症状 / 图片观察 / 重点问题）

        这样切分的意义：system 在一次部署内是固定的，用户输入只出现在 user 里。
        """
        policy = self.prompts.compose(*_POLICY_PROMPTS)
        static_role, context_template = self.prompts.split_context(self.spec.prompt_id)

        system = "\n\n---\n\n".join(block for block in (policy, static_role) if block)
        user = self._render_context(context_template, request)
        return system, user

    def _render_context(self, context_template: str, request: SpecialistRequest) -> str:
        """把本次病例数据填进上下文模板。

        RAG 检索在这里接入：用主诉作为 query 查本专科知识库，把命中的
        参考知识作为 `guideline` 填进模板。检索失败/无结果时 `guideline_for`
        返回空串，模板里的 `{{guideline}}` 段自然为空，不影响分析。
        """
        query = request.symptom.raw_text or symptom_block(request.symptom)
        guideline = guideline_for(self.spec.key, query)

        if not context_template:
            # 模板没有上下文段（理论上不该发生）：退化成直接拼接，
            # 保证 Agent 仍然能跑，而不是抛错中断整轮问诊。
            logger.warning(
                "专科 Prompt 缺少上下文段，退化为基础拼接 | %s", self.spec.prompt_id
            )
            blocks = [
                f"【用户主诉】\n{request.symptom.raw_text or '（无）'}",
                f"【结构化症状】\n{symptom_block(request.symptom)}",
                f"【图片/报告观察】\n{media_block(request.medical_context.media)}",
                f"【重点关注】\n{focus_questions_block(request.focus_questions)}",
            ]
            if guideline:
                blocks.append(f"【参考知识】\n{guideline}")
            return "\n\n".join(blocks)

        return self.prompts.render_text(
            context_template,
            user_text=request.symptom.raw_text or "（用户本轮没有文字描述）",
            symptom_block=symptom_block(request.symptom),
            media_block=media_block(request.medical_context.media),
            focus_questions=focus_questions_block(request.focus_questions),
            guideline=guideline,
        )

    # ---- 调用（第 63 节失败处理）----

    async def analyze(self, request: SpecialistRequest) -> SpecialistResult:
        """执行专科分析，**永远**返回一个 `SpecialistResult`。

        调用失败时返回 `status=unavailable` 的占位结果而不是抛异常：
        第 64 节要求主 Agent 如实告知用户「该专科暂不可用」，
        而不是让整轮问诊失败、更不是自己编一个结论。

        这里**不做重试**：重试已经在 `ModelGateway.acomplete_model` 里做过
        （它能区分「解析失败」与「传输失败」，并把校验错误回灌给模型）。
        上层再重试一次会让实际请求数相乘（2×2 就是 9 次调用）。
        第 63 节说的「重试一次」在传输层由 `mcp/adapter.py` 负责——
        那一层重试的是整次 MCP 工具调用，与模型重试是两件事。
        """
        # 病灶 H6：build_prompt → _render_context 内部同步调用 guideline_for
        # （可能触发 BM25/tokenize 等 CPU 段），直接调用会阻塞事件循环。
        # 整体包进 to_thread（推荐方案 (a)：改动面最小、不动 RAG 包对外签名）；
        # 它**只消除阻塞、不降 CPU 成本**，且 guideline_for 的「永不抛异常」不变。
        system, user = await asyncio.to_thread(self.build_prompt, request)
        versions = self.prompt_versions
        metadata = {
            "session_id": request.session_id,
            "trace_id": request.trace_id,
            "specialty": self.spec.key,
            "specialty_name": self.spec.name,
            "user_text": request.symptom.raw_text,
        }

        with AgentTimer() as timer:
            try:
                result = await self.gateway.acomplete_model(
                    self.model_role,
                    schema=SpecialistResult,
                    system=system,
                    user=user,
                    task=f"specialist.{self.spec.key}",
                    metadata=metadata,
                )
            except ModelError as exc:
                self._log_call(
                    AgentUsage(
                        agent_key=self.key,
                        model=self._safe_model_name(),
                        role=self.model_role.value,
                        prompt_versions=versions,
                        latency_ms=timer.elapsed_ms,
                        status="unavailable",
                        error=str(exc),
                    )
                )
                return SpecialistResult.unavailable(
                    self.spec.key, self.spec.name, self._humanize_error(str(exc))
                )

        # 专科身份以注册表为准——模型回填的 key/name 只作为「它确实按本专科作答」的旁证
        result.specialty = self.spec.key
        result.specialty_name = self.spec.name
        result.status = "ok"
        result.error = ""
        result.prompt_id = self.spec.prompt_id
        result.prompt_version = versions.get(self.spec.prompt_id, "")
        result.latency_ms = timer.elapsed_ms
        result.model = self.gateway.provider(self.model_role).model_name

        # 模型可能给出越界等级（如 5），统一钳位后再进融合（第 40 节）
        result.urgency = int(RiskLevel.clamp(result.urgency))

        self._log_call(
            AgentUsage(
                agent_key=self.key,
                model=result.model,
                role=self.model_role.value,
                prompt_versions=versions,
                latency_ms=timer.elapsed_ms,
                status="ok",
            )
        )
        return result

    def _safe_model_name(self) -> str:
        """当前角色实际使用的模型名；取不到时返回空串。

        专供**错误路径**使用。失败分支里再让 `provider()` 抛一次异常，
        会把「模型欠费」这种真实原因覆盖成「拿不到模型名」，
        排查时反而看不到病根——所以在错误处理路径上，任何取元信息的动作
        都不能让自己成为新的故障点。

        正常情况下它和成功路径的 `self.gateway.provider(...).model_name`
        取到同一个值；只有「压根没配 API Key」这类情况才会返回空串，
        而那时确实也没有模型可言。
        """
        try:
            return self.gateway.provider(self.model_role).model_name
        except Exception:  # noqa: BLE001 - 错误路径上不允许制造二次故障
            return ""

    @staticmethod
    def _humanize_error(raw: str) -> str:
        """把底层错误压成一行**技术摘要**，写进 Trace 与数据库。

        不做脱敏——这里的内容只进日志和 traces 表，不展示给用户
        （面向用户的措辞由 `SpecialistResult.unavailable()` 生成）。
        只做单行化与截断，避免一次超长堆栈把 traces 表撑爆。
        """
        text = (raw or "").strip().replace("\n", " ")
        if len(text) > 200:
            text = text[:200] + "…"
        return text or "模型服务暂时不可用"

    def describe(self) -> dict[str, Any]:
        """能力自描述，MCP 工具描述就是从这里生成的（第 27 节）。"""
        info = super().describe()
        info.update(
            {
                "domain": self.spec.domain,
                "capabilities": list(self.spec.capabilities),
                "supports_image": self.spec.supports_image,
                "mcp_tool": self.spec.mcp_tool,
            }
        )
        return info


def build_specialist_agents(**kwargs: Any) -> dict[str, SpecialistAgent]:
    """按注册表配置构造全部专科 Agent（第 50 节 Agent Registry）。

    新增科室只需在 `config/agent_config.py` 的 `SPECIALTIES` 里加一条，
    本函数与 MCP 工具都会自动跟上。
    """
    return {spec.key: SpecialistAgent(spec, **kwargs) for spec in SPECIALTIES}


__all__ = [
    "SpecialistAgent",
    "build_specialist_agents",
    "get_specialty",
]
