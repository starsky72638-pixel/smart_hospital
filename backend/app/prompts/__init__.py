"""Prompt 管理层入口（对应完善程序文档第 30-33 节）。

对外只暴露两样东西：`PromptManager` 与一组 **Prompt id 常量**。

常量集中在这里的意义：Agent 代码里写 `PROMPT_ROUTING` 而不是 `"main_agent.routing"`，
拼错了在导入期就报错，而不是等到某次问诊时才 500（第 30 节要求 Prompt 不散落在实现中）。
"""

from __future__ import annotations

from app.prompts.blocks import (
    asked_questions_block,
    attachments_block,
    focus_questions_block,
    media_block,
    media_list_block,
    question_list_block,
    risk_block,
    specialist_block,
    specialty_catalog_block,
    symptom_block,
)
from app.prompts.manager import (
    CONTEXT_MARKER,
    PROMPTS_DIR,
    PromptManager,
    PromptNotFoundError,
    PromptRenderError,
    PromptTemplate,
    get_prompt_manager,
    reset_prompt_manager,
)

# ---- 公共层（第 32 节 Level 2：Medical Safety）----
PROMPT_SAFETY = "common.safety"
PROMPT_UNCERTAINTY = "common.uncertainty"
PROMPT_OUTPUT_FORMAT = "common.output_format"
PROMPT_DISCLAIMER = "common.disclaimer"

# ---- 主 Agent（第 32 节 Level 1 + Level 4）----
PROMPT_MAIN_SYSTEM = "main_agent.system"
PROMPT_INPUT_ANALYSIS = "main_agent.input_analysis"
PROMPT_SYMPTOM_EXTRACTION = "main_agent.symptom_extraction"
PROMPT_MULTIMODAL_ANALYSIS = "main_agent.multimodal_analysis"
PROMPT_RISK_ANALYSIS = "main_agent.risk_analysis"
PROMPT_RISK_REVIEW = "main_agent.risk_review"
PROMPT_ROUTING = "main_agent.routing"
PROMPT_FOLLOWUP = "main_agent.followup"
PROMPT_FUSION = "main_agent.fusion"
PROMPT_FINAL_ANSWER = "main_agent.final_answer"

#: 主 Agent 的静态层，按第 32 节的层级顺序（System → Safety → Output Format）
MAIN_AGENT_STATIC_LAYERS: tuple[str, ...] = (
    PROMPT_MAIN_SYSTEM,
    PROMPT_SAFETY,
    PROMPT_OUTPUT_FORMAT,
)

#: 专科 Agent 的公共静态层（第 32 节 Level 2 必须对所有 Agent 生效）
SPECIALIST_STATIC_LAYERS: tuple[str, ...] = (
    PROMPT_SAFETY,
    PROMPT_OUTPUT_FORMAT,
)


def specialist_prompt_id(specialty_key: str) -> str:
    """`dermatology` → `specialist.dermatology`。

    与 `config/agent_config.py` 里 `SpecialtySpec.prompt_id` 的约定保持一致；
    这里再提供一个函数是为了让拼装 id 的地方不必各自 `f"specialist.{key}"`。
    """
    return f"specialist.{specialty_key}"


__all__ = [
    "CONTEXT_MARKER",
    "MAIN_AGENT_STATIC_LAYERS",
    "PROMPT_DISCLAIMER",
    "PROMPT_FINAL_ANSWER",
    "PROMPT_FOLLOWUP",
    "PROMPT_FUSION",
    "PROMPT_INPUT_ANALYSIS",
    "PROMPT_MAIN_SYSTEM",
    "PROMPT_MULTIMODAL_ANALYSIS",
    "PROMPT_OUTPUT_FORMAT",
    "PROMPT_RISK_ANALYSIS",
    "PROMPT_RISK_REVIEW",
    "PROMPT_ROUTING",
    "PROMPT_SAFETY",
    "PROMPT_SYMPTOM_EXTRACTION",
    "PROMPT_UNCERTAINTY",
    "PROMPTS_DIR",
    "PromptManager",
    "PromptNotFoundError",
    "PromptRenderError",
    "PromptTemplate",
    "SPECIALIST_STATIC_LAYERS",
    "asked_questions_block",
    "attachments_block",
    "focus_questions_block",
    "get_prompt_manager",
    "media_block",
    "media_list_block",
    "question_list_block",
    "reset_prompt_manager",
    "risk_block",
    "specialist_block",
    "specialist_prompt_id",
    "specialty_catalog_block",
    "symptom_block",
]
