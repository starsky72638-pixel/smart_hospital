"""独立安全层入口（对应完善程序文档第 41、49 节）。

调用方只应该 import 本模块，不要直接去碰 `config/risk_rules.json` 的形状——
规则文件的字段名将来可能调整，而这里暴露的函数签名是稳定的。
"""

from __future__ import annotations

from app.safety.guardrail import (
    DISCLAIMER_TEXT,
    VIOLATION_NOTICE,
    InputScreening,
    OutputReview,
    OutputViolationHit,
    RuleHit,
    emergency_response_text,
    ensure_disclaimer,
    review_output,
    sanitize_output,
    screen_input,
)

__all__ = [
    "DISCLAIMER_TEXT",
    "VIOLATION_NOTICE",
    "InputScreening",
    "OutputReview",
    "OutputViolationHit",
    "RuleHit",
    "emergency_response_text",
    "ensure_disclaimer",
    "review_output",
    "sanitize_output",
    "screen_input",
]
