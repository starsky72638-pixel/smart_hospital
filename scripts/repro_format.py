"""验证 Ollama 原生 structured output（format 参数传 JSON Schema）对 qwen2.5vl:3b
是否能让它稳定输出正确字段，替代 OpenAI 兼容端点的弱约束 json_object。
"""
import json
import sys
from pathlib import Path

import requests

ROOT = Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital")
sys.path.insert(0, str(ROOT / "backend"))

from app.prompts.manager import PromptManager  # noqa: E402
from app.prompts import (  # noqa: E402
    PROMPT_SAFETY,
    PROMPT_UNCERTAINTY,
    PROMPT_OUTPUT_FORMAT,
)

NATIVE = "http://127.0.0.1:11434/api/chat"
OPENAI = "http://127.0.0.1:11434/v1/chat/completions"
MODEL = "qwen2.5vl:3b"

pm = PromptManager()
policy = pm.compose(PROMPT_SAFETY, PROMPT_UNCERTAINTY, PROMPT_OUTPUT_FORMAT)
static, ctx = pm.split_context("specialist.ophthalmology")
SYSTEM = "\n\n---\n\n".join([policy, static])
USER = pm.render_text(
    ctx,
    user_text="右眼红痒三四天，早上分泌物多，没有视力下降",
    symptom_block="部位：右眼\n主要症状：眼红、瘙痒、分泌物\n持续时间：三四天\n时间特点：早晨明显",
    media_block="（本轮无图片）",
    focus_questions="（无）",
    guideline="",
)

# SpecialistResult 的完整 JSON Schema（含 specialty 必填）
SCHEMA = {
    "type": "object",
    "properties": {
        "specialty": {"type": "string"},
        "specialty_name": {"type": "string"},
        "symptoms_summary": {"type": "string"},
        "possible_directions": {"type": "array", "items": {"type": "string"}},
        "supporting_symptoms": {"type": "array", "items": {"type": "string"}},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
        "suggested_info": {"type": "array", "items": {"type": "string"}},
        "suggested_exams": {"type": "array", "items": {"type": "string"}},
        "urgency": {"type": "integer"},
        "disclaimer": {"type": "string"},
    },
    "required": [
        "specialty",
        "specialty_name",
        "symptoms_summary",
        "possible_directions",
        "supporting_symptoms",
        "uncertainties",
        "suggested_info",
        "suggested_exams",
        "urgency",
        "disclaimer",
    ],
}


def call_native(label: str) -> None:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ],
        "format": SCHEMA,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 1024},
    }
    try:
        r = requests.post(NATIVE, json=payload, timeout=90)
        r.raise_for_status()
        data = r.json()
        print(f"\n===== 原生 format schema [{label}] =====")
        print(data["message"]["content"])
        print("=" * 60)
    except requests.exceptions.ReadTimeout:
        print(f"\n===== 原生 format schema [{label}] =====\n!!! 90秒超时（死循环）")
    except Exception as e:  # noqa: BLE001
        print(f"\n===== 原生 format schema [{label}] =====\n!!! 异常: {e}")


def call_openai_json_schema(label: str) -> None:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "specialist_result", "schema": SCHEMA},
        },
        "temperature": 0.3,
        "max_tokens": 1024,
    }
    try:
        r = requests.post(OPENAI, json=payload, timeout=90)
        r.raise_for_status()
        data = r.json()
        print(f"\n===== OpenAI json_schema [{label}] =====")
        print(data["choices"][0]["message"]["content"])
        print("=" * 60)
    except requests.exceptions.ReadTimeout:
        print(f"\n===== OpenAI json_schema [{label}] =====\n!!! 90秒超时（死循环）")
    except Exception as e:  # noqa: BLE001
        print(f"\n===== OpenAI json_schema [{label}] =====\n!!! 异常: {e}")


def main() -> None:
    print(f"Ollama 0.34.2 | model={MODEL}")
    print("SYSTEM len =", len(SYSTEM), "| USER len =", len(USER))
    # 原生 format schema
    call_native("第1次")
    # OpenAI 兼容端点 json_schema（可能 0.34.2 还不支持）
    call_openai_json_schema("第1次")


if __name__ == "__main__":
    main()
