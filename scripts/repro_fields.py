"""验证能让 3b 输出正确字段名的方案，打印完整原始输出对比。

对比三种结构化约束，全部在 rp1.5 + t0.6 下：
1. json_object（现状，弱约束，只保证合法JSON）
2. OpenAI 端点 response_format=json_schema（若 Ollama 0.34 支持）
3. 原生 /api/chat format schema（grammar 硬约束）
"""
import json
import sys
import time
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

OPENAI = "http://127.0.0.1:11434/v1/chat/completions"
NATIVE = "http://127.0.0.1:11434/api/chat"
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
        "specialty", "specialty_name", "symptoms_summary", "possible_directions",
        "supporting_symptoms", "uncertainties", "suggested_info", "suggested_exams",
        "urgency", "disclaimer",
    ],
}

OUT = []


def show(label: str, content: str, dt: float) -> None:
    OUT.append(f"\n===== [{label}] 耗时={dt:.0f}s =====")
    OUT.append(content[:600])
    OUT.append("=" * 60)


# 1. json_object（现状）
t0 = time.time()
try:
    r = requests.post(OPENAI, json={
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
        "temperature": 0.6, "max_tokens": 1024,
        "repeat_penalty": 1.5,
        "response_format": {"type": "json_object"},
    }, timeout=70)
    r.raise_for_status()
    show("1.json_object(现状)", r.json()["choices"][0]["message"]["content"], time.time() - t0)
except Exception as e:  # noqa: BLE001
    show("1.json_object(现状)", f"!!! {e}", time.time() - t0)

# 2. OpenAI 端点 json_schema
t0 = time.time()
try:
    r = requests.post(OPENAI, json={
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
        "temperature": 0.6, "max_tokens": 1024,
        "repeat_penalty": 1.5,
        "response_format": {"type": "json_schema", "json_schema": {"name": "sr", "schema": SCHEMA}},
    }, timeout=70)
    r.raise_for_status()
    show("2.openai_json_schema", r.json()["choices"][0]["message"]["content"], time.time() - t0)
except Exception as e:  # noqa: BLE001
    show("2.openai_json_schema", f"!!! {e}", time.time() - t0)

# 3. 原生 format schema（grammar 硬约束）
t0 = time.time()
try:
    r = requests.post(NATIVE, json={
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0.6, "repeat_penalty": 1.5, "num_predict": 1024},
    }, timeout=70)
    r.raise_for_status()
    show("3.native_format_schema", r.json()["message"]["content"], time.time() - t0)
except Exception as e:  # noqa: BLE001
    show("3.native_format_schema", f"!!! {e}", time.time() - t0)


Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital\logs\repro_fields.txt").write_text(
    "\n".join(OUT), encoding="utf-8"
)
print("done")
