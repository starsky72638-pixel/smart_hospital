"""测试参数组合能否让 qwen2.5vl:3b 稳定输出专科 JSON。

已验证：三种结构化约束（json_object / format schema / json_schema）在
temperature=0.3 + repeat_penalty=1.1(默认) 下全部死循环。
本脚本测试：提高 repeat_penalty + 温度 + 精简 schema 的组合。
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

# 精简 schema：只留模型真正需要思考的业务字段（去掉 specialty/specialty_name/
# disclaimer 这些框架负责或固定的字段）
SCHEMA_TIGHT = {
    "type": "object",
    "properties": {
        "symptoms_summary": {"type": "string"},
        "possible_directions": {"type": "array", "items": {"type": "string"}},
        "supporting_symptoms": {"type": "array", "items": {"type": "string"}},
        "uncertainties": {"type": "array", "items": {"type": "string"}},
        "suggested_info": {"type": "array", "items": {"type": "string"}},
        "suggested_exams": {"type": "array", "items": {"type": "string"}},
        "urgency": {"type": "integer"},
    },
    "required": [
        "symptoms_summary",
        "possible_directions",
        "supporting_symptoms",
        "uncertainties",
        "suggested_info",
        "suggested_exams",
        "urgency",
    ],
}

RESULTS = []


def run(label: str, *, temp: float, rp: float, fmt) -> None:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ],
        "stream": False,
        "options": {
            "temperature": temp,
            "repeat_penalty": rp,
            "num_predict": 1024,
        },
    }
    if fmt is not None:
        payload["format"] = fmt

    t0 = time.time()
    try:
        r = requests.post(NATIVE, json=payload, timeout=70)
        dt = time.time() - t0
        r.raise_for_status()
        data = r.json()
        content = data["message"]["content"]
        ok = content.strip().startswith("{")
        RESULTS.append(f"[{label}] OK={ok} 耗时={dt:.0f}s 输出={len(content)}字\n{content[:400]}")
    except requests.exceptions.ReadTimeout:
        dt = time.time() - t0
        RESULTS.append(f"[{label}] TIMEOUT 耗时={dt:.0f}s（死循环）")
    except Exception as e:  # noqa: BLE001
        dt = time.time() - t0
        RESULTS.append(f"[{label}] ERROR 耗时={dt:.0f}s {e}")


def main() -> None:
    out = []
    out.append(f"model={MODEL} | SYSTEM={len(SYSTEM)}字 USER={len(USER)}字")
    out.append("=" * 70)

    # 组合1：精简 schema + 温度0.6 + repeat_penalty 1.3
    run("精简schema+t0.6+rp1.3", temp=0.6, rp=1.3, fmt=SCHEMA_TIGHT)
    # 组合2：精简 schema + 温度0.8 + repeat_penalty 1.5
    run("精简schema+t0.8+rp1.5", temp=0.8, rp=1.5, fmt=SCHEMA_TIGHT)
    # 组合3：完整 schema + 温度0.6 + repeat_penalty 1.3
    run("完整schema+t0.6+rp1.3", temp=0.6, rp=1.3, fmt=SCHEMA_TIGHT)

    out.extend(RESULTS)
    out.append("=" * 70)
    text = "\n".join(out)
    Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital\logs\repro_tune.txt").write_text(
        text, encoding="utf-8"
    )
    print("done, wrote logs/repro_tune.txt")


if __name__ == "__main__":
    main()
