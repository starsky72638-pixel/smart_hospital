"""复现眼科专科结构化输出失败，对比不同 prompt 变体下 3b 的真实输出。

目的：坐实「response_format=json_object 不约束字段名，3b 输出 action/answer
而非模板 10 字段」这一根因，并找出最有效的修法。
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

OLLAMA = "http://127.0.0.1:11434/v1/chat/completions"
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

# 眼科模板里要求的 10 字段 schema（去掉框架负责的 specialty/specialty_name，
# 只剩模型真正需要输出的业务字段）
SCHEMA_TIGHT = """{
  "symptoms_summary": "相关症状总结",
  "possible_directions": ["可能方向"],
  "supporting_symptoms": ["支持症状"],
  "uncertainties": ["不确定因素"],
  "suggested_info": ["建议补充信息"],
  "suggested_exams": ["建议检查方向"],
  "urgency": 0,
  "disclaimer": "本分析由 AI 生成，仅供参考"
}"""


def call(user_text: str, *, use_json_format: bool, label: str) -> str:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.3,
        "max_tokens": 1024,
    }
    if use_json_format:
        payload["response_format"] = {"type": "json_object"}
    r = requests.post(OLLAMA, json=payload, timeout=180)
    r.raise_for_status()
    data = r.json()
    text = data["choices"][0]["message"]["content"]
    print(f"\n===== 变体[{label}]  use_json_format={use_json_format} =====")
    print(text)
    print("=" * 60)
    return text


def main() -> None:
    print("SYSTEM len =", len(SYSTEM), "| USER(len) =", len(USER))
    print("=" * 70)

    # 变体 1：现状复现 —— schema 在 system，response_format=json_object
    call(USER, use_json_format=True, label="现状复现")

    # 变体 2：schema 追加到 user 末尾 + 强化指令，仍开 json_object
    user2 = USER + "\n\n请只输出一个 JSON 对象，字段名必须严格如下（不要自己发明字段）：\n" + SCHEMA_TIGHT
    call(user2, use_json_format=True, label="schema放user末尾+强化")

    # 变体 3：不开 response_format，靠 schema 放 user 末尾
    call(user2, use_json_format=False, label="无json_format+强化")


if __name__ == "__main__":
    main()
