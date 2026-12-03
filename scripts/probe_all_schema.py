"""验证修好后的 _schema_payload 对全部 8 个输出 schema 都能被 Ollama 接受。

逐个调用 Ollama（max_tokens 很小，只关心 HTTP 状态码），找出任何仍报 400 的 schema。
"""
import json
import sys
import requests

OLLAMA = "http://127.0.0.1:11434/v1/chat/completions"
MODEL = "qwen2.5vl:3b"
PROMPT = "请输出符合给定 schema 的 JSON。"


def call(name: str, schema: dict) -> bool:
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "输出 JSON。"},
            {"role": "user", "content": PROMPT},
        ],
        "temperature": 0.6,
        "max_tokens": 64,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": schema},
        },
    }
    try:
        r = requests.post(OLLAMA, json=body, timeout=120)
        if r.status_code == 200:
            print(f"[OK]   {name}")
            return True
        try:
            err = r.json()
            msg = json.dumps(err, ensure_ascii=False)
        except Exception:
            msg = r.text
        print(f"[FAIL] {name} -> {msg[:260]}")
        return False
    except Exception as e:
        print(f"[EXC]  {name} -> {e}")
        return False


def main() -> None:
    sys.path.insert(0, r"C:\Users\lenovo\PycharmProjects\smart_hospital\backend")
    from app.schemas.agent_io import (
        FinalAnswer,
        FollowUpDecision,
        FusionResult,
        InputAnalysis,
        MultimodalAnalysis,
        RiskAssessment,
        RoutingDecision,
        SpecialistResult,
    )
    from app.models.gateway import _schema_payload

    schemas = [
        InputAnalysis,
        MultimodalAnalysis,
        RiskAssessment,
        RoutingDecision,
        FollowUpDecision,
        FusionResult,
        FinalAnswer,
        SpecialistResult,
    ]

    ok = 0
    total = len(schemas)
    for cls in schemas:
        if call(cls.__name__, _schema_payload(cls)):
            ok += 1
    print("=" * 70)
    print(f"结果：{ok}/{total} 通过")
    if ok != total:
        print("仍有 schema 被 Ollama 拒绝，需进一步处理（重点看 additionalProperties:true / 嵌套 $defs）")


if __name__ == "__main__":
    main()
