"""复现 risk_analysis 节点「输出 list 而非 object」的根因。

直接调 Ollama，拿到模型的完整原始输出，坐实：
  - 是否输出超长打满 max_tokens 被截断
  - 顶层 { 是否未闭合，内部 [... ] 是否闭合（导致 extract_json 抓到 list）
"""
import sys, json, time
sys.path.insert(0, r"C:\Users\lenovo\PycharmProjects\smart_hospital\backend")

import requests
from app.schemas.agent_io import RiskAssessment
from app.models.gateway import _schema_payload
from app.models.json_utils import extract_json

URL = "http://127.0.0.1:11434/v1/chat/completions"

PROMPT = """# 任务：识别高风险情况

这个节点的优先级高于其他所有分析节点。你的目标是**宁可高估，不可漏判**。

## 必须警惕的高风险征象

- 突发严重症状（突然出现、迅速加重）
- 意识异常（意识模糊、昏迷、抽搐、晕厥）
- 严重外伤（骨折、开放性伤口、高处坠落、车祸）
- 突发视力异常（突然看不清、视野缺失、眼前一黑）
- 呼吸困难（喘不上气、窒息感、喉头水肿）
- 严重出血（大出血、呕血、咯血、便血不止）
- 严重感染风险（高热不退伴寒战、皮肤大面积红肿热痛、伤口化脓扩散）
- 肢体麻木无力、肢体发凉发紫（提示神经血管受累）
- 严重过敏反应（全身风团伴呼吸困难、喉头肿胀）
- 涉及自伤的表述

## 判定风险等级

- 4 级 紧急风险 —— 存在上述任一征象，建议立即急诊
- 3 级 需要尽快就医 —— 症状明显且可能进展
- 2 级 建议近期就医
- 1 级 建议关注
- 0 级 一般咨询

## 输出 JSON

{
  "level": 0,
  "is_emergency": false,
  "needs_immediate_care": false,
  "signals": ["命中的危险信号，没有则空数组"],
  "rationale": "判断依据，一到两句"
}

## 用户本轮原始描述

右眼红痒三四天，早上分泌物多，没有视力下降
"""

def call(schema_mode, max_tokens, repeat_penalty, temperature):
    body = {
        "model": "qwen2.5vl:3b",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "repeat_penalty": repeat_penalty,
        "stream": False,
    }
    if schema_mode == "json_schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": _schema_payload(RiskAssessment)},
        }
    elif schema_mode == "json_object":
        body["response_format"] = {"type": "json_object"}

    t0 = time.perf_counter()
    r = requests.post(URL, json=body, timeout=180)
    dt = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    j = r.json()
    text = j["choices"][0]["message"]["content"] or ""
    usage = j.get("usage", {})
    return text, dt, usage


def run(tag, **kw):
    print("=" * 70)
    print(f"变体: {tag}")
    try:
        text, dt, usage = call(**kw)
        print(f"耗时={dt:.0f}ms | 输出长度={len(text)}字 | tokens in/out="
              f"{usage.get('prompt_tokens')}/{usage.get('completion_tokens')}")
        print(f"--- 原始输出开头 300 字 ---")
        print(text[:300])
        print(f"--- 原始输出结尾 300 字 ---")
        print(text[-300:])
        # 用项目同款 extract_json 试解析
        try:
            parsed = extract_json(text)
            print(f">>> extract_json 结果类型: {type(parsed).__name__}")
            if isinstance(parsed, list):
                print(f">>> 抓到的是 list！长度={len(parsed)}，首个元素前 200 字: {str(parsed[0])[:200]}")
        except Exception as e:
            print(f">>> extract_json 抛错: {e}")
    except Exception as e:
        print(f"!!! 调用失败: {e}")


if __name__ == "__main__":
    # 1. 当前项目配置：json_schema + t0.6 + rp1.5 + max1024
    run("现状 json_schema/t0.6/rp1.5/max1024",
        schema_mode="json_schema", max_tokens=1024, repeat_penalty=1.5, temperature=0.6)
    # 2. 更小上限：看是否不截断就能闭合
    run("json_schema/t0.6/rp1.5/max256",
        schema_mode="json_schema", max_tokens=256, repeat_penalty=1.5, temperature=0.6)
