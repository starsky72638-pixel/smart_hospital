"""探测 Ollama 对几种 JSON Schema 变体的真实支持，一次定准修法。

测试点：
  1. 现状 _schema_payload（只有 properties，含 $ref 无 $defs）-> 预期 400
  2. 完整 model_json_schema（含 $defs）-> 看 Ollama 是否自己解析 $ref
  3. 手动展开 $ref 后的 schema -> 看是否能 200
  4. 带 additionalProperties 的 dict 字段 -> 看是否 400
"""
import json
import sys
import requests

OLLAMA = "http://127.0.0.1:11434/v1/chat/completions"
MODEL = "qwen2.5vl:3b"

# 一个极简 prompt，只关心 HTTP 状态码与错误，不关心输出质量
PROMPT = "请输出符合给定 schema 的 JSON。"


def call(name: str, schema: dict) -> None:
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
        text = r.text
        if r.status_code == 200:
            print(f"[{name}] 200 OK  -> {text[:120]}")
        else:
            # 提取错误信息
            try:
                err = r.json()
                msg = json.dumps(err, ensure_ascii=False)
            except Exception:
                msg = text
            print(f"[{name}] {r.status_code} FAIL -> {msg[:300]}")
    except Exception as e:
        print(f"[{name}] EXC -> {e}")


def main() -> None:
    sys.path.insert(0, r"C:\Users\lenovo\PycharmProjects\smart_hospital\backend")
    from app.schemas.agent_io import InputAnalysis, MultimodalAnalysis, RoutingDecision
    from app.models.gateway import _schema_payload

    # 1. 现状：只有 properties（含 $ref 无 $defs）
    print("=" * 70)
    print("测试1：现状 _schema_payload（含 $ref 无 $defs）")
    call("现状InputAnalysis", _schema_payload(InputAnalysis))

    # 2. 完整 model_json_schema（含 $defs）
    print("=" * 70)
    print("测试2：完整 model_json_schema（含 $defs，让 Ollama 自己解析 $ref）")
    full = InputAnalysis.model_json_schema()
    call("完整schema含defs", full)

    # 3. 手动展开 $ref 后的 schema
    print("=" * 70)
    print("测试3：展开 $ref 后的 InputAnalysis")
    def expand(node, defs):
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node["$ref"]
                key = ref.split("/")[-1]
                return expand(defs.get(key, {}), defs)
            out = {}
            for k, v in node.items():
                if k in ("title", "description", "default", "$defs"):
                    continue
                out[k] = expand(v, defs)
            return out
        if isinstance(node, list):
            return [expand(x, defs) for x in node]
        return node

    raw = InputAnalysis.model_json_schema()
    defs = raw.get("$defs", {})
    expanded = expand(raw, defs)
    call("展开ref后InputAnalysis", expanded)

    # 4. 带 additionalProperties 的 dict 字段
    print("=" * 70)
    print("测试4：RoutingDecision（含 additionalProperties 的 dict 字段）")
    call("RoutingDecision现状", _schema_payload(RoutingDecision))

    print("=" * 70)
    print("done")


if __name__ == "__main__":
    main()
