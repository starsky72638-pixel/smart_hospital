"""测试 OpenAI 兼容端点 /v1/chat/completions 是否接受 repeat_penalty / options 透传。
"""
import json
import sys
import time
from pathlib import Path

import requests

OPENAI = "http://127.0.0.1:11434/v1/chat/completions"
MODEL = "qwen2.5vl:3b"

# 极简 prompt，只测参数是否被接受 + 是否打破死循环
SYS = "你是助手，只输出一个 JSON 对象：{\"a\": 1, \"b\": [\"x\"], \"c\": \"短句\"}，不要别的。"
USR = "输出该 JSON。"


def test(label: str, payload_extra: dict) -> None:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": USR},
        ],
        "temperature": 0.8,
        "max_tokens": 512,
    }
    payload.update(payload_extra)
    t0 = time.time()
    try:
        r = requests.post(OPENAI, json=payload, timeout=60)
        dt = time.time() - t0
        if r.status_code != 200:
            print(f"[{label}] HTTP {r.status_code} {r.text[:200]}")
            return
        data = r.json()
        content = data["choices"][0]["message"]["content"]
        print(f"[{label}] OK 耗时={dt:.0f}s 输出={content[:200]!r}")
    except requests.exceptions.ReadTimeout:
        print(f"[{label}] TIMEOUT 耗时={time.time()-t0:.0f}s")
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] ERROR {e}")


def main() -> None:
    # 1. 顶层 repeat_penalty
    test("顶层repeat_penalty", {"repeat_penalty": 1.5})
    # 2. options 透传
    test("options透传", {"options": {"repeat_penalty": 1.5}})
    # 3. extra_body 是 openai sdk 的事，这里直接测裸 requests


if __name__ == "__main__":
    main()
