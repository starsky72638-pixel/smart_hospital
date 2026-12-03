"""验证 openai SDK 的 extra_body 是否真的把 repeat_penalty 传给了 Ollama。

模拟 providers.py 的调用路径，打印原始返回。
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital")
sys.path.insert(0, str(ROOT / "backend"))

from app.prompts.manager import PromptManager  # noqa: E402
from app.prompts import (  # noqa: E402
    PROMPT_SAFETY,
    PROMPT_UNCERTAINTY,
    PROMPT_OUTPUT_FORMAT,
)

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


async def main() -> None:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key="ollama",
        base_url="http://127.0.0.1:11434/v1",
        timeout=120,
        max_retries=0,
    )

    # 完全模拟 providers.py 的方式：extra_body 传 repeat_penalty
    kwargs = {
        "model": "qwen2.5vl:3b",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ],
        "temperature": 0.6,
        "max_tokens": 1024,
        "response_format": {"type": "json_object"},
        "extra_body": {"repeat_penalty": 1.5},
    }
    resp = await client.chat.completions.create(**kwargs)
    content = resp.choices[0].message.content
    lines = ["=== openai SDK + extra_body(repeat_penalty=1.5) 原始返回 ===", content]
    Path(r"C:\Users\lenovo\PycharmProjects\smart_hospital\logs\repro_sdk.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print("done")
    await client.close()


if __name__ == "__main__":
    asyncio.run(main())
