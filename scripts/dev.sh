#!/usr/bin/env sh
# Launch the LangGraph dev server (Git Bash / WSL / macOS / Linux).
#
# Why this wrapper exists:
#   LangGraph 1.x reads its OpenAPI spec without specifying an encoding, so on
#   zh-CN Windows Python falls back to GBK and crashes with UnicodeDecodeError.
#   PYTHONUTF8=1 forces UTF-8 mode. Do NOT remove it.
#
# 为什么用 `python -m langgraph_cli` 而不是 `langgraph`
# -----------------------------------------------
# `langgraph` 这个命令**不在 PATH 上**——它只是 .venv/Scripts/ 下的一个 exe。
# 直接敲会得到 `langgraph: command not found`，而文档又说这是"方式 B"，
# 于是看起来像功能坏了。venv 里当然也没法用 `python -m langgraph`
# （发行名是 langgraph-cli，模块名是 langgraph_cli，两者不一致）。
# 走 .venv 的 python 再 `-m langgraph_cli` 是唯一不依赖 activate 的写法。
#
# Usage:  ./scripts/dev.sh
#         ./scripts/dev.sh --port 8000

set -e
export PYTHONUTF8=1

# 绝对路径，理由同 serve.sh：下面要 cd 进 backend/，相对路径会跟着漂。
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
    PY="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/.venv/bin/python" ]; then
    PY="$ROOT/.venv/bin/python"
else
    echo "警告：找不到 .venv，回退到 PATH 上的 python —— 依赖可能没装" >&2
    PY="python"
fi

# langgraph.json 位于 backend/，必须在那个目录下执行
cd "$ROOT/backend"
exec "$PY" -m langgraph_cli dev "$@"
