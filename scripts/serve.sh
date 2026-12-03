#!/usr/bin/env sh
# Start the FastAPI backend (Git Bash / WSL / macOS / Linux).
# The backend also serves the frontend at "/", so one URL is enough.
#
# PYTHONUTF8=1 is required on zh-CN Windows -- see scripts/dev.sh for details.
#
# 解释器为什么要显式指向 .venv
# ----------------------------
# 裸 `python` 会落到**系统解释器**（本机是 C:\Program Files\Python313），
# 依赖一个都没装在那里，报出来的是：
#     No module named 'uvicorn'
# 看起来很像是"依赖没装"，于是人会去重装一遍依赖——白忙一场，
# 真正的原因只是**用错了解释器**。项目依赖全在 .venv 里，
# 所以这里主动找它，而不是指望调用者先 activate。
#
# Usage:  ./scripts/serve.sh
#         ./scripts/serve.sh --port 9000

set -e
export PYTHONUTF8=1

# 先算出项目根的**绝对路径**。下面要 cd 进 backend/，任何相对路径都会
# 在 cd 之后指向别处——这里踩过一次：`PY=.venv/Scripts/python.exe` 看着对，
# cd backend 之后就成了 backend/.venv/...，报的是
# `line 34: .../backend/.venv/Scripts/python.exe: No such file or directory`。
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Windows 的 venv 解释器在 Scripts/，POSIX 在 bin/
if [ -x "$ROOT/.venv/Scripts/python.exe" ]; then
    PY="$ROOT/.venv/Scripts/python.exe"
elif [ -x "$ROOT/.venv/bin/python" ]; then
    PY="$ROOT/.venv/bin/python"
else
    echo "警告：找不到 .venv，回退到 PATH 上的 python —— 依赖可能没装" >&2
    PY="python"
fi

cd "$ROOT/backend"
exec "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload "$@"
