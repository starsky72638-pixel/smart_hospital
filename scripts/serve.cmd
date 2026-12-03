@echo off
REM Start the FastAPI backend (Windows cmd / PowerShell / PyCharm terminal).
REM The backend also serves the frontend at "/", so one URL is enough.
REM
REM PYTHONUTF8=1 is required on zh-CN Windows -- see scripts\dev.cmd for details.
REM
REM 解释器为什么要显式指向 .venv
REM ----------------------------
REM 裸 python 会落到**系统解释器**（本机是 C:\Program Files\Python313），
REM 依赖一个都没装在那里，报出来的是：
REM     No module named 'uvicorn'
REM 看起来很像是"依赖没装"，于是人会去重装一遍依赖——白忙一场，
REM 真正的原因只是**用错了解释器**。项目依赖全在 .venv 里，
REM 所以这里主动找它，而不是指望调用者先 activate。
REM
REM Usage:  scripts\serve.cmd
REM         scripts\serve.cmd --port 9000

set PYTHONUTF8=1
REM 用 %~dp0 拼**绝对**路径。写成相对的 ".venv\Scripts\python.exe" 看着对，
REM 但下面要 cd 进 backend\，相对路径就变成 backend\.venv\... 找不到了。
if exist "%~dp0..\.venv\Scripts\python.exe" (
    set "PY=%~dp0..\.venv\Scripts\python.exe"
) else (
    echo 警告：找不到 .venv，回退到 PATH 上的 python —— 依赖可能没装
    set "PY=python"
)
cd /d "%~dp0..\backend"
%PY% -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload %*
