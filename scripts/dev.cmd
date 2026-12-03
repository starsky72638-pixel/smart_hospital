@echo off
REM Launch the LangGraph dev server (Windows cmd / PowerShell / PyCharm terminal).
REM
REM Why this wrapper exists:
REM   LangGraph 1.x reads its OpenAPI spec without specifying an encoding, so on
REM   zh-CN Windows Python falls back to GBK and crashes with UnicodeDecodeError.
REM   PYTHONUTF8=1 forces UTF-8 mode. Do NOT remove it.
REM
REM 为什么用 `python -m langgraph_cli` 而不是 `langgraph`
REM -----------------------------------------------
REM langgraph 这个命令**不在 PATH 上**——它只是 .venv\Scripts\ 下的一个 exe。
REM 直接敲会得到 `langgraph: command not found`，而文档又说这是"方式 B"，
REM 于是看起来像功能坏了。venv 里当然也没法用 `python -m langgraph`
REM （发行名是 langgraph-cli，模块名是 langgraph_cli，两者不一致）。
REM 走 .venv 的 python 再 `-m langgraph_cli` 是唯一不依赖 activate 的写法。
REM
REM Usage:  scripts\dev.cmd
REM         scripts\dev.cmd --port 8000

set PYTHONUTF8=1
REM 用 %~dp0 拼**绝对**路径。写成相对的 ".venv\Scripts\python.exe" 看着对，
REM 但下面要 cd 进 backend\，相对路径就变成 backend\.venv\... 找不到了。
if exist "%~dp0..\.venv\Scripts\python.exe" (
    set "PY=%~dp0..\.venv\Scripts\python.exe"
) else (
    echo 警告：找不到 .venv，回退到 PATH 上的 python —— 依赖可能没装
    set "PY=python"
)
REM langgraph.json lives in backend\ -- must run from there
cd /d "%~dp0..\backend"
%PY% -m langgraph_cli dev %*
