@echo off
REM ===========================================================================
REM  Start the local inference engine llama-server (Windows cmd / PowerShell /
REM  PyCharm Terminal).
REM
REM  This is only a thin shell around scripts\serve_model.py -- ALL logic and
REM  ALL parameter documentation lives in that Python file (its parameter table
REM  matches scripts\serve_model.sh item by item).  The wrapper exists because
REM  double-clicking should work without activating a venv, and because PyCharm's
REM  Terminal cannot run the POSIX serve_model.sh.
REM
REM  ENCODING -- read before translating these comments
REM  --------------------------------------------------
REM  cmd.exe reads a .cmd file in the console OEM codepage (cp936 on this
REM  machine), so a UTF-8 Chinese comment becomes mojibake; inside a
REM  parenthesised block that mojibake can contain ')' or '"' and desynchronise
REM  the parser, after which cmd tries to execute fragments of the comments.
REM  This file is therefore intentionally ASCII-only.  Keep it that way; put
REM  Chinese prose in serve_model.py instead.
REM
REM  No PYTHONUTF8=1 here, on purpose.  serve.sh / dev.sh set it because
REM  LangGraph reads its OpenAPI spec without an explicit encoding and Python
REM  falls back to GBK.  serve_model.py is stdlib-only and reads no text files,
REM  whereas UTF-8 mode would garble its Chinese banner on a cp936 console.
REM  If this chain ever starts reading .env / json, add PYTHONUTF8=1 back.
REM
REM  Interpreter search: .venv -> py -3 -> python.  The launcher only uses the
REM  standard library, so any Python 3.8+ works.
REM
REM  Usage:  scripts\serve_model.cmd
REM          scripts\serve_model.cmd --verify
REM          scripts\serve_model.cmd --port 8081
REM          set PORT=8081 && scripts\serve_model.cmd
REM ===========================================================================

setlocal

if not exist "%~dp0serve_model.py" (
    echo ERROR: "%~dp0serve_model.py" not found.
    exit /b 1
)

set "PYARGS="
set "PY=%~dp0..\.venv\Scripts\python.exe"
if exist "%PY%" goto run

set "PY=python"
where py >nul 2>nul
if errorlevel 1 goto fallback_python
set "PY=py"
set "PYARGS=-3"
echo Note: no .venv found, using "py -3" (launcher is stdlib-only, any Python 3 works).
goto run

:fallback_python
echo Note: no .venv and no "py" launcher, using PATH python.

:run
"%PY%" %PYARGS% "%~dp0serve_model.py" %*
exit /b %ERRORLEVEL%
