@echo off
rem One-click start for the offline document chatbot (this PC only).
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo Python environment not found at %PYTHON_EXE%.
    echo Create it first:  uv venv --python 3.12 .venv  ^&^&  uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
    exit /b 1
)

rem Make sure the local Ollama server is running (it normally starts with Windows).
curl -s -m 3 http://127.0.0.1:11434/api/version >nul 2>&1
if errorlevel 1 (
    echo Starting Ollama...
    if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
        start "" /min "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" serve
    ) else (
        start "" /min ollama serve
    )
    timeout /t 5 /nobreak >nul
)

curl -s -m 5 http://127.0.0.1:11434/api/version >nul 2>&1
if errorlevel 1 (
    echo Ollama is not responding on http://127.0.0.1:11434. Start the Ollama app and run this again.
    pause
    exit /b 1
)

echo Starting the chatbot. The browser opens automatically; keep this window open.
"%PYTHON_EXE%" run.py --local-only
pause
