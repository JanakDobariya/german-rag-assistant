@echo off
REM One-click setup for the Trier Study Assistant (Windows)
cd /d "%~dp0"

echo [1/4] Creating virtual environment...
python -m venv .venv || (echo Python not found. Install Python 3.10+ and tick "Add to PATH". & pause & exit /b 1)

echo [2/4] Activating it...
call .venv\Scripts\activate.bat

echo [3/4] Installing packages (this can take a few minutes)...
python -m pip install --upgrade pip
pip install -r requirements.txt

echo [4/4] Creating .env from template...
if not exist .env copy .env.example .env

echo.
echo Done! Next steps:
echo   1. Open .env and set LLM_PROVIDER plus your API key (or use ollama).
echo   2. Run:  .venv\Scripts\activate  then  python -m src.hello_llm
pause
