@echo off
REM Start the Trier Study Assistant chat app in your browser.
REM Needs Ollama running (llama icon near the clock). Close this window to stop the app.
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
echo Starting the Trier Study Assistant at http://localhost:8501 ...
start "" http://localhost:8501
.venv\Scripts\python.exe -m streamlit run app.py
pause
