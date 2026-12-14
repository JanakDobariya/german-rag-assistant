@echo off
REM Phase 4 check: answer demo questions with citations.
REM Needs Ollama running (llama icon near the clock) and the vector store from Phase 3.
REM Output is shown here and saved to data\processed\phase4_log.txt
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set LOG=data\processed\phase4_log.txt

echo Answering demo questions (each can take up to a minute on a laptop)...
.venv\Scripts\python.exe -u -m src.rag demo > "%LOG%" 2>&1
echo ===== DONE ===== >> "%LOG%"
type "%LOG%"
echo.
echo Finished. Log saved to %LOG%
pause
