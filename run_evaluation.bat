@echo off
REM Full evaluation: asks the LLM all test questions (about 1 hour on a laptop CPU).
REM Needs Ollama running. Results: eval\results.md   Log: data\processed\eval_log.txt
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set LOG=data\processed\eval_log.txt
echo Running the full evaluation - this takes a while. You can keep working.
.venv\Scripts\python.exe -u -m src.evaluate full --k 1 3 5 8 > "%LOG%" 2>&1
echo ===== DONE ===== >> "%LOG%"
type "%LOG%"
pause
