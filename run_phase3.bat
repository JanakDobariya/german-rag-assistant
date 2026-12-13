@echo off
REM Phase 3 check: build the vector store and run demo searches.
REM Output is shown here and saved to data\processed\phase3_log.txt
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set LOG=data\processed\phase3_log.txt

echo Building vector store (first run downloads the model, ~1 GB)...
.venv\Scripts\python.exe -m src.vector_store build > "%LOG%" 2>&1
.venv\Scripts\python.exe -m src.vector_store demo >> "%LOG%" 2>&1
echo ===== DONE ===== >> "%LOG%"
type "%LOG%"
echo.
echo Finished. Log saved to %LOG%
pause
