@echo off
REM Re-chunk the PDFs and rebuild the vector store (run after changing ingest.py).
REM Output is shown here and saved to data\processed\rebuild_log.txt
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set LOG=data\processed\rebuild_log.txt
.venv\Scripts\python.exe -u -m src.ingest > "%LOG%" 2>&1
.venv\Scripts\python.exe -u -m src.vector_store build >> "%LOG%" 2>&1
.venv\Scripts\python.exe -u -m src.evaluate retrieval --k 1 3 5 8 >> "%LOG%" 2>&1
echo ===== DONE ===== >> "%LOG%"
type "%LOG%"
pause
