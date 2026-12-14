@echo off
REM Quick answer check on 6 questions (~10 min) - use after changing the prompt.
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set LOG=data\processed\quick_eval_log.txt
.venv\Scripts\python.exe -u -m src.evaluate full --k 3 --only ma_thesis_time,ma_module_retake_en,ba_thesis_time,ma_registration_deadline,ma_recognition,na_mensa > "%LOG%" 2>&1
echo ===== DONE ===== >> "%LOG%"
type "%LOG%"
pause
