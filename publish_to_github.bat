@echo off
REM Saves all project changes and uploads them to GitHub.
REM Also installs the automated test workflow (.github\workflows\tests.yml).
cd /d "%~dp0"
set GIT_CONFIG_NOSYSTEM=1

if not exist ".github\workflows" mkdir ".github\workflows"
copy /Y "docs\github-actions-tests.yml" ".github\workflows\tests.yml" >nul

git add -A
git commit -m "Phases 4-7: cited answers, Streamlit chat UI, evaluation, Docker, CI"
git push
echo.
echo If you see "main -> main" above, everything is on GitHub.
pause
