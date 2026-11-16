@echo off
setlocal
set "PYTHONUTF8=1"
if "%VOVI_TOKEN%"=="" set "VOVI_TOKEN=vovi_local_development_42"
"%~dp0..\..\.venv\Scripts\python.exe" "%~dp0rtzr_oled2.py" --token "%VOVI_TOKEN%" %*
exit /b %errorlevel%
