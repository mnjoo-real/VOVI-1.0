@echo off
setlocal
set "PYTHONUTF8=1"
set "VOVI_PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if "%VOVI_TOKEN%"=="" set "VOVI_TOKEN=vovi_local_development_42"
"%VOVI_PYTHON%" "%~dp0stt_oled2.py" --token "%VOVI_TOKEN%" %*
exit /b %errorlevel%
