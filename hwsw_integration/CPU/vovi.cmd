@echo off
setlocal
set "PYTHONUTF8=1"
set "VOVI_ROOT=%~dp0"
rem Reuse the working outer virtualenv; never copy a virtualenv directory.
set "VOVI_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%VOVI_PYTHON%" (
    python -m venv "%VOVI_ROOT%..\.venv"
    if errorlevel 1 exit /b 1
)
if /I "%~1"=="setup" goto setup
if "%~1"=="" goto preview
if /I "%~1"=="preview" goto preview
if /I "%~1"=="server" goto server
if /I "%~1"=="simulate_device" goto run
echo Usage: vovi.cmd [setup^|preview^|server^|simulate_device] [arguments]
exit /b 2
:setup
"%VOVI_PYTHON%" -m pip install -r "%VOVI_ROOT%pc\requirements.txt"
exit /b %errorlevel%
:preview
pushd "%VOVI_ROOT%" || exit /b 1
"%VOVI_PYTHON%" -m pc.preview
goto finish
:server
pushd "%VOVI_ROOT%" || exit /b 1
"%VOVI_PYTHON%" -m pc.%* --device cpu
goto finish
:run
pushd "%VOVI_ROOT%" || exit /b 1
"%VOVI_PYTHON%" -m pc.%*
:finish
set "VOVI_RESULT=%errorlevel%"
popd
exit /b %VOVI_RESULT%
