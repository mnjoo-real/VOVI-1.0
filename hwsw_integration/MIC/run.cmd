@echo off
setlocal
set "PYTHONUTF8=1"
if /I "%~1"=="record" goto run
if /I "%~1"=="analyze" goto run
if /I "%~1"=="compare_mics" goto run
if /I "%~1"=="noise_profile" goto run
echo Usage: MIC\run.cmd record --label LEFT [options]
echo        MIC\run.cmd analyze [options]
echo        MIC\run.cmd compare_mics [options]
echo        MIC\run.cmd noise_profile [--data folder ^| --trial NOISE-trial-folder]
exit /b 2
:run
if not exist "%~dp0..\.venv\Scripts\python.exe" (
    echo Run CPU\vovi.cmd setup first.
    exit /b 1
)
pushd "%~dp0.." || exit /b 1
"%~dp0..\.venv\Scripts\python.exe" -m MIC.%*
set "MIC_RESULT=%errorlevel%"
popd
exit /b %MIC_RESULT%
