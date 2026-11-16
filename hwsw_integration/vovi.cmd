@echo off
rem Forward to the maintained CPU pipeline.
call "%~dp0CPU\vovi.cmd" %*
exit /b %errorlevel%
