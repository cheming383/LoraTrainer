@echo off
setlocal
cd /d "%~dp0"
set "ZLORA_APP_DIR=%~dp0"
"%SystemRoot%\System32\chcp.com" 65001 >nul 2>nul
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set DIFFUSERS_OFFLINE=1
if not defined ZLORA_RESOURCES set "ZLORA_RESOURCES=%~dp0..\resources"
set "ZLORA_BOOTSTRAPPED="
set "ZLORA_LAUNCH_EXIT=2"
if exist "%~dp0py\python.exe" call :try_python "%~dp0py\python.exe"
if not defined ZLORA_BOOTSTRAPPED if exist "%ZLORA_RESOURCES%\runtime\python.exe" call :try_python "%ZLORA_RESOURCES%\runtime\python.exe"
if not defined ZLORA_BOOTSTRAPPED if defined ZLORA_COMPUTE_PYTHON call :try_python "%ZLORA_COMPUTE_PYTHON%"
if not defined ZLORA_BOOTSTRAPPED call :try_python py -3
if not defined ZLORA_BOOTSTRAPPED call :try_python python
if not defined ZLORA_BOOTSTRAPPED call :try_python python3
if defined ZLORA_BOOTSTRAPPED goto finished
echo No usable Python 3.9+ was found.
echo Check that the complete app\py folder was extracted, including python.exe.
echo You can also use an existing resources\runtime Python.
echo See app\docs\windows-base-setup.html for Windows setup instructions.
:finished
pause
exit /b %ZLORA_LAUNCH_EXIT%

:try_python
%* -B -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
if not "%ERRORLEVEL%"=="0" exit /b 0
set "ZLORA_BOOTSTRAPPED=1"
%* -B "%ZLORA_APP_DIR%scripts\launch_gui.py"
set "ZLORA_LAUNCH_EXIT=%ERRORLEVEL%"
exit /b 0
