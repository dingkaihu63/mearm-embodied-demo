@echo off
setlocal
cd /d "%~dp0"
set "MEARM_PY=.venv\Scripts\python.exe"
if exist "%MEARM_PY%" goto ready
echo Preparing an isolated Python 3.12 environment...
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" -m venv .venv
) else (
  py -3.12 -m venv .venv
)
if errorlevel 1 goto failed
:ready
"%MEARM_PY%" -B -c "import mujoco.viewer, numpy" >nul 2>&1
if not errorlevel 1 goto start
"%MEARM_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:start
if /I "%~1"=="--verify" (
  "%MEARM_PY%" -B demo.py
) else (
  "%MEARM_PY%" -B demo.py --view %*
)
if errorlevel 1 goto failed
exit /b 0
:failed
echo Please check Python 3.12 and the instructions in README.md.
if /I not "%~1"=="--verify" pause
exit /b 1
