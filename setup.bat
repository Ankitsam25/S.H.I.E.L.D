@echo off
rem First run only: creates .venv and installs the libraries. Later runs return at once.
cd /d "%~dp0"
if exist ".venv\ready.txt" exit /b 0
if not exist "requirements.txt" (
  echo Please extract the whole ZIP first, then run this file from the extracted folder.
  exit /b 1
)
set "PY="
py -3.12 -c "1" >nul 2>&1 && set "PY=py -3.12"
if not defined PY python -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY (
  echo Python 3.12 is needed. Install it with this command, then run this file again:
  echo.
  echo     winget install Python.Python.3.12
  echo.
  exit /b 1
)
echo First run: installing libraries. This needs internet and can take several minutes...
%PY% -m venv .venv || goto failed
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu || goto failed
echo ok> ".venv\ready.txt"
exit /b 0
:failed
echo.
echo Setup failed. Check the internet connection and run this file again.
exit /b 1
