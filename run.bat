@echo off
cd /d "%~dp0"
call "%~dp0setup.bat" || (pause & exit /b 1)
.venv\Scripts\python.exe src\app.py %*
if errorlevel 1 pause
