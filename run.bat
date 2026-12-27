@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe src\app.py %*
if errorlevel 1 pause
