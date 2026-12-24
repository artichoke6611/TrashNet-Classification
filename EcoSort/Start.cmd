@echo off
cd /d "%~dp0"
set "PY=python"
if exist D:\miniconda2\envs\pytorch_env\python.exe set "PY=D:\miniconda2\envs\pytorch_env\python.exe"
if exist ..\.venv\Scripts\python.exe set "PY=..\.venv\Scripts\python.exe"
"%PY%" server.py --open
if errorlevel 1 pause
