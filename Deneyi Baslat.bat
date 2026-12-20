@echo off
rem Deney baslatici: cift tikla.
cd /d "%~dp0"
set PY=python
if exist "venv\Scripts\python.exe" set PY=venv\Scripts\python.exe
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
%PY% -m experiment.lab
if errorlevel 1 pause
