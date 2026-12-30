@echo off
cd /d "%~dp0"
echo [StepMind 思辨学伴] Starting FastAPI server on http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
python main.py
pause
