@echo off
echo Starting DataMind AI — Autonomous Multi-Agent Data Analyst (APEX PROGRAMMERS)...
cd /d "%~dp0"
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
