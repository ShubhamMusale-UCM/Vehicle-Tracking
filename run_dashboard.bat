@echo off
cd /d "%~dp0"
echo Starting VehicleIQ Dashboard...
call .venv\Scripts\activate.bat
python -m uvicorn dashboard_server:app --host 0.0.0.0 --port 8765
pause
