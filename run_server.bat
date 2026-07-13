@echo off
cd /d "%~dp0"
echo.
echo  API + UI: http://127.0.0.1:8010/
echo  (Close this window to stop the server.)
echo.
python -m uvicorn app:app --host 0.0.0.0 --port 8010
if errorlevel 1 (
  echo.
  echo  Try: pip install -r requirments.txt
  echo.
  pause
)
