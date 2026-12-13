@echo off
setlocal
cd /d "%~dp0\..\..\.."
set "PYTHONPATH=%CD%\src;%PYTHONPATH%"
if exist "src\python3_cuda\python.exe" (
    "src\python3_cuda\python.exe" "src\desktop2stereo\xr_viewer\screen_calibrator.py" %*
) else if exist "src\python3\python.exe" (
    "src\python3\python.exe" "src\desktop2stereo\xr_viewer\screen_calibrator.py" %*
) else (
    python "src\desktop2stereo\xr_viewer\screen_calibrator.py" %*
)
