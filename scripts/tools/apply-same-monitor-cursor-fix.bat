@echo off
setlocal EnableExtensions

set "ROOT=%~dp0"
set "PATCH=%ROOT%patch\src\desktop2stereo"
set "APP=%ROOT%src\desktop2stereo"
set "BACKUP=%ROOT%backup-before-same-monitor-cursor-fix"

for %%F in (
  "viewer\window_control.py"
  "viewer\vulkan_local_viewer.py"
  "app_runtime\runtime_entry.py"
) do (
  if not exist "%APP%\%%~F" (
    echo [ERROR] Missing package file: %APP%\%%~F
    goto :fail
  )
  if not exist "%PATCH%\%%~F" (
    echo [ERROR] Missing patch file: %PATCH%\%%~F
    goto :fail
  )
)

if exist "%BACKUP%" (
  echo [ERROR] Backup folder already exists: %BACKUP%
  echo Move it aside before applying another copy of this patch.
  goto :fail
)

mkdir "%BACKUP%\src\desktop2stereo\viewer" >nul
mkdir "%BACKUP%\src\desktop2stereo\app_runtime" >nul
copy /Y "%APP%\viewer\window_control.py" "%BACKUP%\src\desktop2stereo\viewer\window_control.py" >nul || goto :fail
copy /Y "%APP%\viewer\vulkan_local_viewer.py" "%BACKUP%\src\desktop2stereo\viewer\vulkan_local_viewer.py" >nul || goto :fail
copy /Y "%APP%\app_runtime\runtime_entry.py" "%BACKUP%\src\desktop2stereo\app_runtime\runtime_entry.py" >nul || goto :fail

copy /Y "%PATCH%\viewer\window_control.py" "%APP%\viewer\window_control.py" >nul || goto :restore
copy /Y "%PATCH%\viewer\vulkan_local_viewer.py" "%APP%\viewer\vulkan_local_viewer.py" >nul || goto :restore
copy /Y "%PATCH%\app_runtime\runtime_entry.py" "%APP%\app_runtime\runtime_entry.py" >nul || goto :restore

findstr /C:"cursor_overlay_uses_source_uv" "%APP%\viewer\vulkan_local_viewer.py" >nul || goto :restore
findstr /C:"_local_viewer_cursor_overlay_uses_source_uv" "%APP%\app_runtime\runtime_entry.py" >nul || goto :restore
echo Same monitor cursor fix applied.
echo Previous files are in: %BACKUP%
goto :done

:restore
echo [ERROR] Patch copy or verification failed. Restoring the previous files.
copy /Y "%BACKUP%\src\desktop2stereo\viewer\window_control.py" "%APP%\viewer\window_control.py" >nul
copy /Y "%BACKUP%\src\desktop2stereo\viewer\vulkan_local_viewer.py" "%APP%\viewer\vulkan_local_viewer.py" >nul
copy /Y "%BACKUP%\src\desktop2stereo\app_runtime\runtime_entry.py" "%APP%\app_runtime\runtime_entry.py" >nul

:fail
echo Patch was not applied successfully.
pause
exit /b 1

:done
endlocal
exit /b 0
