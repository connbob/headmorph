@echo off
if not exist "%~dp0app\pythonw.exe" (
  echo Extract the whole zip first, then open headmorph from the extracted folder.
  pause
  exit /b 1
)
start "" /d "%~dp0app" "%~dp0app\pythonw.exe" -I -m headmorph.launcher
