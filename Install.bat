@echo off
rem Card Arena Bot - install (needs the Bot Control Center, installs it first if missing)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\install.ps1" %*
pause
