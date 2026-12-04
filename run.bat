@echo off
rem Starts Vuze Remaster Stitcher (VRS) and opens it in the browser (http://127.0.0.1:8180).
rem Extra arguments go to the editor, e.g. run.bat --port 8200 --no-browser
cd /d "%~dp0"
where uv >nul 2>nul || (echo uv was not found: run install.bat first. & pause & exit /b 1)
uv run python -m editor %*
if errorlevel 1 pause
