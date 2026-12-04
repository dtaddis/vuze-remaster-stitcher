@echo off
rem Double-click to set up Vuze Remaster Stitcher (VRS). Add -FlashVSRPlus to also install the FlashVSR+ upscaler (~12 GB).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
pause
