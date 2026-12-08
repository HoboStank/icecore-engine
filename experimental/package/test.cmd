@echo off
rem Measures this build on your PC and writes report.txt, ready to paste. See README.txt.
rem   test.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M.gguf" [experts kept on the card, for each layer]
setlocal
set "SLOTS=%~2"
if not defined SLOTS set "SLOTS=0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0test.ps1" -Model "%~1" -Slots %SLOTS%
pause
