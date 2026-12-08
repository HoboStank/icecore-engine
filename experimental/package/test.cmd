@echo off
rem Measures this build on your PC and writes report.txt, ready to paste. See README.txt.
rem   .\test.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M.gguf" [experts kept on the card, for each layer]
setlocal
if "%~1"=="" (
  echo Give the model file:  .\test.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M.gguf"
  pause
  exit /b 1
)
if not exist "%~1" (
  echo There is no file "%~1"
  pause
  exit /b 1
)
if not exist "%~dp0test.ps1" (
  echo test.ps1 is not next to test.cmd. Unpack the whole zip first, then run test.cmd from the unpacked folder.
  pause
  exit /b 1
)
set "SLOTS=%~2"
if not defined SLOTS set "SLOTS=0"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File "%~dp0test.ps1" -Model "%~1" -Slots %SLOTS%
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" if not "%CODE%"=="2" echo This time there is no finished report.txt. Please still open a test report, and paste the lines above.
pause
exit /b %CODE%
