@echo off
rem Starts the server with the expert cache.
rem   .\start.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M.gguf" [experts kept on the card, for each layer]
rem Without a number it picks one by the size of your card. Then open http://127.0.0.1:8080/health or point your chat app at http://127.0.0.1:8080/v1
setlocal
if "%~1"=="" (
  echo Give the model file:  .\start.cmd "C:\path\to\Qwen4-35B-A3B-Q4_K_M.gguf"
  pause
  exit /b 1
)
if not exist "%~1" (
  echo There is no file "%~1"
  pause
  exit /b 1
)
set "SLOTS=%~2"
if defined SLOTS goto run
set "MIB="
for /f "usebackq" %%m in (`nvidia-smi --query-gpu^=memory.total --format^=csv^,noheader^,nounits 2^>nul`) do if not defined MIB set "MIB=%%m"
if not defined MIB (
  echo No NVIDIA card was found: nvidia-smi gave no answer. Is the NVIDIA driver installed?
  pause
  exit /b 1
)
if %MIB% LSS 5900 (
  echo Your card has %MIB% MiB. That is too small: 16 experts, the least this picks by itself, need about 5400 MiB. Nothing was started.
  echo To try it anyway, give the number of experts yourself. 8 is the least:  .\start.cmd "C:\path\to\model.gguf" 8
  pause
  exit /b 1
)
set "SLOTS=16"
if %MIB% GEQ 7500 set "SLOTS=32"
if %MIB% GEQ 11000 set "SLOTS=64"
if %MIB% GEQ 15500 set "SLOTS=128"
if %MIB% GEQ 23500 set "SLOTS=192"
if %MIB% GEQ 31500 set "SLOTS=256"
echo Your card has %MIB% MiB, so %SLOTS% experts of each layer stay on it. Out of memory? Give a smaller number after the model file.
if %MIB% LSS 7500 echo That only just fits: it needs about 5400 MiB. Close other programs that use the card.
:run
"%~dp0llama-server.exe" -m "%~1" -ngl 99 --n-cpu-moe 99 --load-mode none --moe-cache-nopause %SLOTS% -c 16384 -np 1 --host 127.0.0.1 --port 8080
pause
