@echo off
rem Builds the Windows package's programs: RTX 20, 30, 40 and 50 series, and every x64 processor (also without AVX2).
rem Needs: Visual Studio 2022 with the C++ tools, and the CUDA Toolkit 13.1. It downloads nothing.
rem   experimental\build-windows.cmd [output folder]
rem Set before, if you like:
rem   ARCHS   the card generations, default 75-real;86-real;89-real;120-real (only yours is much faster to build)
rem   JOBS    compile jobs at once, default 12
rem   TARGETS what to build, default llama-server
rem   MORE    more CMake settings, for example -DLLAMA_BUILD_TESTS=ON
setlocal
for %%i in ("%~dp0..") do set "SRC=%%~fi"
if "%SRC:~-1%"=="\" set "SRC=%SRC%."
set "OUT=%~1"
if not defined OUT set "OUT=%~dp0..\build-icecore"
if not defined ARCHS set "ARCHS=75-real;86-real;89-real;120-real"
if not defined JOBS set "JOBS=12"
if not defined TARGETS set "TARGETS=llama-server"
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
  echo No CUDA Toolkit in "%CUDA_PATH%". Set CUDA_PATH.
  exit /b 1
)
set "VSDIR="
rem vswhere by its name only: cmd takes the outer quotes off a command that starts with a quote
set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
for /f "usebackq delims=" %%i in (`vswhere.exe -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
  echo Visual Studio 2022 with the C++ tools was not found.
  exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "CMAKE_EXE=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA_EXE=%VSDIR%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
echo Source %SRC%
echo Output %OUT%
echo Cards  %ARCHS%
"%CMAKE_EXE%" -S "%SRC%" -B "%OUT%" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_MAKE_PROGRAM=%NINJA_EXE%" ^
  -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=%ARCHS%" "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%\bin\nvcc.exe" "-DCUDAToolkit_ROOT=%CUDA_PATH%" ^
  -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_RPC=OFF -DGGML_BLAS=OFF -DGGML_CCACHE=OFF ^
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON %MORE%
if errorlevel 1 exit /b 1
"%CMAKE_EXE%" --build "%OUT%" --target %TARGETS% -j %JOBS%
if errorlevel 1 exit /b 1
for %%f in (llama-server.exe ggml-cuda.dll ggml-cpu-x64.dll ggml-cpu-sandybridge.dll ggml-cpu-haswell.dll) do if not exist "%OUT%\bin\%%f" (
  echo The build ended, but bin\%%f is missing.
  exit /b 1
)
echo Built %OUT%\bin\llama-server.exe
