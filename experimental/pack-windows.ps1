# Packs what build-windows.cmd built into one folder and one zip that need no CUDA Toolkit and no Visual Studio.
#   powershell -ExecutionPolicy Bypass -File experimental\pack-windows.ps1 -Build build-icecore -Out dist -Version v0.1.1
param([string]$Build = "$PSScriptRoot\..\build-icecore", [Parameter(Mandatory)][string]$Out, [Parameter(Mandatory)][string]$Version,
      [string]$Cuda = $(if ($env:CUDA_PATH) { $env:CUDA_PATH } else { 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1' }))
$ErrorActionPreference = 'Stop'
$src = (Resolve-Path "$PSScriptRoot\..").Path
$name = "icecore-engine-$Version-windows-x64"
$dir = Join-Path $Out $name
$zip = "$dir.zip"
if (-not (Select-String -LiteralPath "$src\experimental\package\test.ps1" -SimpleMatch "`$version = '$($Version.TrimStart('v'))'" -Quiet)) { throw "test.ps1 names another version than $Version, so the reports would be wrong." }
if ((Test-Path $dir) -or (Test-Path $zip)) { throw "$name is already there. Nothing is overwritten: choose another -Out or -Version." }
New-Item -ItemType Directory "$dir\licenses" | Out-Null

# the programs: only what llama-server needs
foreach ($f in 'llama-server.exe', 'llama-server-impl.dll', 'llama-common.dll', 'llama.dll', 'mtmd.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cuda.dll') { Copy-Item "$Build\bin\$f" $dir }
Copy-Item "$Build\bin\ggml-cpu-*.dll" $dir

# NVIDIA: the files that Attachment A of the CUDA EULA lists as distributable, unchanged
$bin = if (Test-Path "$Cuda\bin\x64\cublas64_13.dll") { "$Cuda\bin\x64" } else { "$Cuda\bin" }
foreach ($f in 'cudart64_13.dll', 'cublas64_13.dll', 'cublasLt64_13.dll') { Copy-Item "$bin\$f" $dir }
Copy-Item "$Cuda\EULA.txt" "$dir\licenses\NVIDIA-CUDA-EULA.txt"

# Microsoft: the C++ and OpenMP runtime from Visual Studio's own Redist folder, unchanged
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -version '[17.0,18.0)' -products * -property installationPath
$crt = Get-ChildItem "$vs\VC\Redist\MSVC\14.*\x64\Microsoft.VC143.CRT" | Sort-Object { [version]$_.Parent.Parent.Name } | Select-Object -Last 1
foreach ($f in 'vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll') { Copy-Item "$($crt.FullName)\$f" $dir }
Copy-Item "$($crt.Parent.FullName)\Microsoft.VC143.OpenMP\vcomp140.dll" $dir

# the texts
Copy-Item "$src\LICENSE" "$dir\licenses\llama.cpp-LICENSE.txt"
Copy-Item "$src\vendor\cpp-httplib\LICENSE" "$dir\licenses\cpp-httplib-LICENSE.txt"
Copy-Item "$src\licenses\LICENSE-jsonhpp" "$dir\licenses\nlohmann-json-LICENSE.txt"
Get-Content "$src\vendor\hash\xxhash\xxhash.h" -TotalCount 35 | Set-Content "$dir\licenses\xxHash-LICENSE.txt"
Get-Content "$src\ggml\src\ggml-cpu\llamafile\sgemm.cpp" -TotalCount 21 | Set-Content "$dir\licenses\llamafile-sgemm-LICENSE.txt"
Copy-Item "$src\experimental\CREDITS.md" "$dir\CREDITS.txt"
Copy-Item "$src\.github\README.md" "$dir\README.txt"
Copy-Item "$src\experimental\MORE.md" "$dir\MORE.txt"
Copy-Item "$src\experimental\package\*" $dir

& "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C $Out $name
if ($LASTEXITCODE) { throw "tar stopped with $LASTEXITCODE" }
Get-ChildItem $dir -Recurse -File | Sort-Object FullName | ForEach-Object { '{0,12:N0}  {1}' -f $_.Length, $_.FullName.Substring((Resolve-Path $dir).Path.Length + 1) }
'{0}  {1}  {2:N0} bytes' -f (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower(), (Split-Path $zip -Leaf), (Get-Item $zip).Length
