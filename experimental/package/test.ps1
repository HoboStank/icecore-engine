# Starts the server three times with the same questions, and writes report.txt next to this file:
#   1. our cache, lookup on the card    2. llama.cpp's own cache with the same memory    3. no cache, experts on the processor
# It uses this PC only (127.0.0.1) and sends nothing anywhere. The report holds no names and no folders.
#   powershell -ExecutionPolicy Bypass -File test.ps1 -Model model.gguf [-Slots 64] [-Official C:\folder\with\the\official\llama-server]
param([Parameter(Mandatory)][string]$Model, [int]$Slots = 0, [string]$Official = '', [int]$Port = 18080)
$ErrorActionPreference = 'Stop'
$url = "http://127.0.0.1:$Port"
$questions = 'Write a Python function that checks whether a text is a palindrome, and explain it.',
             'Give me a simple recipe for pumpkin soup for four people.',
             'Explain in about 200 words how a lighthouse works.'

function Get-Card([string]$what) { (& nvidia-smi "--query-gpu=$what" '--format=csv,noheader,nounits' | Select-Object -First 1).Trim() }

function Measure-Setting([string]$name, [string]$exe, [string[]]$more) {
    Write-Host "`n$name"
    try { $null = Invoke-RestMethod "$url/health" -TimeoutSec 2; throw "Something already answers on port $Port. Stop it, or give another -Port." }
    catch { if ("$_" -like 'Something already*') { throw } }
    $log = Join-Path $PSScriptRoot 'test-server.log'
    $before = [int](Get-Card 'memory.used')
    $all = @('-m', "`"$Model`"", '-ngl', '99', '--n-cpu-moe', '99', '--load-mode', 'none', '-c', '8192', '-np', '1', '--host', '127.0.0.1', '--port', "$Port") + $more
    $p = Start-Process $exe $all -PassThru -WindowStyle Hidden -RedirectStandardError $log -RedirectStandardOutput "$log.out"
    $null = $p.Handle                                           # keeps the exit code readable
    try {
        $t0 = Get-Date
        while ($true) {
            Start-Sleep 1
            if ($p.HasExited) {
                Write-Host '  it stopped. Its last lines:'
                $last = Get-Content $log -Tail 12
                $last | ForEach-Object { Write-Host "  $_" }
                return [pscustomobject]@{ name = $name; ok = $false; why = "stopped with $($p.ExitCode)"; log = $last }
            }
            try { if ((Invoke-RestMethod "$url/health" -TimeoutSec 2).status -eq 'ok') { break } } catch { }
            if (((Get-Date) - $t0).TotalMinutes -gt 15) { return [pscustomobject]@{ name = $name; ok = $false; why = 'not ready after 15 minutes'; log = @(Get-Content $log -Tail 12) } }
        }
        Write-Host ('  loaded in {0:N0} s' -f ((Get-Date) - $t0).TotalSeconds)
        $n = 0; $ms = 0.0; $rn = 0; $rms = 0.0; $texts = @()
        foreach ($round in 0..2) {
            foreach ($q in $questions) {
                $body = @{ messages = @(@{ role = 'user'; content = $q }); temperature = 0; max_tokens = 300; cache_prompt = $false; chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 5
                $r = Invoke-RestMethod "$url/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 1800
                if ($round -eq 0) { $texts += $r.choices[0].message.content; continue }        # the first round warms up
                $n += $r.timings.predicted_n; $ms += $r.timings.predicted_ms; $rn += $r.timings.prompt_n; $rms += $r.timings.prompt_ms
            }
        }
        $used = [int](Get-Card 'memory.used') - $before
        $p.Refresh()
        $out = [pscustomobject]@{ name = $name; ok = $true; write = 1000 * $n / $ms; read = 1000 * $rn / $rms; card = $used; ram = $p.WorkingSet64 / 1GB; texts = $texts
                                  log = @(Select-String $log -Pattern 'llama_moe_cache|MoE cache|ggml_cuda_init' | ForEach-Object { $_.Line } | Select-Object -First 20) }
        Write-Host ('  writing {0:N1} tokens/s, card memory {1:N0} MiB' -f $out.write, $out.card)
        return $out
    } finally {
        if (-not $p.HasExited) { Stop-Process -InputObject $p -Force; $p.WaitForExit() }
    }
}

if (-not (Test-Path -LiteralPath $Model)) { throw 'There is no such model file.' }
$Model = (Resolve-Path -LiteralPath $Model).ProviderPath
$mib = [int](Get-Card 'memory.total')
if ($Slots -le 0 -and $mib -lt 5900) {
    Write-Host "Your card has $mib MiB. That is too small: 16 experts, the least this picks by itself, need about 5400 MiB. Nothing was started."
    Write-Host 'To try it anyway, give the number of experts yourself. 8 is the least:  test.cmd "C:\path\to\model.gguf" 8'
    exit 1
}
if ($Slots -le 0 -and $mib -lt 7500) { Write-Host "Your card has $mib MiB. That only just fits: it needs about 5400 MiB. Close other programs that use the card." }
if ($Slots -le 0) { $Slots = if ($mib -ge 31500) { 256 } elseif ($mib -ge 23500) { 192 } elseif ($mib -ge 15500) { 128 } elseif ($mib -ge 11000) { 64 } elseif ($mib -ge 7500) { 32 } else { 16 } }
$exe = Join-Path $PSScriptRoot 'llama-server.exe'

$rows = @(Measure-Setting "our cache, $Slots experts a layer" $exe @('--moe-cache-nopause', "$Slots"))
$size = 0
$rows[0].log | ForEach-Object { if ($_ -match 'MoE cache size =\s*([\d.]+) MiB') { $size += [double]::Parse($Matches[1], [cultureinfo]::InvariantCulture) } }
if ($size -gt 0) {
    $rows += Measure-Setting "llama.cpp's own cache, the same $([int]$size) MiB" $exe @('--moe-cache-mib', "$([int]$size)")
    if ($Official) { $rows += Measure-Setting "the official build with its own cache, $([int]$size) MiB" (Join-Path $Official 'llama-server.exe') @('--moe-cache-mib', "$([int]$size)") }
}
$rows += Measure-Setting 'no cache, experts on the processor' $exe @()

$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$os = Get-CimInstance Win32_OperatingSystem
$ver = (Get-Item $exe).LastWriteTimeUtc.ToString('yyyy-MM-dd')
$t = @("Card:       $(Get-Card 'name'), $mib MiB", "Driver:     $(Get-Card 'driver_version')", "PCIe:       gen $(Get-Card 'pcie.link.gen.max') x$(Get-Card 'pcie.link.width.current')",
       "Processor:  $($cpu.Name.Trim())", ('RAM:        {0:N0} GB' -f ($os.TotalVisibleMemorySize / 1MB)), "System:     $($os.Caption) $($os.Version)",
       "Model:      $(Split-Path $Model -Leaf)", "Build:      $ver", '')
foreach ($r in $rows) {
    if ($r.ok) { $t += ('{0}: writing {1:N1} tokens/s, reading {2:N1} tokens/s, card {3:N0} MiB, RAM {4:N1} GB' -f $r.name, $r.write, $r.read, $r.card, $r.ram) }
    else { $t += "$($r.name): FAILED, $($r.why)" }
}
$t += '', 'Lines from the log:'
foreach ($r in $rows) { $t += "[$($r.name)]"; $t += $r.log }
$good = @($rows | Where-Object ok)
if ($good) { $t += '', "First answer with $($good[0].name). Does it make sense?", $good[0].texts[0] }
$report = $t -join "`r`n"
foreach ($private in $Model, (Split-Path $Model), $PSScriptRoot, $env:USERPROFILE, $env:USERNAME, $env:COMPUTERNAME) {
    if ($private -and $private.Length -gt 2) { $report = $report.Replace($private, '...') }
}
[IO.File]::WriteAllText((Join-Path $PSScriptRoot 'report.txt'), $report)
Write-Host "`n$report`n`nThis is in report.txt. Read it through, then paste it into the test report form."
