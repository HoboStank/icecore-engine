# Starts the server three times with the same questions, and writes report.txt next to this file:
#   1. our cache, lookup on the card    2. llama.cpp's own cache with the same memory    3. no cache, experts on the processor
# If one of them crashes, the report says so and the next one still runs. The report is written again after each step, so there is one even if the PC stops.
# It uses this PC only (127.0.0.1) and sends nothing anywhere. Names and folders are taken out of the report.
# Ends with 0: all measured, 2: something failed, see the report, 1: nothing was measured, no report.
#   powershell -ExecutionPolicy Bypass -File test.ps1 -Model model.gguf [-Slots 64] [-Official C:\folder\with\the\official\llama-server]
param([Parameter(Mandatory)][string]$Model, [int]$Slots = 0, [string]$Official = '', [int]$Port = 18080)
$ErrorActionPreference = 'Stop'
$version = '0.1.3'
[Threading.Thread]::CurrentThread.CurrentCulture = [cultureinfo]::InvariantCulture         # 104.8 in every report, also on a PC that writes 104,8
$fellback = 'the lookup can not run on the GPU|using the lookup on the CPU|MoE cache is disabled'
$rate = 'lookup after \d+ small'
$partly = 'the lookup runs on the GPU for \d+ of \d+ layers|the CPU lookup uses the same'      # since 0.1.2: only part of the experts could be pinned
$pinned = 'could not pin [\d.]+ MiB of RAM'
$nofit = '--load-mode \w+ needs [\d.]+ MiB of RAM|loaded again with mmap'                      # too little free RAM, so the server loaded the model another way
$questions = 'Write a Python function that checks whether a text is a palindrome, and explain it.',
             'Give me a simple recipe for pumpkin soup for four people.',
             'Explain in about 200 words how a lighthouse works.'

function Get-Card([string]$what) {
    try { $x = @(& nvidia-smi "--query-gpu=$what" '--format=csv,noheader,nounits'); if ($LASTEXITCODE -eq 0 -and $x) { return "$($x[0])".Trim() } } catch { }
    'unknown'
}

# takes names and folders out, however a log spells them
function Hide-Private([string]$text) {
    $paths = $Model, (Split-Path $Model), $Official, $PSScriptRoot, $script:dir, $env:TEMP, $env:USERPROFILE | Where-Object { $_ -and $_.Length -gt 2 } | Sort-Object Length -Descending
    foreach ($p in $paths) { foreach ($v in $p, $p.Replace('\', '/'), $p.Replace('\', '\\')) { $text = [regex]::Replace($text, [regex]::Escape($v), '...', 'IgnoreCase') } }
    $text = [regex]::Replace($text, '[a-z]:[\\/]+users[\\/]+[^\\/''"\r\n]+', '...', 'IgnoreCase')
    foreach ($n in $env:USERNAME, $env:COMPUTERNAME) { if ($n -and $n.Length -gt 2) { $text = $text.Replace($n, '...') } }
    $text
}

function Write-Report([string]$now) {
    $t = $facts + ''
    foreach ($r in $rows) {
        if ($r.ok) { $t += ('{0}: writing {1:N1} tokens/s, reading {2:N1} tokens/s, card {3:N0} MiB ({5:N0} in use before it), RAM {4:N1} GB' -f $r.name, $r.write, $r.read, $r.card, $r.ram, $r.before) }
        else { $t += "$($r.name): FAILED, $($r.why)" }
        if ($r.note) { $t += "  $($r.note)" }
    }
    if ($now) { $t += "NOT FINISHED. The last thing it started: $now" }
    $t += '', 'Lines from the log:'
    foreach ($r in $rows) { $t += "[$($r.name)]"; $t += $r.log }
    $good = @($rows | Where-Object ok)
    if ($good) { $t += '', "First answer with $($good[0].name). Does it make sense?", $good[0].texts[0] }
    $text = Hide-Private ($t -join "`r`n")
    try { [IO.File]::WriteAllText((Join-Path $script:dir 'report.txt'), $text) }
    catch {                                                     # this folder can't be written to
        $script:dir = Join-Path $env:TEMP 'icecore-engine-test'
        $null = [IO.Directory]::CreateDirectory($script:dir)
        [IO.File]::WriteAllText((Join-Path $script:dir 'report.txt'), $text)
    }
    $text
}

function Measure-Setting([string]$name, [string]$exe, [string[]]$more, [bool]$ours = $false) {
    Write-Host "`n$name"
    $null = Write-Report $name
    $log = Join-Path $script:dir 'test-server.log'
    $out = [pscustomobject]@{ name = $name; ok = $false; why = ''; note = ''; write = 0.0; read = 0.0; card = 'unknown'; before = 'unknown'; ram = 0.0; size = 0.0; texts = @(); log = @() }
    $p = $null; $files = @(); $copies = @(); $step = 'while starting'
    try {
        foreach ($try in 0..9) {                                # a port that nobody uses
            $l = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback), $Port
            $l.ExclusiveAddressUse = $true
            try { $l.Start(); break } catch { $Port += 1000 } finally { $l.Stop() }
        }
        $url = "http://127.0.0.1:$Port"
        $before = (Get-Card 'memory.used') -as [int]
        $all = @('-m', "`"$Model`"", '-ngl', '99', '--n-cpu-moe', '99', '--load-mode', 'none', '-c', '8192', '-np', '1', '--host', '127.0.0.1', '--port', "$Port") + $more
        $start = New-Object Diagnostics.ProcessStartInfo $exe, ($all -join ' ')         # not Start-Process: it fails in a folder with [ ] in its name
        $start.UseShellExecute = $false; $start.CreateNoWindow = $true; $start.RedirectStandardError = $true; $start.RedirectStandardOutput = $true
        $files = foreach ($f in $log, "$log.out") { New-Object IO.FileStream $f, 'Create', 'Write', 'Read', 1 }
        $p = [Diagnostics.Process]::Start($start)
        $copies = $p.StandardError.BaseStream.CopyToAsync($files[0]), $p.StandardOutput.BaseStream.CopyToAsync($files[1])
        $step = 'while loading'
        $t0 = Get-Date
        while ($true) {
            Start-Sleep 1
            if ($p.HasExited) { throw 'the server stopped' }
            try { if ((Invoke-RestMethod "$url/health" -TimeoutSec 2).status -eq 'ok') { break } } catch { }
            if (((Get-Date) - $t0).TotalMinutes -gt 15) { throw 'not ready after 15 minutes' }
        }
        Write-Host ('  loaded in {0:N0} s' -f ((Get-Date) - $t0).TotalSeconds)
        $n = 0; $ms = 0.0; $rn = 0; $rms = 0.0; $i = 0
        foreach ($round in 0..2) {
            foreach ($q in $questions) {
                $i++; $step = "in answer $i of 9"
                $body = @{ messages = @(@{ role = 'user'; content = $q }); temperature = 0; max_tokens = 300; cache_prompt = $false; chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 5
                $r = Invoke-RestMethod "$url/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 1800
                if ($round -eq 0) { $out.texts += $r.choices[0].message.content; continue }        # the first round warms up
                $n += $r.timings.predicted_n; $ms += $r.timings.predicted_ms; $rn += $r.timings.prompt_n; $rms += $r.timings.prompt_ms
            }
        }
        $step = 'after the last answer'
        $out.write = 1000 * $n / $ms; $out.read = 1000 * $rn / $rms
        $after = (Get-Card 'memory.used') -as [int]
        if ($null -ne $before -and $null -ne $after) { $out.card = $after - $before; $out.before = $before }
        $p.Refresh()
        $out.ram = $p.WorkingSet64 / 1GB
        $out.ok = $true
        Write-Host ('  writing {0:N1} tokens/s, card memory {1:N0} MiB' -f $out.write, $out.card)
    } catch {
        $out.why = "$step`: $($_.Exception.Message)"
        try { if ($p -and $p.WaitForExit(5000)) { $out.why = 'the server stopped {0}, with {1} (0x{1:X8})' -f $step, $p.ExitCode } } catch { }
    } finally {
        try { if ($p -and -not $p.HasExited) { Stop-Process -InputObject $p -Force; $null = $p.WaitForExit(60000) } } catch { }
        foreach ($c in $copies) { try { $null = $c.Wait(5000) } catch { } }
        foreach ($f in $files) { $f.Dispose() }
    }
    try {
        if (-not $files) { throw 'no log' }
        $lines = @(Get-Content -LiteralPath $log -Encoding UTF8)
        $lines | ForEach-Object { if ($_ -match 'MoE cache size =\s*([\d.]+) MiB') { $out.size += [double]::Parse($Matches[1], [cultureinfo]::InvariantCulture) } }
        # first if the RAM was too small, then why the lookup fell back, then what the cache says about itself, then the first and the last hit rate
        $ramlog = @($lines -match $nofit | Select-Object -First 2)
        $why = @($lines -match $fellback | Select-Object -First 4)
        $part = @($lines -match $partly | Select-Object -First 2)
        $pins = @($lines -match $pinned)
        $hits = @($lines -match $rate)
        $out.log = $ramlog + $why + $part + @($pins | Select-Object -First 1) + @($pins | Select-Object -Skip 1 | Select-Object -Last 1)
        $out.log += @($lines | Where-Object { $_ -match 'llama_moe_cache|MoE cache|ggml_cuda_init|slots per layer|prompt mode' -and $_ -notmatch $nofit -and $_ -notmatch $fellback -and $_ -notmatch $partly -and $_ -notmatch $rate } | Select-Object -First 20)
        if ($hits) { $out.log += $hits[0] }
        if ($hits.Count -gt 1) { $out.log += $hits[-1] }
        $short = ''
        foreach ($l in $ramlog) { if ($l -match 'needs ([\d.]+) MiB of RAM.* plus about ([\d.]+) MiB.* only ([\d.]+) MiB is free') { $short = "too little RAM was free: $($Matches[3]) MiB, and the model needs $($Matches[1]) MiB plus about $($Matches[2]). So the server loaded it with mmap instead of --load-mode none. Close other programs and run the test again" } }
        if ($ours -and ($why -or $hits -match 'CPU lookup')) {
            $reason = 'the log gave no reason'
            if ($short) { $reason = $short } else { foreach ($w in $why) { if ($w -match '(can not run on the GPU: |impl: (?=.*MoE cache is disabled))(.+)') { $reason = $Matches[2]; break } } }
            $out.name += ' (the lookup on the card did NOT run)'
            $out.note = "The lookup on the card did NOT run, so these numbers don't show what it can do. Don't compare them with llama.cpp's own cache. Reason: $reason"
        } elseif ($ours -and $part -and $part[0] -match 'runs on the GPU for (\d+) of (\d+) layers, on the CPU for (\d+)') {
            $out.name += " (the lookup on the card ran for $($Matches[1]) of $($Matches[2]) layers)"
            $out.note = "Only part of the experts could be locked (pinned) in RAM, so the lookup on the card ran for $($Matches[1]) of $($Matches[2]) layers. The other $($Matches[3]) used the slower lookup on the processor, so these numbers are lower than what the card's lookup can do."
        } elseif ($short) {
            $out.name += ' (loaded with mmap)'
            $out.note = "Loaded with mmap, because $short."
        }
        if (-not $out.ok) { $out.log += @('its last lines:') + @($lines -notmatch $rate | Select-Object -Last 12) }
    } catch { $out.log += 'there is no log' }
    if ($out.note) { Write-Host (Hide-Private "  $($out.note)") }
    if (-not $out.ok) {
        Write-Host (Hide-Private "  FAILED, $($out.why)")
        $out.log | Select-Object -Last 13 | ForEach-Object { Write-Host (Hide-Private "  $_") }
    }
    $out
}

# Does the card memory add up? The run with no cache shows what the rest of the model takes, so a run with a cache should take that and its cache.
# In the testers' first 8 sets of runs it did, within 219 MiB. If it doesn't, something else used the card too, and the speeds can't be compared.
function Add-CardNotes {
    $rest = $rows[-1].card
    $known = $rows[-1].ok -and $rest -is [int]
    foreach ($r in $rows) {
        if (-not $r.ok -or $r.card -isnot [int] -or $r.size -le 0) { continue }
        $need = [int]$r.size + $(if ($known) { $rest } else { 0 })
        $sum = if ($known) { 'its cache and the rest of the model take {0:N0} MiB' -f $need } else { 'its cache alone takes {0:N0} MiB' -f $need }
        if ($r.card -lt $need - $(if ($known) { 1000 } else { 0 }) -or ($known -and $r.card -gt $need + 1000)) { $say = "The card memory doesn't add up: {0:N0} MiB measured, but $sum." -f $r.card }
        elseif ($mib - $r.before -lt $need) { $say = "The card was too full: {0:N0} MiB were free before it, but $sum." -f ($mib - $r.before) }
        else { continue }
        $say += " Perhaps another program used the card too. Don't compare these speeds. Close other programs that use the card, and run the test again."
        $r.note = (@($r.note, $say) -ne '') -join "`r`n  "
        Write-Host "`n$($r.name)`n  $say"
    }
}

if (-not (Test-Path -LiteralPath $Model)) { Write-Host 'There is no such model file.'; exit 1 }
$Model = (Resolve-Path -LiteralPath $Model).ProviderPath
$exe = Join-Path $PSScriptRoot 'llama-server.exe'
if (Get-Process llama-server -ErrorAction Ignore | Where-Object { $_.Path -eq $exe }) {
    Write-Host 'The llama-server.exe from this folder still runs, from start.cmd or an earlier test. Close it first (Task Manager, Details). Nothing was started.'
    exit 1
}
$mib = (Get-Card 'memory.total') -as [int]
if ($Slots -le 0 -and -not $mib) {
    Write-Host 'No NVIDIA card was found: nvidia-smi gave no answer. Is the NVIDIA driver installed? Nothing was started.'
    exit 1
}
if ($Slots -le 0 -and $mib -lt 5900) {
    Write-Host "Your card has $mib MiB. That is too small: 16 experts, the least this picks by itself, need about 5400 MiB. Nothing was started."
    Write-Host 'To try it anyway, give the number of experts yourself. 8 is the least:  .\test.cmd "C:\path\to\model.gguf" 8'
    exit 1
}
if ($Slots -le 0 -and $mib -lt 7500) { Write-Host "Your card has $mib MiB. That only just fits: it needs about 5400 MiB. Close other programs that use the card." }
if ($Slots -le 0) { $Slots = if ($mib -ge 31500) { 256 } elseif ($mib -ge 23500) { 192 } elseif ($mib -ge 15500) { 128 } elseif ($mib -ge 11000) { 64 } elseif ($mib -ge 7500) { 32 } else { 16 } }

$used = (Get-Card 'memory.used') -as [int]
if ($mib -and $used -gt $mib / 4) { Write-Host "Other programs already use $used of your card's $mib MiB. Close them first if you can, or the speeds may not be right." }

$cpu = 'unknown'; $ram = 'unknown'; $sys = [Environment]::OSVersion.VersionString; $ver = 'unknown'
try { $cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim() } catch { }
try { $os = Get-CimInstance Win32_OperatingSystem; $sys = "$($os.Caption) $($os.Version)"; $ram = '{0:N0} GB, {1:N0} GB free before the test' -f ($os.TotalVisibleMemorySize / 1MB), ($os.FreePhysicalMemory / 1MB) } catch { }
try { $ver = (Get-Item -LiteralPath $exe).LastWriteTimeUtc.ToString('yyyy-MM-dd') } catch { }
$facts = @("Version:    icecore-engine $version", "Card:       $(Get-Card 'name'), $mib MiB", "Driver:     $(Get-Card 'driver_version')", "PCIe:       gen $(Get-Card 'pcie.link.gen.max') x$(Get-Card 'pcie.link.width.current')",
           "Processor:  $cpu", "RAM:        $ram", "System:     $sys", "Model:      $(Split-Path $Model -Leaf)", "Build:      $ver")
$dir = $PSScriptRoot
$rows = @()

$rows += Measure-Setting "our cache, $Slots experts a layer" $exe @('--moe-cache-nopause', "$Slots") $true
$size = $rows[0].size; $same = 'the same'
if ($size -le 0) { $size = 934 + 72.656 * $Slots; $same = 'about the same,' }       # it stopped too early to say: worked out for Qwen4-35B-A3B Q4_K_M
$rows += Measure-Setting "llama.cpp's own cache, $same $([int]$size) MiB" $exe @('--moe-cache-mib', "$([int]$size)")
if ($Official) { $rows += Measure-Setting "the official build with its own cache, $([int]$size) MiB" (Join-Path $Official 'llama-server.exe') @('--moe-cache-mib', "$([int]$size)") }
$rows += Measure-Setting 'no cache, experts on the processor' $exe @()

Add-CardNotes
$report = Write-Report ''
Write-Host "`n$report`n"
$bad = @($rows | Where-Object { -not $_.ok }).Count
if ($bad) { Write-Host "$bad of $($rows.Count) failed. Please send the report anyway, that is what this test is for." }
Write-Host "This is in $(if ($dir -eq $PSScriptRoot) { 'report.txt' } else { Join-Path $dir 'report.txt' }). Read it through, then paste it into the test report form."
exit $(if ($bad) { 2 } else { 0 })
