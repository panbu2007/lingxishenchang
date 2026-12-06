# Run from Windows PowerShell. Child processes share this console and stop together.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$front = Join-Path $root 'frontend'
$back = Join-Path $root 'backend'
$python = Join-Path $back '.venv\Scripts\python.exe'
$vite = Join-Path $front 'node_modules\vite\bin\vite.js'
$envFile = Join-Path $root '.env'

function Get-LocalAsrPort([string]$path) {
    $config = @{ ASR_MODEL = 'qwen3-omni-flash'; ASR_FALLBACK_MODELS = ''
                 LOCAL_ASR_BASE = ''; LOCAL_ASR_MODEL = 'Qwen/Qwen3-ASR-0.6B' }
    foreach ($line in [IO.File]::ReadLines($path)) {
        if ($line -match '^\s*(?:export\s+)?(ASR_MODEL|ASR_FALLBACK_MODELS|LOCAL_ASR_BASE|LOCAL_ASR_MODEL)\s*=\s*(.*)$') {
            $key = $Matches[1]
            $value = $Matches[2] -replace '\s+#.*$', ''
            $config[$key] = $value.Trim().Trim('"', "'")
        }
    }
    foreach ($key in @($config.Keys)) {
        $value = [Environment]::GetEnvironmentVariable($key)
        if ($null -ne $value) { $config[$key] = $value.Trim() }
    }
    $base = $config.LOCAL_ASR_BASE
    $uri = $null
    if (-not [uri]::TryCreate($base, [UriKind]::Absolute, [ref]$uri) -or
        $uri.Scheme -notin @('http', 'https') -or $uri.Host -notin @('127.0.0.1', 'localhost')) { return }
    foreach ($name in ($config.ASR_MODEL + ',' + $config.ASR_FALLBACK_MODELS).Split(',')) {
        $model = $name.Trim()
        if ($model -and ($model -in @('local', 'qwen3-asr-local', $config.LOCAL_ASR_MODEL) -or $model -like 'local:*')) {
            if ($base -match '^https?://(?:localhost|127\.0\.0\.1):\d+') { return $uri.Port }
            return 8001
        }
    }
}

function Start-LocalAsr([int]$port, [string]$owner, [string]$directory) {
    $url = "http://127.0.0.1:$port"
    try {
        if ((Invoke-RestMethod "$url/health" -TimeoutSec 1 -ErrorAction Stop).status -eq 'ok') {
            Write-Host "Reusing local WSL ASR at $url"
            return
        }
    } catch { } # WSL loopback listeners are not always listed by Get-NetTCPConnection.
    try {
        if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) {
            throw "Port $port is occupied and its ASR health check failed."
        }
        $wsl = (Get-Command wsl.exe -ErrorAction Stop).Source
        $distros = Get-ChildItem 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss' -ErrorAction SilentlyContinue
        if ('Ubuntu-22.04' -notin @($distros | ForEach-Object { $_.GetValue('DistributionName') })) {
            throw 'Ubuntu-22.04 is unavailable.'
        }
        $arguments = @('-d', 'Ubuntu-22.04', '--', 'env', "SYNAPBOX_ASR_OWNER=$owner",
                       'QWEN_ASR_HOST=127.0.0.1', "QWEN_ASR_PORT=$port")
        foreach ($key in 'QWEN_ASR_MODEL', 'HF_ENDPOINT', 'QWEN_ASR_SOURCE') {
            $value = [Environment]::GetEnvironmentVariable($key)
            if ($value) { $arguments += ('"{0}={1}"' -f $key, $value) }
        }
        $arguments += 'setsid', '--wait', 'bash', './setup_wsl.sh', '--serve'
        Write-Host "Starting local WSL ASR at $url"
        $child = Start-Process -FilePath $wsl -WorkingDirectory $directory -ArgumentList $arguments -NoNewWindow -PassThru
        # Windows PowerShell needs an open process handle to read ExitCode after exit.
        $null = $child.Handle
        return $child
    } catch {
        Write-Warning "Local WSL ASR could not start. $($_.Exception.Message) Using the configured cloud fallback chain."
    }
}

function Stop-OwnedLocalAsr([System.Diagnostics.Process]$child, [string]$owner, [string]$directory) {
    if (-not $child.HasExited) { Stop-Process -InputObject $child -ErrorAction SilentlyContinue }
    & wsl.exe -d Ubuntu-22.04 --cd $directory -- bash -lc "exec bash ./setup_wsl.sh --stop-owned $owner"
}

if (-not (Test-Path -LiteralPath $envFile)) {
    Copy-Item -LiteralPath (Join-Path $root '.env.example') -Destination $envFile
}
foreach ($port in @(8000, 5173)) {
    if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) {
        throw "Port $port is already in use. Close the previous development session and retry."
    }
}
$node = (Get-Command node -ErrorAction Stop).Source
$uv = (Get-Command uv -ErrorAction Stop).Source
$children = @()
$asrPort = Get-LocalAsrPort $envFile
$asrDir = Join-Path $root 'wsl_asr'
$asrOwner = [guid]::NewGuid().ToString('N')
$wslAsrChild = $null
$ownsWslAsr = $false
$asrNotice = ''
try {
    if ($asrPort) {
        $asrNotice = "   Local ASR http://127.0.0.1:$asrPort"
        $wslAsrChild = Start-LocalAsr $asrPort $asrOwner $asrDir
        $ownsWslAsr = $null -ne $wslAsrChild
    }
    & $uv sync --project $back --python 3.11 --locked
    if ($LASTEXITCODE) { throw 'Backend dependency setup failed.' }
    Push-Location $front
    try {
        # npm ci also restores the correct dependencies after a lockfile change.
        $lock = (Get-FileHash -LiteralPath 'package-lock.json').Hash
        $stamp = 'node_modules\.synapbox-lock'
        if (-not (Test-Path -LiteralPath $vite) -or -not (Test-Path $stamp) -or ((Get-Content $stamp -Raw).Trim() -ne $lock)) {
            & npm.cmd ci --prefer-offline --registry=https://registry.npmjs.org --no-audit --no-fund
            if ($LASTEXITCODE) { throw 'Frontend dependency setup failed.' }
            Set-Content -LiteralPath $stamp -Value $lock -Encoding ascii
        }
    } finally { Pop-Location }
    $children += Start-Process -FilePath $python -WorkingDirectory $root -NoNewWindow -PassThru -ArgumentList @(
        '-m', 'uvicorn', 'backend.app:app', '--host', '127.0.0.1', '--port', '8000')
    $null = $children[-1].Handle
    $children += Start-Process -FilePath $node -WorkingDirectory $front -NoNewWindow -PassThru -ArgumentList @(
        'node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', '5173', '--strictPort')
    $null = $children[-1].Handle
    Write-Host "Console http://127.0.0.1:5173   API http://127.0.0.1:8000$asrNotice   Ctrl+C to stop."
    $asrExitReported = $false
    while (-not ($children | Where-Object HasExited)) {
        if ($ownsWslAsr -and -not $asrExitReported -and $wslAsrChild.HasExited) {
            Write-Warning "Local WSL ASR exited with code $($wslAsrChild.ExitCode). Using the configured cloud fallback chain."
            $asrExitReported = $true
        }
        Start-Sleep -Milliseconds 400
    }
    foreach ($child in $children) {
        if ($child.HasExited -and $child.ExitCode -ne 0) { throw "Service exited with code $($child.ExitCode)." }
    }
} finally {
    foreach ($child in $children) {
        if (-not $child.HasExited) { Stop-Process -Id $child.Id -ErrorAction SilentlyContinue }
    }
    if ($ownsWslAsr) {
        Stop-OwnedLocalAsr $wslAsrChild $asrOwner $asrDir
    }
}
