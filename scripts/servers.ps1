param(
    [ValidateSet('start', 'status', 'stop', 'restart')]
    [string]$Action = 'start',
    [switch]$Lan
)
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $projectDir '.runtime'
$uiBindAddress = if ($Lan) { '0.0.0.0' } else { '127.0.0.1' }
New-Item -ItemType Directory -Path $runtimeDir -Force | Out-Null
$pythonExe = (Get-Command python -ErrorAction Stop).Source
if ($Action -in @('start', 'restart')) {
    Push-Location $projectDir
    try {
        & $pythonExe -c "import ast,pathlib,streamlit,uvicorn,fastapi,requests,dotenv; from packaging.version import Version; assert Version(streamlit.__version__) >= Version('1.56'), 'Install requirements.txt'; ast.parse(pathlib.Path('streamlit_app.py').read_text(encoding='utf-8'))"
        if ($LASTEXITCODE -ne 0) { throw 'Dependency/syntax preflight failed. Existing servers were left running.' }
    } finally { Pop-Location }
}
$services = @(
    @{ Name = 'api'; Port = 8000; Url = 'http://127.0.0.1:8000/health'; Match = 'uvicorn api.main:app'; Args = @('-m', 'uvicorn', 'api.main:app', '--host', '127.0.0.1', '--port', '8000') },
    @{ Name = 'ui'; Port = 8501; Url = 'http://127.0.0.1:8501/_stcore/health'; Match = 'streamlit run streamlit_app.py'; Args = @('-m', 'streamlit', 'run', 'streamlit_app.py', '--server.address', $uiBindAddress, '--server.port', '8501', '--server.headless', 'true') }
)

function Test-ServiceHealth($service) {
    try {
        $response = Invoke-WebRequest -Uri $service.Url -TimeoutSec 2 -UseBasicParsing
        if ($service.Name -eq 'api') {
            $body = $response.Content | ConvertFrom-Json
            return ($body.status -eq 'ok' -and $body.service -eq 'AI Smart Shopping Assistant API')
        }
        return ($response.StatusCode -eq 200 -and $response.Content.Trim() -eq 'ok')
    } catch { return $false }
}

foreach ($service in $services) {
    $statePath = Join-Path $runtimeDir ($service.Name + '.json')
    if ($Action -in @('stop', 'restart') -and (Test-Path -LiteralPath $statePath)) {
        $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($state.pid)"
        if ($process) {
            $executableChanged = $state.executable -and
                $process.ExecutablePath -and
                $process.ExecutablePath -ne $state.executable
            if ($process.CommandLine -notlike "*$($service.Match)*" -or
                $executableChanged -or
                $process.CreationDate.ToUniversalTime().Ticks -ne ([datetime]$state.created).ToUniversalTime().Ticks) {
                throw "Recorded $($service.Name) PID belongs to a different process; left untouched."
            }
            Stop-Process -Id $state.pid
            Wait-Process -Id $state.pid -Timeout 10 -ErrorAction SilentlyContinue
        }
    }
    if ($Action -in @('start', 'restart') -and -not (Test-ServiceHealth $service)) {
        $portProbe = [System.Net.Sockets.TcpClient]::new()
        try {
            $portProbe.Connect('127.0.0.1', $service.Port)
            $occupied = $true
        } catch { $occupied = $false } finally { $portProbe.Dispose() }
        if ($occupied) { throw "Port $($service.Port) is occupied by an unhealthy or different service; left untouched." }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
        $outLog = Join-Path $runtimeDir "$($service.Name)-$stamp.out.log"
        $errLog = Join-Path $runtimeDir "$($service.Name)-$stamp.err.log"
        $process = Start-Process -FilePath $pythonExe -ArgumentList $service.Args -WorkingDirectory $projectDir -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
        $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $($process.Id)"
        @{
            pid = $process.Id
            executable = if ($processInfo.ExecutablePath) { $processInfo.ExecutablePath } else { $pythonExe }
            created = $processInfo.CreationDate.ToUniversalTime().ToString('o')
            stdout = $outLog
            stderr = $errLog
        } | ConvertTo-Json | Set-Content -LiteralPath $statePath
        $ready = $false
        for ($attempt = 0; $attempt -lt 20; $attempt++) {
            if (Test-ServiceHealth $service) { $ready = $true; break }
            if ($process.HasExited) { break }
            Start-Sleep -Milliseconds 500
        }
        if (-not $ready) { throw "$($service.Name) failed to become ready. Inspect $errLog" }
    }
    $health = if (Test-ServiceHealth $service) { 'READY' } else { 'OFFLINE' }
    Write-Output "$($service.Name): $health | $($service.Url)"
}
if ($Lan -and $Action -notin @('stop')) {
    $lanAddresses = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object {
            $_.IPAddress -notlike '127.*' -and
            $_.IPAddress -notlike '169.254*' -and
            $_.PrefixOrigin -ne 'WellKnown'
        } |
        Select-Object -ExpandProperty IPAddress -Unique
    foreach ($address in $lanAddresses) {
        Write-Output "Phone URL: http://${address}:8501/?ui=table-v2"
    }
}
Write-Output "Logs and process records: $runtimeDir"
