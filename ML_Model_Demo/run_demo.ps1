param(
    [ValidateSet('all', 'review', 'product', 'buy')]
    [string]$Model = 'all',
    [switch]$Setup
)

$ErrorActionPreference = 'Stop'
$runtimeRoot = Join-Path $PSScriptRoot '.venv'
$demoScript = Join-Path $PSScriptRoot 'run_demo.py'
$currentEnv = Join-Path $runtimeRoot 'current'
$legacyEnv = Join-Path $runtimeRoot 'legacy'

function Get-DemoPython([string]$EnvironmentPath, [string]$RequirementsFile) {
    $python = Join-Path $EnvironmentPath 'Scripts/python.exe'
    if ($Setup) {
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw 'Setup needs uv available on PATH. See README.md.'
        }
        if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
            New-Item -ItemType Directory -Force -Path $runtimeRoot | Out-Null
            & uv venv --python 3.11 $EnvironmentPath | Out-Host
            if ($LASTEXITCODE -ne 0) { throw "Could not create the demo environment: $EnvironmentPath" }
        }
        & uv pip install --python $python --only-binary ':all:' -r (Join-Path $PSScriptRoot $RequirementsFile) | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Could not install dependencies from $RequirementsFile." }
    }
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'Demo environment not found. Run this launcher with -Setup once.'
    }
    return $python
}

if ($Model -ne 'buy') {
    $currentPython = Get-DemoPython $currentEnv 'requirements.txt'
    $selection = if ($Model -eq 'all') { 'current' } else { $Model }
    & $currentPython -I $demoScript --model $selection
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Model -in @('all', 'buy')) {
    $legacyPython = Get-DemoPython $legacyEnv 'requirements-legacy.txt'
    & $legacyPython -I $demoScript --model buy
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
