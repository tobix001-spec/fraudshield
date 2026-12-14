<#
.SYNOPSIS
  FraudShield developer tasks for Windows (PowerShell equivalent of the Makefile).

.DESCRIPTION
  Dot-source once per session, then call the functions:
      . .\scripts\dev.ps1
      Show-FsHelp
      Invoke-FsTest
      Start-FsStack
      Start-FsDemo -Rate 100 -Limit 5000

  Or run a single task directly:
      .\scripts\dev.ps1 test
      .\scripts\dev.ps1 up
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('', 'help', 'install', 'test', 'lint', 'data', 'train', 'env', 'up', 'down',
                 'logs', 'ps', 'demo', 'demo-local', 'consume', 'loadtest')]
    [string]$Task = ''
)

$script:FsRoot = Split-Path -Parent $PSScriptRoot
$script:FsPython = Join-Path $script:FsRoot '.venv\Scripts\python.exe'

function Invoke-FsNative {
    # Run a native command from the repo root and fail loudly on a non-zero exit code.
    param([Parameter(Mandatory)][string]$Exe, [string[]]$Arguments = @())
    Push-Location $script:FsRoot
    try {
        & $Exe @Arguments
        if ($LASTEXITCODE -ne 0) { throw "'$Exe $($Arguments -join ' ')' exited with $LASTEXITCODE" }
    } finally { Pop-Location }
}

function Invoke-FsPython { param([string[]]$Arguments) Invoke-FsNative $script:FsPython $Arguments }
function Invoke-FsCompose { param([string[]]$Arguments) Invoke-FsNative 'docker' (@('compose') + $Arguments) }

function Show-FsHelp {
    @'
FraudShield dev tasks (. .\scripts\dev.ps1, then):
  Install-FsDeps                      create .venv + install all extras
  Invoke-FsTest [-PytestArgs ...]     run pytest
  Invoke-FsLint                       ruff check + format check + mypy
  New-FsData [-NUsers 2000 -Days 30]  generate synthetic parquet
  Invoke-FsTrain                      train + register (needs user approval)
  Initialize-Env                      create .env from .env.example
  Start-FsStack                       docker compose up -d --build
  Stop-FsStack [-Volumes]             docker compose down
  Show-FsLogs [-Service consumer]     follow logs
  Get-FsStatus                        docker compose ps
  Start-FsDemo [-Rate 50 -Limit N]    dockerised producer -> Kafka
  Start-FsDemoLocal [-Rate 50]        host producer -> localhost:9092
  Start-FsConsumer                    host consumer -> localhost:8000
  Invoke-FsLoadTest [-Users 50]       headless Locust run
'@ | Write-Host
}

function Install-FsDeps {
    if (-not (Test-Path $script:FsPython)) { Invoke-FsNative 'python' @('-m', 'venv', '.venv') }
    Invoke-FsPython @('-m', 'pip', 'install', '--upgrade', 'pip')
    Invoke-FsPython @('-m', 'pip', 'install', '-e', '.[ml,serving,streaming,monitoring,dev]')
}

function Invoke-FsTest { param([string[]]$PytestArgs = @()) Invoke-FsPython (@('-m', 'pytest') + $PytestArgs) }

function Invoke-FsLint {
    Invoke-FsPython @('-m', 'ruff', 'check', 'src', 'tests')
    Invoke-FsPython @('-m', 'ruff', 'format', '--check', 'src', 'tests')
    Invoke-FsPython @('-m', 'mypy', 'src')
}

function New-FsData {
    param([int]$NUsers = 2000, [int]$Days = 30, [string]$Out = 'data/raw/transactions.parquet')
    Invoke-FsPython @('-m', 'fraudshield.data.generator', '--n-users', $NUsers, '--days', $Days, '--out', $Out)
}

function Invoke-FsTrain {
    param([string[]]$TrainArgs = @(), [switch]$Yes)
    Write-Warning 'Full training runs need the project owner''s approval (MEMORY.md section 7).'
    if (-not $Yes) {
        $answer = Read-Host 'Type "yes" to continue'
        if ($answer -ne 'yes') { Write-Host 'aborted'; return }
    }
    Invoke-FsPython (@('-m', 'fraudshield.training.train') + $TrainArgs)
}

function Initialize-Env {
    $envFile = Join-Path $script:FsRoot '.env'
    if (-not (Test-Path $envFile)) {
        Copy-Item (Join-Path $script:FsRoot '.env.example') $envFile
        Write-Host 'created .env - review GRAFANA_ADMIN_PASSWORD'
    }
}

function Start-FsStack {
    Initialize-Env
    Invoke-FsCompose @('up', '-d', '--build')
    Write-Host 'API http://localhost:8000/docs | MLflow http://localhost:5000 | Prometheus http://localhost:9090 | Grafana http://localhost:3000'
}

function Stop-FsStack {
    param([switch]$Volumes)
    $composeArgs = @('--profile', 'demo', 'down')
    if ($Volumes) { $composeArgs += '-v' }
    Invoke-FsCompose $composeArgs
}

function Show-FsLogs {
    param([string]$Service = '')
    $composeArgs = @('logs', '-f', '--tail=100')
    if ($Service) { $composeArgs += $Service }
    Invoke-FsCompose $composeArgs
}

function Get-FsStatus { Invoke-FsCompose @('ps') }

function Start-FsDemo {
    param([double]$Rate = 50, [int]$Limit = 0)
    Initialize-Env
    $producerArgs = @('--profile', 'demo', 'run', '--rm', 'producer', 'python', '-m',
        'fraudshield.streaming.producer', '--rate', $Rate, '--rebase-time',
        '--labels-out', '/app/data/stream_labels.csv')
    if ($Limit -gt 0) { $producerArgs += @('--limit', $Limit) }
    Invoke-FsCompose $producerArgs
}

function Start-FsDemoLocal {
    param([double]$Rate = 50, [int]$Limit = 0, [switch]$DryRun)
    $producerArgs = @('-m', 'fraudshield.streaming.producer', '--rate', $Rate, '--rebase-time',
        '--labels-out', 'data/stream_labels.csv')
    if ($Limit -gt 0) { $producerArgs += @('--limit', $Limit) }
    if ($DryRun) { $producerArgs += '--dry-run' }
    Invoke-FsPython $producerArgs
}

function Start-FsConsumer {
    param([string]$ApiUrl = 'http://localhost:8000')
    Invoke-FsPython @('-m', 'fraudshield.streaming.consumer', '--api-url', $ApiUrl)
}

function Invoke-FsLoadTest {
    param([int]$Users = 50, [int]$SpawnRate = 10, [string]$Duration = '1m',
          [string]$ApiUrl = 'http://localhost:8000')
    Invoke-FsPython @('-m', 'locust', '-f', 'loadtest/locustfile.py', '--host', $ApiUrl,
        '--headless', '-u', $Users, '-r', $SpawnRate, '-t', $Duration, '--only-summary')
}

switch ($Task) {
    ''           { if ($MyInvocation.InvocationName -ne '.') { Show-FsHelp } }
    'help'       { Show-FsHelp }
    'install'    { Install-FsDeps }
    'test'       { Invoke-FsTest }
    'lint'       { Invoke-FsLint }
    'data'       { New-FsData }
    'train'      { Invoke-FsTrain }
    'env'        { Initialize-Env }
    'up'         { Start-FsStack }
    'down'       { Stop-FsStack }
    'logs'       { Show-FsLogs }
    'ps'         { Get-FsStatus }
    'demo'       { Start-FsDemo }
    'demo-local' { Start-FsDemoLocal }
    'consume'    { Start-FsConsumer }
    'loadtest'   { Invoke-FsLoadTest }
}
