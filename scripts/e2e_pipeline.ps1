<#
.SYNOPSIS
    FraudShield end-to-end pipeline smoke test (tiny data, no Docker, no Kafka).

.DESCRIPTION
    Runs tests/integration/test_pipeline_e2e.py, which goes from synthetic data through
    training, MLflow promotion, the scoring API (in-process and uvicorn), Kafka-less stream
    replay, drift detection, the retrain-on-drift flow with hot reload, MLflow-mode serving
    and an online/offline feature parity check. Everything is written to a pytest temp dir;
    the real artifacts/, mlruns/ and mlflow.db are never touched.

    Output: reports/e2e/pipeline_e2e.log and reports/e2e/pipeline_e2e_summary.json

.EXAMPLE
    .\scripts\e2e_pipeline.ps1
#>
[CmdletBinding()]
param(
    [string]$Python = ".venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Push-Location $repo
try {
    $reportDir = Join-Path $repo "reports\e2e"
    New-Item -ItemType Directory -Force $reportDir | Out-Null
    $env:FRAUDSHIELD_E2E_REPORT_DIR = $reportDir
    $log = Join-Path $reportDir "pipeline_e2e.log"

    $sw = [Diagnostics.Stopwatch]::StartNew()
    # Native stderr must not abort the script; the exit code decides pass/fail.
    $ErrorActionPreference = "Continue"
    & $Python -m pytest tests/integration --run-integration -s -p no:cacheprovider 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    $sw.Stop()

    $status = if ($code -eq 0) { "PASSED" } else { "FAILED (exit $code)" }
    Write-Host ("`nE2E pipeline {0} in {1:N1}s. Log: {2}" -f $status, $sw.Elapsed.TotalSeconds, $log)
    exit $code
}
finally {
    Remove-Item Env:FRAUDSHIELD_E2E_REPORT_DIR -ErrorAction SilentlyContinue
    Pop-Location
}
