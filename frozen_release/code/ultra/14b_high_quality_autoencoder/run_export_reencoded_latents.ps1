param(
    [string]$PythonExe = "python",
    [string]$Checkpoint = "",
    [string]$OutputDir = "code/ultra/14b_high_quality_autoencoder/outputs/reencoded_latents",
    [string]$Device = "",
    [int]$BatchSize = 1,
    [int]$LimitCases = 0
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot

if ($Checkpoint -eq "") {
    $LatestRunFile = "code/ultra/14b_high_quality_autoencoder/outputs/latest_run.txt"
    if (-not (Test-Path $LatestRunFile)) {
        throw "Checkpoint was not provided and latest_run.txt does not exist."
    }
    $LatestRun = (Get-Content $LatestRunFile -First 1).Trim()
    $Checkpoint = Join-Path $LatestRun "checkpoints/best.pt"
}

$ArgsList = @(
    "code/ultra/14b_high_quality_autoencoder/scripts/export_reencoded_latents.py",
    "--checkpoint", $Checkpoint,
    "--output-dir", $OutputDir,
    "--batch-size", "$BatchSize",
    "--limit-cases", "$LimitCases"
)

if ($Device -ne "") {
    $ArgsList += @("--device", $Device)
}

& $PythonExe @ArgsList
