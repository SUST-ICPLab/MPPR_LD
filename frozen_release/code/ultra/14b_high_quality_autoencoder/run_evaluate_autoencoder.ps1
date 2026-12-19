param(
    [string]$PythonExe = "python",
    [string]$Checkpoint = "",
    [string]$RunName = "",
    [string]$Device = "",
    [int]$MaxCases = 0,
    [switch]$SaveReconstructions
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
    "code/ultra/14b_high_quality_autoencoder/scripts/evaluate_autoencoder.py",
    "--checkpoint", $Checkpoint,
    "--max-cases", "$MaxCases"
)

if ($RunName -ne "") {
    $ArgsList += @("--run-name", $RunName)
}

if ($Device -ne "") {
    $ArgsList += @("--device", $Device)
}

if ($SaveReconstructions) {
    $ArgsList += "--save-reconstructions"
}

& $PythonExe @ArgsList
