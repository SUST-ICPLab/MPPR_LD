param(
    [string]$PythonExe = "python",
    [string]$RunName = "",
    [int]$Epochs = 300,
    [int]$BatchSize = 1,
    [string]$Device = "",
    [int]$LimitCases = 0,
    [string]$WarmStartCheckpoint = "code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt",
    [ValidateSet("sample", "mu")]
    [string]$ReconstructionLatentSource = "sample"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot

$ArgsList = @(
    "code/ultra/14b_high_quality_autoencoder/scripts/train_high_quality_autoencoder.py",
    "--epochs", "$Epochs",
    "--batch-size", "$BatchSize",
    "--limit-cases", "$LimitCases",
    "--reconstruction-latent-source", "$ReconstructionLatentSource"
)

if ($RunName -ne "") {
    $ArgsList += @("--run-name", $RunName)
}

if ($Device -ne "") {
    $ArgsList += @("--device", $Device)
}

if ($WarmStartCheckpoint -ne "") {
    $ArgsList += @("--warm-start-checkpoint", $WarmStartCheckpoint)
}

& $PythonExe @ArgsList
