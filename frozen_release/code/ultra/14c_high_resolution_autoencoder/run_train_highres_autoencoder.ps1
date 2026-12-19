param(
    [string]$PythonExe = "python",
    [Parameter(Mandatory=$true)][string]$RunName,
    [ValidateSet(4,8)][int]$SpatialDownsample = 4,
    [int]$LatentChannels = 4,
    [int]$BaseChannels = 24,
    [int]$Epochs = 100,
    [int]$Patience = 20,
    [int]$BatchSize = 1,
    [int]$Seed = 20260721,
    [string]$Device = "cuda",
    [string]$SplitManifest = "code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv",
    [string]$OutputDir = "code/ultra/14c_high_resolution_autoencoder/outputs",
    [switch]$NoAmp,
    [switch]$NonDeterministic,
    [switch]$Overwrite
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot
$ArgsList = @(
    "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py",
    "--run-name", $RunName, "--spatial-downsample", "$SpatialDownsample", "--latent-channels", "$LatentChannels",
    "--base-channels", "$BaseChannels", "--epochs", "$Epochs", "--patience", "$Patience", "--batch-size", "$BatchSize",
    "--seed", "$Seed", "--device", $Device, "--split-manifest", $SplitManifest, "--output-dir", $OutputDir
)
if ($NoAmp) { $ArgsList += "--no-amp" }
if ($NonDeterministic) { $ArgsList += "--non-deterministic" }
if ($Overwrite) { $ArgsList += "--overwrite" }
& $PythonExe @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
