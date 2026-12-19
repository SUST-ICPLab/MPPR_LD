param(
    [string]$PythonExe = "python",
    [ValidateSet("highres_c1_s64", "highres_c2_s64")][string]$Arm = "highres_c1_s64",
    [string]$RunName = "",
    [int]$BaseChannels = 24,
    [int]$Epochs = 100,
    [int]$Patience = 20,
    [int]$BatchSize = 4,
    [int]$GradientAccumulationSteps = 1,
    [int]$Seed = 20260722,
    [string]$Device = "cuda",
    [int]$NumWorkers = 0,
    [switch]$Overwrite
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot
if ($Arm -eq "highres_c1_s64") { $LatentChannels=1; if ($RunName -eq "") {$RunName="step14d_highres_c1_s64"} }
else { $LatentChannels=2; if ($RunName -eq "") {$RunName="step14d_highres_c2_s64"} }
$ArgsList = @(
    "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py",
    "--run-name", $RunName, "--spatial-downsample", "2", "--latent-channels", "$LatentChannels",
    "--base-channels", "$BaseChannels", "--epochs", "$Epochs", "--patience", "$Patience",
    "--batch-size", "$BatchSize", "--gradient-accumulation-steps", "$GradientAccumulationSteps",
    "--seed", "$Seed", "--device", $Device, "--num-workers", "$NumWorkers",
    "--split-manifest", "code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv",
    "--output-dir", "code/ultra/14d_64_latent_autoencoder/outputs"
)
if ($Overwrite) { $ArgsList += "--overwrite" }
& $PythonExe @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
