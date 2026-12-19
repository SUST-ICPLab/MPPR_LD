param(
    [string]$PythonExe = "python",
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$RunName,
    [ValidateSet("train","val","test")][string]$Split = "val",
    [string]$Device = "cuda",
    [int]$BatchSize = 1,
    [int]$NumWorkers = 0,
    [switch]$Overwrite
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot
$ArgsList = @(
    "code/ultra/14c_high_resolution_autoencoder/scripts/evaluate_highres_autoencoder.py",
    "--checkpoint", $Checkpoint, "--run-name", $RunName,
    "--split-manifest", "code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv",
    "--split", $Split, "--device", $Device,
    "--output-root", "code/ultra/14d_64_latent_autoencoder/evaluation",
    "--batch-size", "$BatchSize", "--num-workers", "$NumWorkers", "--save-reconstructions"
)
if ($Overwrite) { $ArgsList += "--overwrite" }
& $PythonExe @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
