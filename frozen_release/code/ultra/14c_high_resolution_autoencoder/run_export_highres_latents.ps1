param(
    [string]$PythonExe = "python",
    [Parameter(Mandatory=$true)][string]$Checkpoint,
    [Parameter(Mandatory=$true)][string]$GateSummary,
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$SplitManifest = "code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv",
    [string]$Splits = "train,val,test",
    [string]$Device = "cuda",
    [int]$BatchSize = 1,
    [int]$NumWorkers = 0,
    [switch]$AllowFailedGate,
    [switch]$Overwrite
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot
$ArgsList = @("code/ultra/14c_high_resolution_autoencoder/scripts/export_highres_latents.py", "--checkpoint", $Checkpoint, "--gate-summary", $GateSummary, "--split-manifest", $SplitManifest, "--output-dir", $OutputDir, "--splits", $Splits, "--device", $Device, "--batch-size", "$BatchSize", "--num-workers", "$NumWorkers")
if ($AllowFailedGate) { $ArgsList += "--allow-failed-gate" }
if ($Overwrite) { $ArgsList += "--overwrite" }
& $PythonExe @ArgsList
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
