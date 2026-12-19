param(
    [string]$PythonExe = "python",
    [Parameter(Mandatory=$true)][string]$ControlCsv,
    [Parameter(Mandatory=$true)][string]$CandidateCsv,
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$ControlLabel = "control",
    [string]$CandidateLabel = "step14d_candidate",
    [string]$SplitLabel = "val",
    [int]$Seed = 20260722
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot
& $PythonExe code/ultra/14c_high_resolution_autoencoder/scripts/summarize_14c_ablation.py --control-csv $ControlCsv --candidate-csv $CandidateCsv --output-dir $OutputDir --control-label $ControlLabel --candidate-label $CandidateLabel --split-label $SplitLabel --seed "$Seed"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
