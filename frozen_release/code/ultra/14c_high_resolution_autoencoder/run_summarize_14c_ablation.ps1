param(
    [string]$PythonExe = "python",
    [Parameter(Mandatory=$true)][string]$ControlCsv,
    [Parameter(Mandatory=$true)][string]$CandidateCsv,
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$ControlLabel = "lowres_control",
    [string]$CandidateLabel = "highres_c4_s32",
    [int]$BootstrapRepeats = 10000,
    [int]$Seed = 20260721
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot
& $PythonExe code/ultra/14c_high_resolution_autoencoder/scripts/summarize_14c_ablation.py --control-csv $ControlCsv --candidate-csv $CandidateCsv --output-dir $OutputDir --control-label $ControlLabel --candidate-label $CandidateLabel --bootstrap-repeats "$BootstrapRepeats" --seed "$Seed"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
