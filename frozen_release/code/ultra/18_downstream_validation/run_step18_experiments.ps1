param(
    [string]$PythonExe = "python",
    [string]$ManifestRun = "step18_holdout_20260718",
    [string]$SplitName = "holdout",
    [string]$RunName = "step18_primary_20260718",
    [string]$Groups = "real_only,traditional,copy_paste,step13",
    [string]$Seeds = "20260718,20260719,20260720",
    [int]$Epochs = 200,
    [int]$Patience = 30,
    [int]$BatchSize = 1,
    [int]$BaseChannels = 8,
    [int]$StepsPerEpoch = 64,
    [double]$LearningRate = 0.0002,
    [string]$Device = "cuda",
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..\..")
Set-Location $ProjectRoot

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

$ManifestDir = "code/ultra/18_downstream_validation/datasets/$ManifestRun/$SplitName"
$OutputDir = "code/ultra/18_downstream_validation/outputs/$RunName"
$SummaryDir = "code/ultra/18_downstream_validation/evaluation/$RunName"
$Arguments = @(
    "code/ultra/18_downstream_validation/scripts/run_step18_experiments.py",
    "--manifest-dir", $ManifestDir,
    "--output-dir", $OutputDir,
    "--summary-dir", $SummaryDir,
    "--groups", $Groups,
    "--seeds", $Seeds,
    "--epochs", $Epochs,
    "--patience", $Patience,
    "--batch-size", $BatchSize,
    "--base-channels", $BaseChannels,
    "--steps-per-epoch", $StepsPerEpoch,
    "--learning-rate", $LearningRate,
    "--device", $Device
)
if ($Resume) {
    $Arguments += "--resume"
}

& $PythonExe @Arguments
Write-Host "[done] Step18 outputs: $OutputDir"
Write-Host "[done] Step18 evaluation: $SummaryDir"
