param(
    [string]$PythonExe = "python",
    [string]$RunName = "step18_holdout_20260718",
    [string]$FixedSubjectSplit = "",
    [int]$Seed = 20260718,
    [int]$Folds = 1,
    [double]$SyntheticRatio = 1.0,
    [string]$Step13Config = "",
    [string]$Step18GeneratedConfig = "",
    [string]$Step16CConfig = "",
    [string]$UpgradedConfig = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..\..")
Set-Location $ProjectRoot

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

$OutputDir = "code/ultra/18_downstream_validation/datasets/$RunName"
$Arguments = @(
    "code/ultra/18_downstream_validation/scripts/build_experiment_manifests.py",
    "--output-dir", $OutputDir,
    "--seed", $Seed,
    "--folds", $Folds,
    "--synthetic-ratio", $SyntheticRatio
)
if ($Step13Config -ne "") {
    $Arguments += @("--step13-config", $Step13Config)
}
if ($FixedSubjectSplit -ne "") {
    $Arguments += @("--fixed-subject-split", $FixedSubjectSplit)
}
if ($Step18GeneratedConfig -ne "") {
    $Arguments += @("--step18-generated-config", $Step18GeneratedConfig)
}
if ($Step16CConfig -ne "") {
    $Arguments += @("--step16c-config", $Step16CConfig)
}
if ($UpgradedConfig -ne "") {
    $Arguments += @("--upgraded-config", $UpgradedConfig)
}
& $PythonExe @Arguments

Write-Host "[done] Step18 manifests: $OutputDir"
