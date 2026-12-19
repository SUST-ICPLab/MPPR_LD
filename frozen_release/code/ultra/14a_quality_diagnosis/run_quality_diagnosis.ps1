param(
    [string]$PythonExe = "python",
    [string]$RunName = "",
    [int]$MaxGenerated = 200
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot

$ArgsList = @(
    "code/ultra/14a_quality_diagnosis/scripts/compare_real_recon_sample.py",
    "--max-generated", "$MaxGenerated"
)

if ($RunName -ne "") {
    $ArgsList += @("--run-name", $RunName)
}

& $PythonExe @ArgsList
