param([string]$PythonExe = "python", [int]$MaxCases = 0)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot
& $PythonExe code/ultra/14d_64_latent_autoencoder/scripts/audit_preprocessing_contract.py --max-cases "$MaxCases"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
