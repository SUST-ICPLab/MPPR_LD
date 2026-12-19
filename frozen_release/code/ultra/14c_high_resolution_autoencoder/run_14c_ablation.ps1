param(
    [string]$PythonExe = "python",
    [string[]]$Arms = @("lowres_control", "highres_c4_s32"),
    [string]$Device = "cuda",
    [int]$Epochs = 100,
    [int]$Patience = 20,
    [int]$BatchSize = 1,
    [int]$BaseChannels = 24,
    [int]$Seed = 20260721,
    [switch]$NoResume,
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")
Set-Location $RepoRoot
$status = 0
foreach ($arm in $Arms) {
    switch ($arm) {
        "lowres_control" { $runName="step14c_lowres_control"; $downsample=8; $latent=8 }
        "highres_c1_capacity_matched" { $runName="step14c_highres_c1_capacity_matched"; $downsample=4; $latent=1 }
        "highres_c4_s32" { $runName="step14c_highres_c4_s32"; $downsample=4; $latent=4 }
        default { throw "Unknown arm: $arm" }
    }
    $checkpoint = "code/ultra/14c_high_resolution_autoencoder/outputs/$runName/best.pt"
    if (-not $NoResume -and (Test-Path $checkpoint) -and -not $Force) {
        Write-Host "[skip] existing checkpoint: $checkpoint"
    } else {
        $trainArgs = @("-ExecutionPolicy", "Bypass", "-File", "code/ultra/14c_high_resolution_autoencoder/run_train_highres_autoencoder.ps1", "-PythonExe", $PythonExe, "-RunName", $runName, "-SpatialDownsample", "$downsample", "-LatentChannels", "$latent", "-BaseChannels", "$BaseChannels", "-Epochs", "$Epochs", "-Patience", "$Patience", "-BatchSize", "$BatchSize", "-Seed", "$Seed", "-Device", $Device)
        if ($Force) { $trainArgs += "-Overwrite" }
        & powershell @trainArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $evalName = "${runName}_test"
    $evalCsv = "code/ultra/14c_high_resolution_autoencoder/evaluation/$evalName/reconstruction_metrics.csv"
    if (-not $NoResume -and (Test-Path $evalCsv) -and -not $Force) {
        Write-Host "[skip] existing evaluation: $evalCsv"
    } else {
        $evalArgs = @("-ExecutionPolicy", "Bypass", "-File", "code/ultra/14c_high_resolution_autoencoder/run_evaluate_highres_autoencoder.ps1", "-PythonExe", $PythonExe, "-Checkpoint", $checkpoint, "-RunName", $evalName, "-Device", $Device)
        if ($Force) { $evalArgs += "-Overwrite" }
        & powershell @evalArgs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
$controlCsv = "code/ultra/14c_high_resolution_autoencoder/evaluation/step14c_lowres_control_test/reconstruction_metrics.csv"
foreach ($candidate in @(@("highres_c1_capacity_matched", "ablation_c1_vs_control"), @("highres_c4_s32", "ablation_c4_vs_control"))) {
    if ($Arms -contains $candidate[0]) {
        $candidateCsv = "code/ultra/14c_high_resolution_autoencoder/evaluation/step14c_${candidate[0]}_test/reconstruction_metrics.csv"
        try {
            & $PythonExe code/ultra/14c_high_resolution_autoencoder/scripts/summarize_14c_ablation.py --control-csv $controlCsv --candidate-csv $candidateCsv --output-dir "code/ultra/14c_high_resolution_autoencoder/evaluation/$($candidate[1])" --control-label lowres_control --candidate-label $candidate[0]
            if ($LASTEXITCODE -ne 0) { $status=2 }
        } catch { $status=2; Write-Warning $_ }
    }
}
if ($status -ne 0) { throw "At least one Step14C ablation gate failed. Do not export latents." }
Write-Host "[done] Step14C ablation completed."
