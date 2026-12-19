param(
    [string]$PythonExe = "python",
    [string]$DiffusionCheckpoint = "code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt",
    [string]$DiffusionOutputDir = "code/step_12_lesion_aware_latent_diffusion/outputs",
    [string]$ConditionedLatentPath = "code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt",
    [string]$VaeCheckpoint = "code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt",
    [int]$MaxCases = 12,
    [int]$NumRepeats = 4,
    [int]$Seed = 20260624,
    [string]$Device = "cuda",
    [int]$DecodeBatchSize = 4,
    [string]$SampleName = "ultra_step13b",
    [int]$MaxFigureGroups = 8
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..\..")
Set-Location $ProjectRoot

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$RunName = "${SampleName}_${RunStamp}"
$StepDir = "code/ultra/13b_controllability_stress"
$SelectionDir = "${StepDir}/selection/${RunName}"
$SampleDir = "${StepDir}/samples/${RunName}"
$EvalDir = "${StepDir}/evaluation/${RunName}"
$FigureDir = "${StepDir}/figures/${RunName}"

& $PythonExe "${StepDir}/scripts/select_stress_cases.py" `
    --max-cases $MaxCases `
    --output-dir $SelectionDir

$LesionIndices = (Get-Content (Join-Path $SelectionDir "selected_indices.txt")).Trim()
$IndexParts = $LesionIndices.Split(",") | Where-Object { $_ -ne "" }
$ForegroundIndices = ($IndexParts | Select-Object -First ([Math]::Min(2, $IndexParts.Count))) -join ","

& $PythonExe code/step_13_counterfactual_sampling/sample_counterfactual_step12.py `
    --diffusion-checkpoint $DiffusionCheckpoint `
    --diffusion-output-dir $DiffusionOutputDir `
    --conditioned-latent-path $ConditionedLatentPath `
    --foreground-indices $ForegroundIndices `
    --lesion-indices $LesionIndices `
    --include-zero-lesion `
    --include-foreground-swap-control `
    --num-repeats $NumRepeats `
    --vae-checkpoint $VaeCheckpoint `
    --output-dir $SampleDir `
    --decode-batch-size $DecodeBatchSize `
    --seed $Seed `
    --device $Device

& $PythonExe code/step_13_counterfactual_sampling/evaluate_counterfactual_pairs.py `
    --sample-dir $SampleDir `
    --output-dir $EvalDir

& $PythonExe code/step_13_counterfactual_sampling/visualize_counterfactual_pairs.py `
    --sample-dir $SampleDir `
    --output-dir $FigureDir `
    --max-groups $MaxFigureGroups

& $PythonExe "${StepDir}/scripts/summarize_ultra_stress.py" `
    --metrics-csv (Join-Path $EvalDir "counterfactual_pair_metrics.csv") `
    --selected-cases (Join-Path $SelectionDir "selected_cases.csv") `
    --output-dir $EvalDir

Write-Host "[done] Ultra selection dir: $SelectionDir"
Write-Host "[done] Ultra sample dir: $SampleDir"
Write-Host "[done] Ultra evaluation dir: $EvalDir"
Write-Host "[done] Ultra figure dir: $FigureDir"
