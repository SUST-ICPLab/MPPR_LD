param(
    [string]$PythonExe = "python",
    [string]$DiffusionCheckpoint = "code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt",
    [string]$DiffusionOutputDir = "code/step_12_lesion_aware_latent_diffusion/outputs",
    [string]$ConditionedLatentPath = "code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt",
    [string]$VaeCheckpoint = "code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt",
    [string]$ForegroundIndices = "0,3",
    [string]$LesionIndices = "0,3",
    [int]$NumRepeats = 4,
    [bool]$IncludeForegroundSwapControl = $true,
    [int]$Seed = 20260624,
    [string]$Device = "cuda",
    [int]$DecodeBatchSize = 4,
    [string]$SampleName = "step13_counterfactual",
    [int]$MaxFigureGroups = 4
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..")
Set-Location $ProjectRoot

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

$RunStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$SampleDir = "code/step_13_counterfactual_sampling/samples/${SampleName}_${RunStamp}"
$EvalDir = "code/step_13_counterfactual_sampling/evaluation/${SampleName}_${RunStamp}"
$FigureDir = "code/step_13_counterfactual_sampling/figures/${SampleName}_${RunStamp}"

$ControlArgs = @()
if ($IncludeForegroundSwapControl) {
    $ControlArgs += "--include-foreground-swap-control"
} else {
    $ControlArgs += "--no-foreground-swap-control"
}

& $PythonExe code/step_13_counterfactual_sampling/sample_counterfactual_step12.py `
    --diffusion-checkpoint $DiffusionCheckpoint `
    --diffusion-output-dir $DiffusionOutputDir `
    --conditioned-latent-path $ConditionedLatentPath `
    --foreground-indices $ForegroundIndices `
    --lesion-indices $LesionIndices `
    --include-zero-lesion `
    @ControlArgs `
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

Write-Host "[done] Step 13 sample dir: $SampleDir"
Write-Host "[done] Step 13 evaluation dir: $EvalDir"
Write-Host "[done] Step 13 figure dir: $FigureDir"
