param(
    [string]$PythonExe = "python",
    [string]$ManifestRun = "step18_split_20260718",
    [string]$SplitName = "holdout",
    [string]$OutputName = "step18_train_conditions_20260718",
    [string]$DiffusionCheckpoint = "code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt",
    [string]$VaeCheckpoint = "code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt",
    [int]$SamplesPerSubject = 1,
    [int]$BatchSize = 2,
    [int]$Seed = 20260718,
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..\..\..")
Set-Location $ProjectRoot

if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}

$SubjectSplit = "code/ultra/18_downstream_validation/datasets/$ManifestRun/$SplitName/subject_split.csv"
$OutputDir = "code/ultra/18_downstream_validation/datasets/generated/$OutputName"
& $PythonExe "code/ultra/18_downstream_validation/scripts/generate_step18_synthetic.py" `
    --subject-split $SubjectSplit `
    --diffusion-checkpoint $DiffusionCheckpoint `
    --vae-checkpoint $VaeCheckpoint `
    --output-dir $OutputDir `
    --samples-per-subject $SamplesPerSubject `
    --batch-size $BatchSize `
    --seed $Seed `
    --device $Device

Write-Host "[done] Step18 generated config: $OutputDir/sampling_config.json"
