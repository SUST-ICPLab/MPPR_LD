# Step 14A: Quality Diagnosis

Purpose: diagnose why the current generated MRI is not yet clinical-grade.

This step should separate four possible bottlenecks:

```text
autoencoder reconstruction loss
latent diffusion denoising quality
conditioning weakness
decoder / image-space texture loss
```

## Runnable Script

```text
scripts/compare_real_recon_sample.py
```

The current script provides the first runnable diagnosis pass:

```text
real MRI vs Step 8 VAE reconstruction
Step 13b generated sample quality proxy metrics
real / reconstruction / generated montage
quality_summary.json and quality_report.md
```

## Local Command

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/14a_quality_diagnosis/run_quality_diagnosis.ps1 -RunName step14a_initial
```

If the default `python` command is unavailable in Codex Desktop, pass the bundled
Python path explicitly:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/14a_quality_diagnosis/run_quality_diagnosis.ps1 `
  -PythonExe "python" `
  -RunName step14a_initial
```

## Expected Outputs

```text
outputs/<run>/reconstruction_quality_metrics.csv
outputs/<run>/generated_quality_metrics.csv
outputs/<run>/quality_summary.json
outputs/<run>/quality_report.md
figures/<run>/real_vs_recon_vs_sample.png
```

## Decision

If reconstruction is poor, prioritize Step 14B. If reconstruction is good but
samples are poor, prioritize Step 16 diffusion and conditioning.
