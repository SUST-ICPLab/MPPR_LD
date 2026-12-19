# Step 8 3D VAE

This stage trains a compact spatial 3D VAE for the later latent diffusion model.

## Purpose

```text
MRI volume -> 3D encoder -> spatial latent map -> 3D decoder -> reconstruction
```

The VAE is not the final generator. Its job is to learn a stable latent space for neonatal injury MRI so that the next diffusion stage can model lower-resolution spatial latent maps instead of full 3D images.

## Scientific Default

The first training run should use `BONBID_HIE` only. This avoids mixing ADC and T2 images before the single-domain ADC reconstruction baseline is validated.

Later, FeTA/dHCP can be added as anatomy pretraining or a separate experiment.

## Default Input

```text
data-new/BONBID_HIE/metadata.csv
```

## Default Output

```text
code/step_8_3d_vae/outputs/
  latest_run.txt
  run_YYYYMMDD_HHMMSS_BONBID_HIE_128_128_128_bc24_lc8_bs2/
    run_config.json
    training_history.json
    checkpoints/
    reconstructions/
```

Each launch creates a new run directory by default, so old experiments are not overwritten.

## Smoke Test

```bash
python3 code/step_8_3d_vae/train_3d_vae.py --limit-cases 4 --epochs 1
```

Or use the editable shell launcher:

```bash
bash code/step_8_3d_vae/run_train_3d_vae.sh
```

## Formal First Run

```bash
python3 code/step_8_3d_vae/train_3d_vae.py \
  --datasets BONBID_HIE \
  --splits train \
  --target-shape 128,128,128 \
  --epochs 50 \
  --batch-size 2 \
  --learning-rate 1e-4 \
  --kl-weight 1e-4 \
  --base-channels 24 \
  --latent-channels 8
```

Or with the shell launcher:

```bash
MODE=train bash code/step_8_3d_vae/run_train_3d_vae.sh
```

Common overrides:

```bash
MODE=train EPOCHS=100 BATCH_SIZE=2 BASE_CHANNELS=24 DEVICE=cuda bash code/step_8_3d_vae/run_train_3d_vae.sh
```

Use a custom run name:

```bash
MODE=train RUN_NAME=vae_v1_bc24_bs2 bash code/step_8_3d_vae/run_train_3d_vae.sh
```

Only overwrite an existing run when you really mean it:

```bash
MODE=train RUN_NAME=vae_v1_bc24_bs2 OVERWRITE=1 bash code/step_8_3d_vae/run_train_3d_vae.sh
```

## Dependency

This script requires `torch`. The local bundled Python in this workspace does not include PyTorch, so run training on the server environment that has PyTorch installed.
