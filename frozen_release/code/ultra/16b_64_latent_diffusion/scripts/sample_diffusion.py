#!/usr/bin/env python
"""DDIM sample Step16B and decode with the frozen Step14D c2-s64 autoencoder."""

from __future__ import annotations

import argparse
import gzip
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import ConditionalUNet3D64, DiffusionSchedule, EXPECTED_LATENT_SHAPE, torch_load_compatible, validate_metadata, write_json


REPO_ROOT = Path(__file__).resolve().parents[4]
AUTOENCODER_SCRIPT_DIR = REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts"
if str(AUTOENCODER_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOENCODER_SCRIPT_DIR))
from train_highres_autoencoder import HighResAutoencoder  # noqa: E402


def write_nifti_float32(path: Path, array: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(array, dtype=np.float32)
    header = bytearray(348)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, *array.shape, 1, 1, 1, 1)
    struct.pack_into("<h", header, 70, 16)
    struct.pack_into("<h", header, 72, 32)
    struct.pack_into("<8f", header, 76, 0.0, *spacing, 0.0, 0.0, 0.0, 0.0)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<f", header, 112, 1.0)
    header[344:348] = b"n+1\0"
    with gzip.open(path, "wb") as handle:
        handle.write(bytes(header) + b"\0\0\0\0" + array.tobytes(order="F"))


def load_autoencoder(path: Path, device: torch.device) -> HighResAutoencoder:
    checkpoint = torch_load_compatible(path, device)
    config = checkpoint.get("model_config") or {}
    required = {"input_shape", "base_channels", "latent_channels", "spatial_downsample"}
    missing = sorted(required - set(config))
    if missing:
        raise RuntimeError(f"Autoencoder checkpoint lacks model_config fields: {missing}")
    contract = (int(config["latent_channels"]), int(config["spatial_downsample"]))
    if contract != (2, 2):
        raise RuntimeError(f"Sampler requires frozen c2-s64 autoencoder contract (2 channels, downsample 2); got {contract}.")
    model = HighResAutoencoder(
        tuple(int(value) for value in config["input_shape"]),
        int(config["base_channels"]),
        int(config["latent_channels"]),
        int(config["spatial_downsample"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval().requires_grad_(False)


def select_conditions(
    payload: dict[str, Any], split: str, subject_ids: list[str], samples_per_condition: int, allow_test: bool
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    conditions = payload.get("conditions")
    if conditions is None:
        conditions = payload.get("anatomy_conditions")
    metadata = payload.get("metadata") or []
    if not isinstance(conditions, torch.Tensor) or tuple(conditions.shape) != (82, 2, 64, 64, 64):
        raise RuntimeError(f"Sampling condition tensor must be [82,2,64,64,64]; got {getattr(conditions, 'shape', None)}")
    if not torch.isfinite(conditions).all() or not torch.all((conditions == 0) | (conditions == 1)):
        raise RuntimeError("Sampling conditions must be finite binary tensors.")
    if payload.get("condition_channel_names") != ["lesion", "foreground"]:
        raise RuntimeError("Sampling condition channel order must be ['lesion', 'foreground'].")
    split_indices = validate_metadata(metadata)
    if split == "test" and not allow_test:
        raise RuntimeError("Test conditions are locked. Use --allow-test only after the diffusion model is frozen.")
    available = split_indices[split]
    by_subject = {str(metadata[index]["subject_id"]): index for index in available}
    if subject_ids:
        missing = [subject_id for subject_id in subject_ids if subject_id not in by_subject]
        if missing:
            raise RuntimeError(f"Requested subjects are not in split {split}: {missing}")
        selected_indices = [by_subject[subject_id] for subject_id in subject_ids]
    else:
        selected_indices = available[:1]
    selected, rows = [], []
    for index in selected_indices:
        for replicate in range(samples_per_condition):
            selected.append(conditions[index].float())
            rows.append({**metadata[index], "condition_index": index, "replicate": replicate})
    return torch.stack(selected), rows


@torch.no_grad()
def ddim_sample(
    model: ConditionalUNet3D64,
    schedule: DiffusionSchedule,
    condition: torch.Tensor,
    steps: int,
    guidance_scale: float,
    device: torch.device,
    amp: bool,
) -> torch.Tensor:
    if not 1 <= steps <= schedule.timesteps:
        raise ValueError(f"DDIM steps must be within [1,{schedule.timesteps}].")
    shape = (condition.shape[0], *EXPECTED_LATENT_SHAPE)
    latent = torch.randn(shape, device=device)
    condition = condition.to(device)
    time_indices = torch.linspace(schedule.timesteps - 1, 0, steps, device=device).round().long().unique_consecutive()
    for position, timestep in enumerate(time_indices):
        time_batch = torch.full((shape[0],), int(timestep), device=device, dtype=torch.long)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            conditional_noise = model(latent, time_batch, condition)
            if guidance_scale != 1.0:
                unconditional_noise = model(latent, time_batch, torch.zeros_like(condition))
                predicted_noise = unconditional_noise + guidance_scale * (conditional_noise - unconditional_noise)
            else:
                predicted_noise = conditional_noise
        alpha = schedule.alpha_bar[timestep]
        clean = (latent - (1.0 - alpha).sqrt() * predicted_noise.float()) / alpha.sqrt()
        if position + 1 < len(time_indices):
            previous_alpha = schedule.alpha_bar[time_indices[position + 1]]
            latent = previous_alpha.sqrt() * clean + (1.0 - previous_alpha).sqrt() * predicted_noise.float()
        else:
            latent = clean
        print(f"[ddim] {position + 1}/{len(time_indices)} t={int(timestep)}", flush=True)
    return latent


def sample(args: argparse.Namespace) -> None:
    if args.samples_per_condition < 1:
        raise ValueError("samples_per_condition must be positive.")
    if args.guidance_scale < 0:
        raise ValueError("guidance_scale must be non-negative.")
    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Output exists: {output_dir}. Choose a new directory or use --overwrite.")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    diffusion = torch_load_compatible(args.diffusion_checkpoint, device)
    if tuple(diffusion.get("latent_shape", [])) != EXPECTED_LATENT_SHAPE:
        raise RuntimeError(f"Diffusion checkpoint latent shape is not {EXPECTED_LATENT_SHAPE}.")
    if diffusion.get("training_contract", {}).get("test_used_for_training") is not False:
        raise RuntimeError("Diffusion checkpoint does not prove that test subjects were excluded from training.")
    config = diffusion["model_config"]
    model = ConditionalUNet3D64(
        latent_channels=int(config["latent_channels"]),
        condition_channels=int(config["condition_channels"]),
        base_channels=int(config["base_channels"]),
        time_dim=int(config["time_dim"]),
        dropout=float(config.get("dropout", 0.0)),
        use_checkpoint=False,
    ).to(device)
    model.load_state_dict(diffusion.get("ema_model_state") or diffusion["model_state"], strict=True)
    model.eval().requires_grad_(False)
    dataset = torch_load_compatible(args.conditioned_dataset, "cpu")
    subject_ids = [value.strip() for value in args.subject_ids.split(",") if value.strip()]
    condition, metadata = select_conditions(dataset, args.split, subject_ids, args.samples_per_condition, args.allow_test)
    schedule_config = diffusion["schedule_config"]
    schedule = DiffusionSchedule(
        int(schedule_config["timesteps"]),
        float(schedule_config["beta_start"]),
        float(schedule_config["beta_end"]),
        device,
    )
    normalized_latents = ddim_sample(model, schedule, condition, args.ddim_steps, args.guidance_scale, device, args.amp)
    mean = diffusion["latent_mean"].to(device).view(1, 2, 1, 1, 1)
    std = diffusion["latent_std"].to(device).view(1, 2, 1, 1, 1)
    raw_latents = normalized_latents * std + mean
    autoencoder = load_autoencoder(args.autoencoder_checkpoint, device)
    with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
        decoded = autoencoder.decode(raw_latents).float().cpu()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "normalized_latents": normalized_latents.cpu(),
        "latents": raw_latents.cpu(),
        "conditions": condition.cpu(),
        "metadata": metadata,
        "diffusion_checkpoint": str(args.diffusion_checkpoint).replace("\\", "/"),
        "autoencoder_checkpoint": str(args.autoencoder_checkpoint).replace("\\", "/"),
    }, output_dir / "sampled_latents.pt")
    for index in range(decoded.shape[0]):
        subject = str(metadata[index].get("subject_id", "condition"))
        replicate = int(metadata[index].get("replicate", 0))
        write_nifti_float32(output_dir / "generated_mri" / f"subject_{subject}_rep_{replicate:02d}.nii.gz", decoded[index, 0].numpy())
    write_json(output_dir / "sampling_summary.json", {
        "status": "complete",
        "num_samples": int(decoded.shape[0]),
        "split": args.split,
        "subject_ids": [row.get("subject_id") for row in metadata],
        "latent_shape": list(EXPECTED_LATENT_SHAPE),
        "decoded_shape": list(decoded.shape[1:]),
        "decoded_intensity_contract": "autoencoder_normalized_range_minus1_to_1_not_physical_adc_units",
        "ddim_steps": args.ddim_steps,
        "guidance_scale": args.guidance_scale,
        "seed": args.seed,
        "diffusion_checkpoint": args.diffusion_checkpoint,
        "autoencoder_checkpoint": args.autoencoder_checkpoint,
        "used_ema": "ema_model_state" in diffusion,
    })
    print(f"[done] generated {decoded.shape[0]} MRI volumes: {output_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Sample frozen Step16B 2x64^3 diffusion and decode MRI.")
    result.add_argument("--diffusion-checkpoint", type=Path, required=True)
    result.add_argument("--conditioned-dataset", type=Path, default=REPO_ROOT / "code/ultra/16b_64_latent_diffusion/conditioned_dataset/step16b_conditions_only.pt")
    result.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--split", choices=("train", "val", "test"), default="val")
    result.add_argument("--subject-ids", default="")
    result.add_argument("--samples-per-condition", type=int, default=1)
    result.add_argument("--ddim-steps", type=int, default=50)
    result.add_argument("--guidance-scale", type=float, default=1.5)
    result.add_argument("--seed", type=int, default=20260723)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--no-amp", dest="amp", action="store_false")
    result.add_argument("--allow-test", action="store_true")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
