#!/usr/bin/env python
"""Generate Step18-only synthetic MRI from train-split full conditions.

Unlike the Step13b stress test, this script uses every eligible training subject
as its own foreground/lesion condition. That avoids training a segmentation model
on repeated anatomy from only two foreground cases.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
STEP8_DIR = PROJECT_ROOT / "code" / "step_8_3d_vae"
STEP9_DIR = PROJECT_ROOT / "code" / "step_9_latent_diffusion"
STEP11_DIR = PROJECT_ROOT / "code" / "step_11_anatomy_conditioned_latent_diffusion"
STEP12_DIR = PROJECT_ROOT / "code" / "step_12_lesion_aware_latent_diffusion"
for directory in (STEP8_DIR, STEP9_DIR, STEP11_DIR, STEP12_DIR):
    sys.path.insert(0, str(directory))

from sample_anatomy_conditioned_latent_diffusion import load_vae, torch_load_compatible  # noqa: E402
from train_3d_vae import write_nifti_float32  # noqa: E402
from train_lesion_aware_latent_diffusion import LesionAwareConditionedUNet3D  # noqa: E402
from train_unconditional_latent_diffusion import DiffusionSchedule  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_ids(path: Path) -> set[str]:
    return {row["subject_id"] for row in read_csv(path) if row.get("split") == "train" and row.get("subject_id")}


def load_payload(path: Path) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    payload = torch_load_compatible(path, map_location="cpu")
    if "anatomy_conditions" in payload:
        conditions = payload["anatomy_conditions"].float()
    else:
        conditions = torch.cat([payload["lesion_conditions"].float(), payload["foreground_conditions"].float()], dim=1)
    metadata = payload.get("metadata") or [{} for _ in range(int(conditions.shape[0]))]
    return conditions, metadata


@torch.no_grad()
def sample_loop(
    model: LesionAwareConditionedUNet3D,
    schedule: DiffusionSchedule,
    condition: torch.Tensor,
    latent_shape: tuple[int, int, int, int],
    device: torch.device,
) -> torch.Tensor:
    shape = (int(condition.shape[0]), *latent_shape)
    x = torch.randn(shape, device=device)
    condition = condition.to(device)
    for timestep in reversed(range(schedule.timesteps)):
        t = torch.full((shape[0],), timestep, device=device, dtype=torch.long)
        predicted_noise = model(x, t, condition)
        beta_t = schedule.betas[timestep]
        alpha_t = schedule.alphas[timestep]
        alpha_bar_t = schedule.alpha_bar[timestep]
        mean = (1.0 / torch.sqrt(alpha_t)) * (x - beta_t / torch.sqrt(1.0 - alpha_bar_t) * predicted_noise)
        if timestep > 0:
            x = mean + torch.sqrt(schedule.posterior_variance[timestep]) * torch.randn_like(x)
        else:
            x = mean
    return x


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    split_subjects = parse_ids(args.subject_split)
    checkpoint = torch_load_compatible(args.diffusion_checkpoint, map_location=device)
    conditions, metadata = load_payload(args.conditioned_latent_path)
    index_by_subject = {str(row.get("subject_id", "")): index for index, row in enumerate(metadata)}
    selected = sorted(split_subjects & set(index_by_subject), key=lambda value: value)
    if not selected:
        raise RuntimeError("No train subjects in subject_split.csv matched conditioned-latent metadata.")

    model_config = checkpoint["model_config"]
    schedule_config = checkpoint["schedule_config"]
    latent_shape = tuple(int(value) for value in checkpoint["latent_shape"])
    if tuple(conditions.shape[1:]) != tuple(int(value) for value in checkpoint["condition_shape"]):
        raise RuntimeError(
            f"Condition shape {tuple(conditions.shape[1:])} does not match checkpoint {tuple(checkpoint['condition_shape'])}."
        )
    model = LesionAwareConditionedUNet3D(
        latent_channels=int(model_config["latent_channels"]),
        condition_channels=int(model_config.get("condition_channels", conditions.shape[1])),
        model_channels=int(model_config["model_channels"]),
        time_dim=int(model_config["time_dim"]),
        lesion_condition_scale=float(model_config.get("lesion_condition_scale", 2.0)),
        foreground_condition_scale=float(model_config.get("foreground_condition_scale", 0.5)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    schedule = DiffusionSchedule(
        int(schedule_config["timesteps"]),
        float(schedule_config["beta_start"]),
        float(schedule_config["beta_end"]),
        device,
    )
    vae = load_vae(args.vae_checkpoint, device)
    latent_mean = checkpoint["latent_mean"].to(device)
    latent_std = checkpoint["latent_std"].to(device)

    output_dir = args.output_dir
    image_dir = output_dir / "generated_mri"
    image_dir.mkdir(parents=True, exist_ok=True)
    condition_metadata: list[dict[str, Any]] = []
    condition_rows: list[torch.Tensor] = []
    for subject_id in selected:
        source = dict(metadata[index_by_subject[subject_id]])
        for repeat in range(args.samples_per_subject):
            condition_rows.append(conditions[index_by_subject[subject_id]].clone())
            condition_metadata.append(
                {
                    **source,
                    "subject_id": subject_id,
                    "condition_index": index_by_subject[subject_id],
                    "repeat_index": repeat,
                    "condition_mode": "full",
                    "source_split": "train",
                    "source_type": "step13",
                    "generator_scope": "step12_global_checkpoint_train_split_condition",
                }
            )
    condition_batch = torch.stack(condition_rows).float()
    sample_index = 0
    qc_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(condition_metadata), args.batch_size):
            end = min(start + args.batch_size, len(condition_metadata))
            normalized_latents = sample_loop(model, schedule, condition_batch[start:end], latent_shape, device)
            latents = normalized_latents * latent_std + latent_mean
            decoded = vae.decode(latents).cpu()
            for local_index in range(decoded.shape[0]):
                array = decoded[local_index, 0].float().numpy()
                finite = np.isfinite(array)
                finite_values = array[finite]
                p01 = float(np.percentile(finite_values, 1)) if finite_values.size else math.nan
                p99 = float(np.percentile(finite_values, 99)) if finite_values.size else math.nan
                standard_deviation = float(np.std(finite_values)) if finite_values.size else math.nan
                dynamic_range = p99 - p01
                qc_pass = bool(
                    finite_values.size == array.size
                    and standard_deviation >= args.minimum_std
                    and dynamic_range >= args.minimum_dynamic_range
                )
                write_nifti_float32(image_dir / f"sample_{sample_index:05d}.nii.gz", array)
                qc_rows.append(
                    {
                        "sample_index": sample_index,
                        "subject_id": condition_metadata[sample_index]["subject_id"],
                        "repeat_index": condition_metadata[sample_index]["repeat_index"],
                        "shape": "x".join(str(value) for value in array.shape),
                        "finite_ratio": float(finite.mean()),
                        "std": standard_deviation,
                        "p01": p01,
                        "p99": p99,
                        "dynamic_range_p01_p99": dynamic_range,
                        "qc_pass": int(qc_pass),
                    }
                )
                sample_index += 1

    write_csv(output_dir / "generated_qc.csv", qc_rows)

    write_json(
        output_dir / "sampling_config.json",
        {
            "diffusion_checkpoint": str(args.diffusion_checkpoint),
            "vae_checkpoint": str(args.vae_checkpoint),
            "conditioned_latent_path": str(args.conditioned_latent_path),
            "subject_split": str(args.subject_split),
            "source_split": "train",
            "samples_per_subject": args.samples_per_subject,
            "num_samples": len(condition_metadata),
            "qc_pass_count": sum(int(row["qc_pass"]) for row in qc_rows),
            "qc_fail_count": sum(not int(row["qc_pass"]) for row in qc_rows),
            "minimum_std": args.minimum_std,
            "minimum_dynamic_range": args.minimum_dynamic_range,
            "latent_shape": latent_shape,
            "condition_shape": list(condition_batch.shape[1:]),
            "condition_channel_names": checkpoint.get("condition_channel_names", ["lesion", "foreground"]),
            "condition_metadata": condition_metadata,
            "seed": args.seed,
            "generator_scope": "step12_global_checkpoint_train_split_condition",
        },
    )
    print(f"[done] Step18 synthetic samples: {len(condition_metadata)} at {output_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Generate Step18 synthetic MRI from train-split full conditions.")
    result.add_argument("--subject-split", type=Path, required=True)
    result.add_argument("--conditioned-latent-path", type=Path, default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt"))
    result.add_argument("--diffusion-checkpoint", type=Path, default=Path("code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt"))
    result.add_argument("--vae-checkpoint", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--samples-per-subject", type=int, default=1)
    result.add_argument("--batch-size", type=int, default=2)
    result.add_argument("--minimum-std", type=float, default=0.01)
    result.add_argument("--minimum-dynamic-range", type=float, default=0.10)
    result.add_argument("--seed", type=int, default=20260718)
    result.add_argument("--device", type=str, default="cuda")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
