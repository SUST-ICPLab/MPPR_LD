#!/usr/bin/env python
"""Controlled counterfactual sampling with the Step 12 model.

The key design is paired stochasticity: variants inside the same counterfactual
group share initial diffusion noise and reverse-step noise. This makes paired
differences more attributable to the changed condition channel.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

STEP8_DIR = Path(__file__).resolve().parents[1] / "step_8_3d_vae"
STEP9_DIR = Path(__file__).resolve().parents[1] / "step_9_latent_diffusion"
STEP11_DIR = Path(__file__).resolve().parents[1] / "step_11_anatomy_conditioned_latent_diffusion"
STEP12_DIR = Path(__file__).resolve().parents[1] / "step_12_lesion_aware_latent_diffusion"
sys.path.insert(0, str(STEP8_DIR))
sys.path.insert(0, str(STEP9_DIR))
sys.path.insert(0, str(STEP11_DIR))
sys.path.insert(0, str(STEP12_DIR))

from sample_anatomy_conditioned_latent_diffusion import (  # noqa: E402
    load_vae,
    resolve_diffusion_checkpoint,
    torch_load_compatible,
    write_json,
)
from train_3d_vae import write_nifti_float32  # noqa: E402
from train_lesion_aware_latent_diffusion import LesionAwareConditionedUNet3D  # noqa: E402
from train_unconditional_latent_diffusion import DiffusionSchedule  # noqa: E402


def parse_indices(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def sanitize_local_name(text: str) -> str:
    chars = []
    for char in text:
        if char.isalnum() or char in {"_", "-"}:
            chars.append(char)
        elif char in {",", ".", "/", "\\", " "}:
            chars.append("_")
    return "".join(chars).strip("_") or "run"


def timestamped_run_name(base_name: str) -> str:
    return f"{sanitize_local_name(base_name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def default_output_dir(sample_root: Path, sample_name: str) -> Path:
    base_name = sample_name or "step13_counterfactual"
    return sample_root / timestamped_run_name(base_name)


def load_condition_payload(path: Path) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    payload = torch_load_compatible(path, map_location="cpu")
    if "anatomy_conditions" in payload:
        conditions = payload["anatomy_conditions"].float()
    else:
        conditions = torch.cat([payload["lesion_conditions"].float(), payload["foreground_conditions"].float()], dim=1)
    metadata = payload.get("metadata") or [{} for _ in range(int(conditions.shape[0]))]
    return conditions, metadata


def metadata_at(metadata: list[dict[str, Any]], index: int) -> dict[str, Any]:
    row = dict(metadata[index]) if index < len(metadata) else {}
    row["condition_index"] = index
    return row


def append_lesion_swap_groups(
    rows: list[torch.Tensor],
    sample_metadata: list[dict[str, Any]],
    pair_ids: list[str],
    conditions: torch.Tensor,
    metadata: list[dict[str, Any]],
    foreground_indices: list[int],
    lesion_indices: list[int],
    include_zero_lesion: bool,
    num_repeats: int,
) -> None:
    for foreground_index in foreground_indices:
        foreground = conditions[foreground_index, 1:2].clone()
        foreground_metadata = metadata_at(metadata, foreground_index)
        variants: list[tuple[str, int | None, torch.Tensor, dict[str, Any]]] = []
        for lesion_index in lesion_indices:
            lesion = conditions[lesion_index, 0:1].clone()
            variants.append((f"lesion_{lesion_index}", lesion_index, lesion, metadata_at(metadata, lesion_index)))
        if include_zero_lesion:
            variants.append(("zero_lesion", None, torch.zeros_like(foreground), {"condition": "zero_lesion"}))

        for repeat_index in range(num_repeats):
            pair_id = f"lesion_swap_fg{foreground_index}_repeat{repeat_index:02d}"
            for variant_name, lesion_index, lesion, lesion_metadata in variants:
                rows.append(torch.cat([lesion, foreground], dim=0))
                pair_ids.append(pair_id)
                sample_metadata.append(
                    {
                        "pair_id": pair_id,
                        "experiment": "same_foreground_different_lesion",
                        "repeat_index": repeat_index,
                        "variant_name": variant_name,
                        "foreground_index": foreground_index,
                        "lesion_index": lesion_index,
                        "foreground_metadata": foreground_metadata,
                        "lesion_metadata": lesion_metadata,
                        "condition_mode": "counterfactual_lesion_swap",
                    }
                )


def append_foreground_swap_groups(
    rows: list[torch.Tensor],
    sample_metadata: list[dict[str, Any]],
    pair_ids: list[str],
    conditions: torch.Tensor,
    metadata: list[dict[str, Any]],
    foreground_indices: list[int],
    lesion_indices: list[int],
    num_repeats: int,
) -> None:
    if len(foreground_indices) < 2:
        return
    for lesion_index in lesion_indices:
        lesion = conditions[lesion_index, 0:1].clone()
        lesion_metadata = metadata_at(metadata, lesion_index)
        variants = []
        for foreground_index in foreground_indices:
            foreground = conditions[foreground_index, 1:2].clone()
            variants.append((f"foreground_{foreground_index}", foreground_index, foreground, metadata_at(metadata, foreground_index)))
        for repeat_index in range(num_repeats):
            pair_id = f"foreground_swap_lesion{lesion_index}_repeat{repeat_index:02d}"
            for variant_name, foreground_index, foreground, foreground_metadata in variants:
                rows.append(torch.cat([lesion, foreground], dim=0))
                pair_ids.append(pair_id)
                sample_metadata.append(
                    {
                        "pair_id": pair_id,
                        "experiment": "same_lesion_different_foreground",
                        "repeat_index": repeat_index,
                        "variant_name": variant_name,
                        "foreground_index": foreground_index,
                        "lesion_index": lesion_index,
                        "foreground_metadata": foreground_metadata,
                        "lesion_metadata": lesion_metadata,
                        "condition_mode": "counterfactual_foreground_swap",
                    }
                )


def build_counterfactual_condition(args: argparse.Namespace, checkpoint: dict[str, Any]) -> tuple[torch.Tensor, list[dict[str, Any]], list[str]]:
    conditions, metadata = load_condition_payload(args.conditioned_latent_path)
    expected_shape = tuple(int(x) for x in checkpoint["condition_shape"])
    if tuple(conditions.shape[1:]) != expected_shape:
        raise RuntimeError(f"Condition shape {tuple(conditions.shape[1:])} != checkpoint condition shape {expected_shape}")
    if int(conditions.shape[1]) < 2:
        raise RuntimeError("Step 13 requires two condition channels: lesion and foreground.")

    foreground_indices = parse_indices(args.foreground_indices)
    lesion_indices = parse_indices(args.lesion_indices)
    if not foreground_indices:
        raise ValueError("No foreground indices selected.")
    if not lesion_indices and not args.include_zero_lesion:
        raise ValueError("No lesion variants selected.")

    rows = []
    sample_metadata = []
    pair_ids = []
    for foreground_index in foreground_indices:
        if foreground_index < 0 or foreground_index >= int(conditions.shape[0]):
            raise IndexError(f"Foreground index {foreground_index} is outside dataset size {conditions.shape[0]}.")
    for lesion_index in lesion_indices:
        if lesion_index < 0 or lesion_index >= int(conditions.shape[0]):
            raise IndexError(f"Lesion index {lesion_index} is outside dataset size {conditions.shape[0]}.")

    append_lesion_swap_groups(
        rows,
        sample_metadata,
        pair_ids,
        conditions,
        metadata,
        foreground_indices,
        lesion_indices,
        args.include_zero_lesion,
        args.num_repeats,
    )
    if args.include_foreground_swap_control:
        append_foreground_swap_groups(
            rows,
            sample_metadata,
            pair_ids,
            conditions,
            metadata,
            foreground_indices,
            lesion_indices,
            args.num_repeats,
        )

    condition = torch.stack(rows, dim=0).float()
    return condition, sample_metadata, pair_ids


@torch.no_grad()
def paired_p_sample_loop(
    model: LesionAwareConditionedUNet3D,
    schedule: DiffusionSchedule,
    condition: torch.Tensor,
    latent_shape: tuple[int, int, int, int],
    pair_ids: list[str],
    device: torch.device,
) -> torch.Tensor:
    unique_pair_ids = list(dict.fromkeys(pair_ids))
    pair_lookup = {pair_id: index for index, pair_id in enumerate(unique_pair_ids)}
    pair_index = torch.tensor([pair_lookup[pair_id] for pair_id in pair_ids], device=device, dtype=torch.long)
    pair_shape = (len(unique_pair_ids), *latent_shape)
    x = torch.randn(pair_shape, device=device)[pair_index].clone()
    condition = condition.to(device)
    for t_index in reversed(range(schedule.timesteps)):
        t = torch.full((x.shape[0],), t_index, device=device, dtype=torch.long)
        pred_noise = model(x, t, condition)
        beta_t = schedule.betas[t_index]
        alpha_t = schedule.alphas[t_index]
        alpha_bar_t = schedule.alpha_bar[t_index]
        mean = (1.0 / torch.sqrt(alpha_t)) * (x - beta_t / torch.sqrt(1.0 - alpha_bar_t) * pred_noise)
        if t_index > 0:
            paired_noise = torch.randn(pair_shape, device=device)[pair_index]
            x = mean + torch.sqrt(schedule.posterior_variance[t_index]) * paired_noise
        else:
            x = mean
    return x


def sample(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

    diffusion_checkpoint = resolve_diffusion_checkpoint(args)
    checkpoint = torch_load_compatible(diffusion_checkpoint, map_location=device)
    model_config = checkpoint["model_config"]
    schedule_config = checkpoint["schedule_config"]
    latent_shape = tuple(int(x) for x in checkpoint["latent_shape"])
    condition, condition_metadata, pair_ids = build_counterfactual_condition(args, checkpoint)
    output_dir = args.output_dir or default_output_dir(args.sample_root, args.sample_name)

    model = LesionAwareConditionedUNet3D(
        latent_channels=int(model_config["latent_channels"]),
        condition_channels=int(model_config.get("condition_channels", condition.shape[1])),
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

    normalized_latents = paired_p_sample_loop(model, schedule, condition, latent_shape, pair_ids, device)
    latents = normalized_latents * latent_std + latent_mean

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": latents.cpu(),
            "normalized_latents": normalized_latents.cpu(),
            "counterfactual_conditions": condition.cpu(),
            "condition_metadata": condition_metadata,
            "pair_ids": pair_ids,
            "condition_mode": "counterfactual_lesion_swap",
        },
        output_dir / "sampled_latents.pt",
    )

    image_dir = output_dir / "generated_mri"
    image_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for start in range(0, int(latents.shape[0]), args.decode_batch_size):
            end = min(start + args.decode_batch_size, int(latents.shape[0]))
            decoded = vae.decode(latents[start:end]).cpu()
            for local_index in range(decoded.shape[0]):
                index = start + local_index
                write_nifti_float32(image_dir / f"sample_{index:03d}.nii.gz", decoded[local_index, 0].numpy())

    write_json(
        output_dir / "sampling_config.json",
        {
            "diffusion_checkpoint": diffusion_checkpoint,
            "vae_checkpoint": args.vae_checkpoint,
            "conditioned_latent_path": args.conditioned_latent_path,
            "foreground_indices": args.foreground_indices,
            "lesion_indices": args.lesion_indices,
            "include_zero_lesion": args.include_zero_lesion,
            "include_foreground_swap_control": args.include_foreground_swap_control,
            "num_repeats": args.num_repeats,
            "num_samples": int(latents.shape[0]),
            "paired_stochasticity": "same_initial_noise_and_same_reverse_step_noise_within_pair_id",
            "latent_shape": latent_shape,
            "condition_shape": list(condition.shape[1:]),
            "condition_channel_names": checkpoint.get("condition_channel_names", ["lesion", "foreground"]),
            "condition_metadata": condition_metadata,
            "seed": args.seed,
        },
    )
    print(f"[done] Step 13 counterfactual samples: {output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample Step 13 controlled counterfactual pairs with the Step 12 model.")
    parser.add_argument("--diffusion-checkpoint", type=Path, default=None)
    parser.add_argument("--diffusion-output-dir", type=Path, default=Path("code/step_12_lesion_aware_latent_diffusion/outputs"))
    parser.add_argument(
        "--conditioned-latent-path",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt"),
    )
    parser.add_argument("--foreground-indices", type=str, default="0,3")
    parser.add_argument("--lesion-indices", type=str, default="0,3")
    parser.add_argument("--include-zero-lesion", action="store_true", default=True)
    parser.add_argument("--no-zero-lesion", dest="include_zero_lesion", action="store_false")
    parser.add_argument("--include-foreground-swap-control", action="store_true", default=True)
    parser.add_argument("--no-foreground-swap-control", dest="include_foreground_swap_control", action="store_false")
    parser.add_argument("--num-repeats", type=int, default=4)
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sample-root", type=Path, default=Path("code/step_13_counterfactual_sampling/samples"))
    parser.add_argument("--sample-name", type=str, default="step13_counterfactual")
    parser.add_argument("--decode-batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    sample(args)


if __name__ == "__main__":
    main()
