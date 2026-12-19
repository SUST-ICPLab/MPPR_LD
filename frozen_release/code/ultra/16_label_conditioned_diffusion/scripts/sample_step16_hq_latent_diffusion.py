#!/usr/bin/env python
"""Sample Step 16 HQ-latent diffusion and decode with the Step 14B autoencoder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
STEP11_DIR = REPO_ROOT / "code" / "step_11_anatomy_conditioned_latent_diffusion"
STEP12_DIR = REPO_ROOT / "code" / "step_12_lesion_aware_latent_diffusion"
STEP14B_DIR = REPO_ROOT / "code" / "ultra" / "14b_high_quality_autoencoder" / "scripts"
for path in (STEP11_DIR, STEP12_DIR, STEP14B_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from sample_anatomy_conditioned_latent_diffusion import (  # noqa: E402
    build_condition,
    default_sample_output_dir,
    p_sample_loop,
    resolve_diffusion_checkpoint,
    torch_load_compatible,
    write_json,
)
from train_high_quality_autoencoder import VAE3D, write_nifti_float32  # noqa: E402
from train_lesion_aware_latent_diffusion import LesionAwareConditionedUNet3D  # noqa: E402
from train_unconditional_latent_diffusion import DiffusionSchedule  # noqa: E402


def load_step14b_autoencoder(checkpoint_path: Path, device: torch.device) -> VAE3D:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Step 14B autoencoder checkpoint not found: {checkpoint_path}")
    checkpoint = torch_load_compatible(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config", {})
    config = checkpoint.get("config", {})
    target_shape = tuple(model_config.get("target_shape") or config.get("target_shape"))
    if not target_shape:
        raise KeyError("Step 14B checkpoint does not contain target_shape in model_config/config.")
    base_channels = int(model_config.get("base_channels", config.get("base_channels", 24)))
    latent_channels = int(model_config.get("latent_channels", config.get("latent_channels", 8)))
    model = VAE3D(target_shape, base_channels, latent_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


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
    condition, condition_metadata = build_condition(args, checkpoint)
    output_dir = args.output_dir or default_sample_output_dir(args.sample_root, diffusion_checkpoint, args.sample_name, args.condition_mode)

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
    autoencoder = load_step14b_autoencoder(args.autoencoder_checkpoint, device)
    latent_mean = checkpoint["latent_mean"].to(device)
    latent_std = checkpoint["latent_std"].to(device)

    normalized_latents = p_sample_loop(model, schedule, condition, latent_shape, device)
    latents = normalized_latents * latent_std + latent_mean

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": latents.cpu(),
            "normalized_latents": normalized_latents.cpu(),
            "anatomy_conditions": condition.cpu(),
            "condition_metadata": condition_metadata,
            "condition_mode": args.condition_mode,
            "diffusion_checkpoint": str(diffusion_checkpoint).replace("\\", "/"),
            "autoencoder_checkpoint": str(args.autoencoder_checkpoint).replace("\\", "/"),
        },
        output_dir / "sampled_latents.pt",
    )
    with torch.no_grad():
        decoded = autoencoder.decode(latents).cpu()

    for i in range(decoded.shape[0]):
        write_nifti_float32(output_dir / "generated_mri" / f"sample_{i:03d}.nii.gz", decoded[i, 0].numpy())

    write_json(
        output_dir / "sampling_config.json",
        {
            "diffusion_checkpoint": str(diffusion_checkpoint).replace("\\", "/"),
            "autoencoder_checkpoint": str(args.autoencoder_checkpoint).replace("\\", "/"),
            "conditioned_latent_path": str(args.conditioned_latent_path).replace("\\", "/"),
            "condition_indices": args.condition_indices,
            "condition_mode": args.condition_mode,
            "zero_condition": args.zero_condition,
            "num_samples": int(decoded.shape[0]),
            "latent_shape": latent_shape,
            "condition_shape": list(condition.shape[1:]),
            "condition_channel_names": checkpoint.get("condition_channel_names", ["lesion", "foreground"]),
            "condition_metadata": condition_metadata,
            "seed": args.seed,
        },
    )
    print(f"[done] generated {decoded.shape[0]} Step 16 samples at {output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample Step 16 HQ-latent lesion-aware diffusion.")
    parser.add_argument("--diffusion-checkpoint", type=Path, default=None)
    parser.add_argument("--diffusion-output-dir", type=Path, default=Path("code/ultra/16_label_conditioned_diffusion/outputs"))
    parser.add_argument(
        "--conditioned-latent-path",
        type=Path,
        default=Path("code/ultra/16_label_conditioned_diffusion/conditioned_dataset/step16_conditioned_latents.pt"),
    )
    parser.add_argument("--condition-indices", type=str, default="")
    parser.add_argument("--condition-mode", type=str, choices=["full", "lesion_only", "foreground_only", "zero"], default="full")
    parser.add_argument("--zero-condition", action="store_true")
    parser.add_argument(
        "--autoencoder-checkpoint",
        type=Path,
        default=Path("code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24/checkpoints/best.pt"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sample-root", type=Path, default=Path("code/ultra/16_label_conditioned_diffusion/samples"))
    parser.add_argument("--sample-name", type=str, default="")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    sample(args)


if __name__ == "__main__":
    main()
