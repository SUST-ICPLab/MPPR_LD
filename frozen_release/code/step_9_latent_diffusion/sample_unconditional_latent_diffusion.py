#!/usr/bin/env python
"""Sample unconditional latent diffusion and decode samples with the frozen VAE."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch

STEP8_DIR = Path(__file__).resolve().parents[1] / "step_8_3d_vae"
sys.path.insert(0, str(STEP8_DIR))

from train_3d_vae import VAE3D, write_nifti_float32  # noqa: E402
from train_unconditional_latent_diffusion import DiffusionSchedule, LatentUNet3D, timestamped_run_name  # noqa: E402


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def torch_load_compatible(path: Path, map_location: torch.device | str) -> Any:
    import pathlib

    original_posix_path = pathlib.PosixPath
    original_windows_path = pathlib.WindowsPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)
    finally:
        pathlib.PosixPath = original_posix_path
        pathlib.WindowsPath = original_windows_path


def resolve_latest_run(output_dir: Path) -> Path:
    latest_path = output_dir / "latest_run.txt"
    if not latest_path.exists():
        raise FileNotFoundError(
            f"No diffusion checkpoint was provided and latest run file does not exist: {latest_path}"
        )
    run_text = latest_path.read_text(encoding="utf-8-sig").strip()
    if not run_text:
        raise RuntimeError(f"Latest run file is empty: {latest_path}")
    run_dir = Path(run_text)
    if not run_dir.is_absolute() and not run_dir.exists():
        run_dir = output_dir / run_dir
    return run_dir


def resolve_diffusion_checkpoint(args: argparse.Namespace) -> Path:
    if args.diffusion_checkpoint:
        checkpoint = args.diffusion_checkpoint
    else:
        checkpoint = resolve_latest_run(args.diffusion_output_dir) / "checkpoints" / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Diffusion checkpoint not found: {checkpoint}")
    return checkpoint


def default_sample_output_dir(sample_root: Path, diffusion_checkpoint: Path, sample_name: str) -> Path:
    run_dir = diffusion_checkpoint.parent.parent
    base_name = sample_name or f"{run_dir.name}_samples"
    return sample_root / timestamped_run_name(base_name)


def infer_latent_shape(checkpoint: dict[str, Any]) -> tuple[int, int, int, int]:
    if "latent_shape" in checkpoint:
        return tuple(int(x) for x in checkpoint["latent_shape"])
    model_config = checkpoint["model_config"]
    vae_config = checkpoint.get("vae_config", {})
    latent_channels = int(model_config["latent_channels"])
    target_shape = vae_config.get("target_shape")
    if target_shape:
        return (latent_channels, *(max(1, int(dim) // 8) for dim in target_shape))
    latent_mean = checkpoint["latent_mean"]
    if latent_mean.shape[2:] != (1, 1, 1):
        return tuple(int(x) for x in latent_mean.shape[1:])
    raise RuntimeError("Checkpoint does not contain latent_shape and it cannot be inferred safely.")


def load_vae(vae_checkpoint: Path, device: torch.device) -> VAE3D:
    checkpoint = torch_load_compatible(vae_checkpoint, map_location=device)
    config = checkpoint["config"]
    target_shape = tuple(config["target_shape"])
    model = VAE3D(target_shape, int(config["base_channels"]), int(config["latent_channels"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


@torch.no_grad()
def p_sample_loop(
    model: LatentUNet3D,
    schedule: DiffusionSchedule,
    shape: tuple[int, int, int, int, int],
    device: torch.device,
) -> torch.Tensor:
    x = torch.randn(shape, device=device)
    for t_index in reversed(range(schedule.timesteps)):
        t = torch.full((shape[0],), t_index, device=device, dtype=torch.long)
        pred_noise = model(x, t)
        beta_t = schedule.betas[t_index]
        alpha_t = schedule.alphas[t_index]
        alpha_bar_t = schedule.alpha_bar[t_index]
        mean = (1.0 / torch.sqrt(alpha_t)) * (x - beta_t / torch.sqrt(1.0 - alpha_bar_t) * pred_noise)
        if t_index > 0:
            noise = torch.randn_like(x)
            x = mean + torch.sqrt(schedule.posterior_variance[t_index]) * noise
        else:
            x = mean
    return x


def sample(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    diffusion_checkpoint = resolve_diffusion_checkpoint(args)
    output_dir = args.output_dir or default_sample_output_dir(args.sample_root, diffusion_checkpoint, args.sample_name)
    checkpoint = torch_load_compatible(diffusion_checkpoint, map_location=device)
    model_config = checkpoint["model_config"]
    schedule_config = checkpoint["schedule_config"]
    model = LatentUNet3D(
        int(model_config["latent_channels"]),
        int(model_config["model_channels"]),
        int(model_config["time_dim"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    vae = load_vae(args.vae_checkpoint, device)
    schedule = DiffusionSchedule(
        int(schedule_config["timesteps"]),
        float(schedule_config["beta_start"]),
        float(schedule_config["beta_end"]),
        device,
    )
    latent_mean = checkpoint["latent_mean"].to(device)
    latent_std = checkpoint["latent_std"].to(device)
    latent_shape = infer_latent_shape(checkpoint)
    normalized_latents = p_sample_loop(
        model,
        schedule,
        (args.num_samples, *latent_shape),
        device,
    )
    latents = normalized_latents * latent_std + latent_mean
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"latents": latents.cpu(), "normalized_latents": normalized_latents.cpu()}, output_dir / "sampled_latents.pt")
    with torch.no_grad():
        decoded = vae.decode(latents).cpu()
    for i in range(decoded.shape[0]):
        write_nifti_float32(output_dir / "generated_mri" / f"sample_{i:03d}.nii.gz", decoded[i, 0].numpy())
    write_json(
        output_dir / "sampling_config.json",
        {
            "diffusion_checkpoint": diffusion_checkpoint,
            "vae_checkpoint": args.vae_checkpoint,
            "num_samples": args.num_samples,
            "latent_shape": latent_shape,
        },
    )
    print(f"[done] generated {args.num_samples} samples at {output_dir}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample unconditional latent diffusion baseline.")
    parser.add_argument("--diffusion-checkpoint", type=Path, default=None)
    parser.add_argument("--diffusion-output-dir", type=Path, default=Path("code/step_9_latent_diffusion/outputs"))
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sample-root", type=Path, default=Path("code/step_9_latent_diffusion/samples"))
    parser.add_argument("--sample-name", type=str, default="")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    sample(args)


if __name__ == "__main__":
    main()
