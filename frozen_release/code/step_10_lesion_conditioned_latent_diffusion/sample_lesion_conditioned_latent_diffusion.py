#!/usr/bin/env python
"""Sample lesion-conditioned latent diffusion and decode samples with the frozen VAE."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

STEP8_DIR = Path(__file__).resolve().parents[1] / "step_8_3d_vae"
STEP9_DIR = Path(__file__).resolve().parents[1] / "step_9_latent_diffusion"
sys.path.insert(0, str(STEP8_DIR))
sys.path.insert(0, str(STEP9_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_lesion_condition_dataset import downsample_mask  # noqa: E402
from train_3d_vae import VAE3D, center_crop_or_pad, read_nifti, write_nifti_float32  # noqa: E402
from train_lesion_conditioned_latent_diffusion import LesionConditionedUNet3D  # noqa: E402
from train_unconditional_latent_diffusion import DiffusionSchedule  # noqa: E402


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def sanitize_local_name(text: str) -> str:
    chars = []
    for char in text:
        if char.isalnum() or char in {"_", "-"}:
            chars.append(char)
        elif char in {",", ".", "/", "\\", " "}:
            chars.append("_")
    return "".join(chars).strip("_") or "run"


def timestamped_run_name(base_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{sanitize_local_name(base_name)}_{timestamp}"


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
        raise FileNotFoundError(f"No latest run file exists: {latest_path}")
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


def load_vae(vae_checkpoint: Path, device: torch.device) -> VAE3D:
    checkpoint = torch_load_compatible(vae_checkpoint, map_location=device)
    config = checkpoint["config"]
    target_shape = tuple(config["target_shape"])
    model = VAE3D(target_shape, int(config["base_channels"]), int(config["latent_channels"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def parse_indices(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def condition_from_dataset(args: argparse.Namespace, checkpoint: dict[str, Any]) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    payload = torch_load_compatible(args.conditioned_latent_path, map_location="cpu")
    conditions = payload["lesion_conditions"].float()
    metadata = payload.get("metadata") or [{} for _ in range(int(conditions.shape[0]))]
    if args.condition_indices:
        indices = parse_indices(args.condition_indices)
    else:
        indices = list(range(min(args.num_samples, int(conditions.shape[0]))))
    if not indices:
        raise ValueError("No condition indices were selected.")
    selected = []
    selected_metadata = []
    for index in indices:
        if index < 0 or index >= int(conditions.shape[0]):
            raise IndexError(f"Condition index {index} is outside dataset size {conditions.shape[0]}.")
        selected.append(conditions[index])
        row = dict(metadata[index]) if index < len(metadata) else {}
        row["condition_index"] = index
        selected_metadata.append(row)
    condition = torch.stack(selected, dim=0)
    if int(condition.shape[0]) == 1 and args.num_samples > 1:
        condition = condition.repeat(args.num_samples, 1, 1, 1, 1)
        selected_metadata = selected_metadata * args.num_samples
    elif int(condition.shape[0]) != args.num_samples:
        args.num_samples = int(condition.shape[0])
    return condition, selected_metadata


def condition_from_mask(args: argparse.Namespace, checkpoint: dict[str, Any]) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    latent_shape = tuple(int(x) for x in checkpoint["latent_shape"])
    latent_spatial_shape = latent_shape[1:]
    vae_config = checkpoint.get("vae_config", {})
    target_shape = tuple(int(x) for x in vae_config.get("target_shape", args.target_shape))
    mask = read_nifti(args.condition_mask).data
    mask = center_crop_or_pad((mask > 0).astype("float32"), target_shape)
    condition = downsample_mask(mask, latent_spatial_shape)[None].repeat(args.num_samples, 1, 1, 1, 1)
    metadata = [{"condition_mask": str(args.condition_mask).replace("\\", "/")} for _ in range(args.num_samples)]
    return condition, metadata


def build_condition(args: argparse.Namespace, checkpoint: dict[str, Any]) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    if args.zero_condition:
        condition_shape = tuple(int(x) for x in checkpoint["condition_shape"])
        return torch.zeros((args.num_samples, *condition_shape), dtype=torch.float32), [{"condition": "zero"}] * args.num_samples
    if args.condition_mask:
        return condition_from_mask(args, checkpoint)
    return condition_from_dataset(args, checkpoint)


@torch.no_grad()
def p_sample_loop(
    model: LesionConditionedUNet3D,
    schedule: DiffusionSchedule,
    condition: torch.Tensor,
    latent_shape: tuple[int, int, int, int],
    device: torch.device,
) -> torch.Tensor:
    shape = (int(condition.shape[0]), *latent_shape)
    x = torch.randn(shape, device=device)
    condition = condition.to(device)
    for t_index in reversed(range(schedule.timesteps)):
        t = torch.full((shape[0],), t_index, device=device, dtype=torch.long)
        pred_noise = model(x, t, condition)
        beta_t = schedule.betas[t_index]
        alpha_t = schedule.alphas[t_index]
        alpha_bar_t = schedule.alpha_bar[t_index]
        mean = (1.0 / torch.sqrt(alpha_t)) * (x - beta_t / torch.sqrt(1.0 - alpha_bar_t) * pred_noise)
        if t_index > 0:
            x = mean + torch.sqrt(schedule.posterior_variance[t_index]) * torch.randn_like(x)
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
    latent_shape = tuple(int(x) for x in checkpoint["latent_shape"])
    condition, condition_metadata = build_condition(args, checkpoint)

    model = LesionConditionedUNet3D(
        latent_channels=int(model_config["latent_channels"]),
        condition_channels=int(model_config.get("condition_channels", condition.shape[1])),
        model_channels=int(model_config["model_channels"]),
        time_dim=int(model_config["time_dim"]),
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
    normalized_latents = p_sample_loop(model, schedule, condition, latent_shape, device)
    latents = normalized_latents * latent_std + latent_mean

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": latents.cpu(),
            "normalized_latents": normalized_latents.cpu(),
            "lesion_conditions": condition.cpu(),
            "condition_metadata": condition_metadata,
        },
        output_dir / "sampled_latents.pt",
    )
    with torch.no_grad():
        decoded = vae.decode(latents).cpu()
    for i in range(decoded.shape[0]):
        write_nifti_float32(output_dir / "generated_mri" / f"sample_{i:03d}.nii.gz", decoded[i, 0].numpy())
    write_json(
        output_dir / "sampling_config.json",
        {
            "diffusion_checkpoint": diffusion_checkpoint,
            "vae_checkpoint": args.vae_checkpoint,
            "conditioned_latent_path": args.conditioned_latent_path,
            "condition_indices": args.condition_indices,
            "condition_mask": args.condition_mask,
            "zero_condition": args.zero_condition,
            "num_samples": int(decoded.shape[0]),
            "latent_shape": latent_shape,
            "condition_shape": list(condition.shape[1:]),
            "condition_metadata": condition_metadata,
        },
    )
    print(f"[done] generated {decoded.shape[0]} lesion-conditioned samples at {output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample lesion-mask-conditioned latent diffusion.")
    parser.add_argument("--diffusion-checkpoint", type=Path, default=None)
    parser.add_argument("--diffusion-output-dir", type=Path, default=Path("code/step_10_lesion_conditioned_latent_diffusion/outputs"))
    parser.add_argument("--conditioned-latent-path", type=Path, default=Path("code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset/lesion_conditioned_latents.pt"))
    parser.add_argument("--condition-indices", type=str, default="")
    parser.add_argument("--condition-mask", type=Path, default=None)
    parser.add_argument("--zero-condition", action="store_true")
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sample-root", type=Path, default=Path("code/step_10_lesion_conditioned_latent_diffusion/samples"))
    parser.add_argument("--sample-name", type=str, default="")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--target-shape", type=int, nargs=3, default=(128, 128, 128))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    sample(args)


if __name__ == "__main__":
    main()
