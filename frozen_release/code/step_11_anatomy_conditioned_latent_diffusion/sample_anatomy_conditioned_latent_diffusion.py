#!/usr/bin/env python
"""Sample Step 11 lesion + foreground conditioned latent diffusion and decode MRI."""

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

from train_3d_vae import VAE3D, write_nifti_float32  # noqa: E402
from train_anatomy_conditioned_latent_diffusion import AnatomyConditionedUNet3D  # noqa: E402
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
    return f"{sanitize_local_name(base_name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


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
        raise FileNotFoundError(f"No latest_run.txt exists: {latest_path}")
    run_text = latest_path.read_text(encoding="utf-8-sig").strip()
    if not run_text:
        raise RuntimeError(f"latest_run.txt is empty: {latest_path}")
    run_dir = Path(run_text)
    if not run_dir.is_absolute() and not run_dir.exists():
        run_dir = output_dir / run_dir.name
    if not run_dir.exists():
        raise FileNotFoundError(f"Latest run directory not found: {run_dir}")
    return run_dir


def resolve_diffusion_checkpoint(args: argparse.Namespace) -> Path:
    if args.diffusion_checkpoint:
        checkpoint = args.diffusion_checkpoint
    else:
        checkpoint = resolve_latest_run(args.diffusion_output_dir) / "checkpoints" / "best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Diffusion checkpoint not found: {checkpoint}")
    return checkpoint


def resolve_vae_checkpoint(path: Path) -> Path:
    if path.exists():
        return path
    candidates = [
        Path("result/step8-success/checkpoints/best.pt"),
        Path("code/step_8_3d_vae/step8-500epo-bat2-output/checkpoints/best.pt"),
        Path("code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt"),
        Path("code/step_8_3d_vae/outputs/checkpoints/best.pt"),
        Path("result/code_outputs/8reports/checkpoints/best.pt"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = "\n".join(f"  - {candidate}" for candidate in [path, *candidates])
    raise FileNotFoundError(
        "VAE checkpoint not found. Sampling needs the frozen Step 8 VAE to decode latents into MRI.\n"
        f"Searched:\n{searched}\n"
        "Find it on the server with:\n"
        "  find . -path '*step_8*' -name 'best.pt' -print\n"
        "Then rerun with:\n"
        "  VAE_CHECKPOINT=/path/to/step8/best.pt bash code/step_11_anatomy_conditioned_latent_diffusion/run_sample_anatomy_conditioned_ldm.sh"
    )


def default_sample_output_dir(sample_root: Path, diffusion_checkpoint: Path, sample_name: str, condition_mode: str) -> Path:
    run_dir = diffusion_checkpoint.parent.parent
    base_name = sample_name or f"{run_dir.name}_{condition_mode}_samples"
    return sample_root / timestamped_run_name(base_name)


def parse_indices(text: str) -> list[int]:
    return [int(part.strip()) for part in text.split(",") if part.strip()]


def load_vae(vae_checkpoint: Path, device: torch.device) -> VAE3D:
    vae_checkpoint = resolve_vae_checkpoint(vae_checkpoint)
    checkpoint = torch_load_compatible(vae_checkpoint, map_location=device)
    config = checkpoint["config"]
    target_shape = tuple(config["target_shape"])
    model = VAE3D(target_shape, int(config["base_channels"]), int(config["latent_channels"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def load_dataset_conditions(args: argparse.Namespace, checkpoint: dict[str, Any]) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    payload = torch_load_compatible(args.conditioned_latent_path, map_location="cpu")
    if "anatomy_conditions" in payload:
        conditions = payload["anatomy_conditions"].float()
    else:
        conditions = torch.cat([payload["lesion_conditions"].float(), payload["foreground_conditions"].float()], dim=1)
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
        row = dict(metadata[index]) if index < len(metadata) else {}
        row["condition_index"] = index
        selected.append(conditions[index].clone())
        selected_metadata.append(row)

    condition = torch.stack(selected, dim=0)
    if int(condition.shape[0]) == 1 and args.num_samples > 1:
        condition = condition.repeat(args.num_samples, 1, 1, 1, 1)
        selected_metadata = selected_metadata * args.num_samples
    elif int(condition.shape[0]) != args.num_samples:
        args.num_samples = int(condition.shape[0])

    expected_shape = tuple(int(x) for x in checkpoint["condition_shape"])
    if tuple(condition.shape[1:]) != expected_shape:
        raise RuntimeError(f"Dataset condition shape {tuple(condition.shape[1:])} != checkpoint condition shape {expected_shape}")
    return condition, selected_metadata


def apply_condition_mode(condition: torch.Tensor, metadata: list[dict[str, Any]], mode: str) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    condition = condition.clone()
    if mode == "full":
        pass
    elif mode == "lesion_only":
        condition[:, 1:] = 0.0
    elif mode == "foreground_only":
        condition[:, 0:1] = 0.0
    elif mode == "zero":
        condition.zero_()
    else:
        raise ValueError(f"Unknown condition mode: {mode}")
    for row in metadata:
        row["condition_mode"] = mode
    return condition, metadata


def build_condition(args: argparse.Namespace, checkpoint: dict[str, Any]) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    condition_shape = tuple(int(x) for x in checkpoint["condition_shape"])
    if args.zero_condition:
        args.condition_mode = "zero"
    if args.condition_mode == "zero":
        condition = torch.zeros((args.num_samples, *condition_shape), dtype=torch.float32)
        return condition, [{"condition": "zero", "condition_mode": "zero"} for _ in range(args.num_samples)]
    condition, metadata = load_dataset_conditions(args, checkpoint)
    return apply_condition_mode(condition, metadata, args.condition_mode)


@torch.no_grad()
def p_sample_loop(
    model: AnatomyConditionedUNet3D,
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
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

    diffusion_checkpoint = resolve_diffusion_checkpoint(args)
    args.vae_checkpoint = resolve_vae_checkpoint(args.vae_checkpoint)
    checkpoint = torch_load_compatible(diffusion_checkpoint, map_location=device)
    model_config = checkpoint["model_config"]
    schedule_config = checkpoint["schedule_config"]
    latent_shape = tuple(int(x) for x in checkpoint["latent_shape"])
    condition, condition_metadata = build_condition(args, checkpoint)
    output_dir = args.output_dir or default_sample_output_dir(
        args.sample_root,
        diffusion_checkpoint,
        args.sample_name,
        args.condition_mode,
    )

    model = AnatomyConditionedUNet3D(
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
            "anatomy_conditions": condition.cpu(),
            "condition_metadata": condition_metadata,
            "condition_mode": args.condition_mode,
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
    print(f"[done] generated {decoded.shape[0]} Step 11 samples at {output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample Step 11 lesion + foreground conditioned latent diffusion.")
    parser.add_argument("--diffusion-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--diffusion-output-dir",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/outputs"),
    )
    parser.add_argument(
        "--conditioned-latent-path",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt"),
    )
    parser.add_argument("--condition-indices", type=str, default="")
    parser.add_argument(
        "--condition-mode",
        type=str,
        choices=["full", "lesion_only", "foreground_only", "zero"],
        default="full",
        help="full uses lesion+foreground; zero ignores both channels; lesion_only/foreground_only are ablations.",
    )
    parser.add_argument("--zero-condition", action="store_true", help="Alias for --condition-mode zero.")
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sample-root", type=Path, default=Path("code/step_11_anatomy_conditioned_latent_diffusion/samples"))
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
