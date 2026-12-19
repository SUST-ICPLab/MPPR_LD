#!/usr/bin/env python
"""Evaluate a Step 14C autoencoder on the fixed Step18 test subjects.

All reconstructions use the posterior mean (mu). This removes sampling noise
from the paired low-resolution versus high-resolution comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_highres_autoencoder import (  # noqa: E402
    Dataset3D,
    HighResAutoencoder,
    load_cases,
    write_nifti_float32,
)


def torch_load_compatible(path: Path, map_location: torch.device | str) -> Any:
    """Load checkpoints written on Linux or Windows with supported PyTorch versions."""
    import pathlib

    original_posix, original_windows = pathlib.PosixPath, pathlib.WindowsPath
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
        pathlib.PosixPath, pathlib.WindowsPath = original_posix, original_windows


def sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("Refusing to write an empty metrics table.")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def masked_mae(diff: np.ndarray, mask: np.ndarray) -> float:
    return float(np.mean(np.abs(diff[mask]))) if bool(mask.any()) else math.nan


def gradient_arrays(array: np.ndarray) -> list[np.ndarray]:
    value = np.asarray(array, dtype=np.float32)
    return [np.diff(value, axis=axis) for axis in range(3)]


def gradient_energy(array: np.ndarray) -> float:
    return float(np.mean([np.mean(np.abs(item)) for item in gradient_arrays(array)]))


def gradient_mae(real: np.ndarray, recon: np.ndarray) -> float:
    return float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(gradient_arrays(real), gradient_arrays(recon))]))


def high_frequency(array: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(array, dtype=np.float32))[None, None]
    with torch.no_grad():
        blurred = F.avg_pool3d(tensor, kernel_size=3, stride=1, padding=1)
    return (tensor - blurred)[0, 0].numpy()


def local_ssim_3d(real: np.ndarray, recon: np.ndarray, window: int = 7, stride: int = 2) -> float:
    """Uniform-window 3D SSIM, sampled every `stride` voxels."""
    x = torch.from_numpy(np.asarray(real, dtype=np.float32))[None, None]
    y = torch.from_numpy(np.asarray(recon, dtype=np.float32))[None, None]
    with torch.no_grad():
        mu_x = F.avg_pool3d(x, window, stride=stride)
        mu_y = F.avg_pool3d(y, window, stride=stride)
        var_x = F.avg_pool3d(x * x, window, stride=stride) - mu_x.square()
        var_y = F.avg_pool3d(y * y, window, stride=stride) - mu_y.square()
        cov_xy = F.avg_pool3d(x * y, window, stride=stride) - mu_x * mu_y
        c1, c2 = (0.01 * 2.0) ** 2, (0.03 * 2.0) ** 2
        numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
        denominator = (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)
        value = numerator / denominator.clamp_min(1e-12)
    return float(value.mean())


def lesion_boundary(mask: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(mask, dtype=np.float32))[None, None]
    with torch.no_grad():
        dilated = F.max_pool3d(tensor, 3, 1, 1)
        eroded = 1.0 - F.max_pool3d(1.0 - tensor, 3, 1, 1)
    return ((dilated - eroded)[0, 0].numpy() > 0.5)


def lesion_contrast(array: np.ndarray, lesion: np.ndarray) -> tuple[float, int]:
    lesion_tensor = torch.from_numpy(np.asarray(lesion, dtype=np.float32))[None, None]
    with torch.no_grad():
        shell = (F.max_pool3d(lesion_tensor, 7, 1, 3) - lesion_tensor).clamp(0.0, 1.0)
    lesion_mask = lesion_tensor[0, 0].numpy() > 0.5
    shell_mask = shell[0, 0].numpy() > 0.5
    if not lesion_mask.any() or not shell_mask.any():
        return math.nan, int(shell_mask.sum())
    return float(np.mean(array[lesion_mask]) - np.mean(array[shell_mask])), int(shell_mask.sum())


def case_metrics(real: np.ndarray, recon: np.ndarray, lesion: np.ndarray, foreground: np.ndarray) -> dict[str, Any]:
    diff = recon - real
    lesion_mask = lesion > 0.5
    foreground_mask = foreground > 0.5
    nonlesion_mask = foreground_mask & ~lesion_mask
    boundary_mask = lesion_boundary(lesion_mask)
    real_gradient = gradient_energy(real)
    recon_gradient = gradient_energy(recon)
    real_contrast, shell_voxels = lesion_contrast(real, lesion_mask)
    recon_contrast, _ = lesion_contrast(recon, lesion_mask)
    contrast_ratio = abs(recon_contrast) / abs(real_contrast) if abs(real_contrast) > 1e-8 else math.nan
    mse = float(np.mean(np.square(diff)))
    high_real, high_recon = high_frequency(real), high_frequency(recon)
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": math.sqrt(mse),
        "ssim3d_local": local_ssim_3d(real, recon),
        "gradient_mae": gradient_mae(real, recon),
        "high_frequency_mae": float(np.mean(np.abs(high_recon - high_real))),
        "real_gradient_energy": real_gradient,
        "recon_gradient_energy": recon_gradient,
        "recon_gradient_energy_ratio": recon_gradient / real_gradient if real_gradient > 1e-8 else math.nan,
        "gradient_energy_ratio_error": abs(recon_gradient / real_gradient - 1.0) if real_gradient > 1e-8 else math.nan,
        "lesion_voxels": int(lesion_mask.sum()),
        "lesion_shell_voxels": shell_voxels,
        "lesion_mae": masked_mae(diff, lesion_mask),
        "lesion_boundary_mae": masked_mae(diff, boundary_mask),
        "nonlesion_foreground_mae": masked_mae(diff, nonlesion_mask),
        "real_lesion_shell_contrast": real_contrast,
        "recon_lesion_shell_contrast": recon_contrast,
        "lesion_contrast_preservation_ratio": contrast_ratio,
        "lesion_contrast_ratio_error": abs(contrast_ratio - 1.0) if math.isfinite(contrast_ratio) else math.nan,
        "lesion_contrast_sign_preserved": int(real_contrast * recon_contrast > 0.0),
    }


def numeric_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"case_count": len(rows)}
    for key in rows[0]:
        values: list[float] = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, bool) or value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                values.append(number)
        if values:
            array = np.asarray(values, dtype=np.float64)
            result[key] = {
                "n": int(array.size),
                "mean": float(array.mean()),
                "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
                "median": float(np.median(array)),
                "min": float(array.min()),
                "max": float(array.max()),
            }
    return result


def save_montage(samples: list[dict[str, Any]], path: Path, panel_size: int) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("[warning] Pillow is unavailable; montage was not written.", flush=True)
        return

    def grayscale(array: np.ndarray) -> Any:
        scaled = np.clip((array + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return Image.fromarray(np.flipud(np.rot90(scaled)), mode="L").convert("RGB")

    def error_image(array: np.ndarray) -> Any:
        magnitude = np.abs(array)
        scale = max(float(np.percentile(magnitude, 99)), 1e-8)
        value = np.clip(magnitude / scale, 0.0, 1.0)
        rgb = np.stack([255 * value, 120 * np.sqrt(value), 25 * (1.0 - value)], axis=-1).astype(np.uint8)
        return Image.fromarray(np.flipud(np.rot90(rgb)), mode="RGB")

    rows = []
    for sample in samples:
        lesion_locations = np.argwhere(sample["lesion"] > 0.5)
        z = int(np.median(lesion_locations[:, 2])) if lesion_locations.size else sample["real"].shape[2] // 2
        panels = [
            (grayscale(sample["real"][:, :, z]), f"real {sample['subject_id']}"),
            (grayscale(sample["recon"][:, :, z]), "mu reconstruction"),
            (error_image(sample["recon"][:, :, z] - sample["real"][:, :, z]), "absolute error"),
        ]
        row = Image.new("RGB", (panel_size * len(panels), panel_size + 22), "white")
        draw = ImageDraw.Draw(row)
        for index, (panel, label) in enumerate(panels):
            row.paste(panel.resize((panel_size, panel_size), Image.Resampling.BILINEAR), (index * panel_size, 22))
            draw.text((index * panel_size + 4, 4), label, fill="black")
        rows.append(row)
    montage = Image.new("RGB", (rows[0].width, sum(row.height for row in rows)), "white")
    y = 0
    for row in rows:
        montage.paste(row, (0, y))
        y += row.height
    path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(path)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    metrics = summary["metrics"]
    lines = [
        "# Autoencoder Reconstruction Evaluation",
        "",
        f"- Checkpoint: `{summary['checkpoint']}`",
        f"- Split: fixed Step18 `{summary['split']}` ({len(rows)} cases)",
        "- Decode source: deterministic posterior mean (`mu`)",
        f"- Latent shape: `{summary['model']['latent_shape']}`",
        "",
        "## Primary metrics",
        "",
        "| metric | mean | SD |",
        "|---|---:|---:|",
    ]
    for key in (
        "mae", "rmse", "ssim3d_local", "gradient_mae", "high_frequency_mae",
        "recon_gradient_energy_ratio", "gradient_energy_ratio_error", "lesion_mae",
        "lesion_boundary_mae", "lesion_contrast_preservation_ratio",
        "lesion_contrast_ratio_error", "nonlesion_foreground_mae",
    ):
        item = metrics.get(key)
        if item:
            lines.append(f"| {key} | {item['mean']:.6f} | {item['std']:.6f} |")
    lines.extend([
        "", "## Per-case metrics", "",
        "| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['subject_id']} | {row['mae']:.4f} | {row['ssim3d_local']:.4f} | "
            f"{row['recon_gradient_energy_ratio']:.4f} | {row['lesion_boundary_mae']:.4f} | "
            f"{row['lesion_contrast_preservation_ratio']:.4f} |"
        )
    lines.extend([
        "", "## Interpretation", "",
        "A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    checkpoint = torch_load_compatible(args.checkpoint, device)
    model_config = checkpoint.get("model_config", {})
    required = {"input_shape", "base_channels", "latent_channels", "spatial_downsample"}
    missing = sorted(required - set(model_config))
    if missing:
        raise RuntimeError(f"Checkpoint lacks required autoencoder model_config fields: {missing}")
    input_shape = tuple(int(value) for value in model_config["input_shape"])
    model = HighResAutoencoder(
        input_shape,
        int(model_config["base_channels"]),
        int(model_config["latent_channels"]),
        int(model_config["spatial_downsample"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    percentile_low = float(checkpoint.get("config", {}).get("percentile_low", args.percentile_low))
    percentile_high = float(checkpoint.get("config", {}).get("percentile_high", args.percentile_high))
    cases = load_cases(args.data_root, args.metadata, args.split_manifest)
    split_counts = {split: sum(case.split == split for case in cases) for split in ("train", "val", "test")}
    if split_counts != {"train": 56, "val": 10, "test": 16} and not args.allow_nonstandard_split:
        raise RuntimeError(f"The fixed autoencoder ablation requires Step18 split counts {{'train': 56, 'val': 10, 'test': 16}}; got {split_counts}.")
    selected = [case for case in cases if case.split == args.split]
    if args.max_cases > 0:
        selected = selected[: args.max_cases]
    if not selected:
        raise RuntimeError(f"No cases found for split={args.split}")
    expected_subjects = checkpoint.get("config", {}).get("subjects", {}).get(args.split)
    if expected_subjects and set(expected_subjects) != {case.subject_id for case in selected} and args.max_cases == 0:
        raise RuntimeError("Evaluation split differs from the subjects recorded in the checkpoint.")

    output_dir = args.output_root / args.run_name
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Evaluation exists: {output_dir}. Use --overwrite or another --run-name.")
    output_dir.mkdir(parents=True, exist_ok=True)
    recon_dir = output_dir / "reconstructions"
    loader = DataLoader(
        Dataset3D(selected, input_shape, percentile_low, percentile_high),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    rows: list[dict[str, Any]] = []
    montage_samples: list[dict[str, Any]] = []
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(device, dtype=torch.float32, non_blocking=True)
            recon, _, _ = model.reconstruct(image)
            for index in range(image.shape[0]):
                real_np = image[index, 0].cpu().numpy()
                recon_np = recon[index, 0].float().cpu().numpy()
                lesion_np = batch["lesion"][index, 0].numpy()
                foreground_np = batch["foreground"][index, 0].numpy()
                subject_id = str(batch["subject_id"][index])
                spacing_value = batch["spacing"][index].tolist()
                spacing = tuple(float(value) for value in spacing_value)
                rows.append({
                    "subject_id": subject_id,
                    "dataset": selected[len(rows)].dataset,
                    "split": args.split,
                    "decode_source": "mu",
                    **case_metrics(real_np, recon_np, lesion_np, foreground_np),
                })
                if args.save_reconstructions:
                    write_nifti_float32(recon_dir / f"{subject_id}_reconstruction.nii.gz", recon_np, spacing)
                if len(montage_samples) < args.max_montage_cases:
                    montage_samples.append({"subject_id": subject_id, "real": real_np, "recon": recon_np, "lesion": lesion_np})
            print(f"[eval] completed={len(rows)}/{len(selected)}", flush=True)

    latent_shape = [int(model_config["latent_channels"]), *[size // int(model_config["spatial_downsample"]) for size in input_shape]]
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split_manifest": args.split_manifest,
        "split": args.split,
        "subjects": [row["subject_id"] for row in rows],
        "decode_source": "mu",
        "normalization": {"percentile_low": percentile_low, "percentile_high": percentile_high, "output_range": [-1, 1]},
        "model": {**model_config, "latent_shape": latent_shape},
        "metrics": numeric_summary(rows),
    }
    write_csv(output_dir / "reconstruction_metrics.csv", rows)
    write_json(output_dir / "evaluation_summary.json", summary)
    write_report(output_dir / "evaluation_report.md", sanitize(summary), rows)
    save_montage(montage_samples, output_dir / "real_vs_reconstruction.png", args.panel_size)
    print(f"[done] autoencoder evaluation: {output_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Evaluate a spatial-latent autoencoder on a fixed Step18 split.")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--run-name", required=True)
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument("--metadata", type=Path, default=REPO_ROOT / "data-new/BONBID_HIE/metadata.csv")
    result.add_argument("--split-manifest", type=Path, required=True)
    result.add_argument("--split", choices=("train", "val", "test"), default="test")
    result.add_argument("--output-root", type=Path, default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/evaluation")
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--percentile-low", type=float, default=1.0)
    result.add_argument("--percentile-high", type=float, default=99.0)
    result.add_argument("--max-cases", type=int, default=0)
    result.add_argument("--save-reconstructions", action="store_true")
    result.add_argument("--max-montage-cases", type=int, default=8)
    result.add_argument("--panel-size", type=int, default=160)
    result.add_argument("--overwrite", action="store_true")
    result.add_argument("--allow-nonstandard-split", action="store_true")
    return result


if __name__ == "__main__":
    evaluate(parser().parse_args())
