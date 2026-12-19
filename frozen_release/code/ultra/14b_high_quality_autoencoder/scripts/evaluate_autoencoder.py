#!/usr/bin/env python
"""Evaluate Step 14B high-quality autoencoder reconstruction quality.

The evaluator reloads a Step 14B checkpoint, reconstructs a deterministic split
with z=mu by default, and writes metrics plus a compact visual montage. It is
intended to decide whether the upgraded autoencoder actually improves lesion
detail, boundaries, and high-frequency structure before Step 16 diffusion.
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
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[4]
STEP14B_DIR = REPO_ROOT / "code" / "ultra" / "14b_high_quality_autoencoder" / "scripts"
if str(STEP14B_DIR) not in sys.path:
    sys.path.insert(0, str(STEP14B_DIR))

from train_high_quality_autoencoder import (  # noqa: E402
    HQAutoencoderDataset,
    VAE3D,
    gradient_l1,
    high_frequency_l1,
    load_cases,
    parse_csv_set,
    parse_shape,
    split_cases,
    write_nifti_float32,
)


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


def json_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def pearson_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        x = a[mask]
        y = b[mask]
    else:
        x = a.ravel()
        y = b.ravel()
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 2 or float(np.std(x)) < 1e-8 or float(np.std(y)) < 1e-8:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def global_ssim_3d(a: np.ndarray, b: np.ndarray, data_range: float = 2.0) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size < 2:
        return math.nan
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mux = float(np.mean(x))
    muy = float(np.mean(y))
    vx = float(np.var(x))
    vy = float(np.var(y))
    cov = float(np.mean((x - mux) * (y - muy)))
    denom = (mux * mux + muy * muy + c1) * (vx + vy + c2)
    if denom == 0:
        return math.nan
    return ((2 * mux * muy + c1) * (2 * cov + c2)) / denom


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 1.0
    return 2.0 * int((a & b).sum()) / denom


def gradient_energy(arr: np.ndarray) -> float:
    grads = np.gradient(np.asarray(arr, dtype=np.float32))
    return float(np.mean([np.mean(np.abs(g)) for g in grads]))


def gradient_mae(a: np.ndarray, b: np.ndarray) -> float:
    grads_a = np.gradient(a)
    grads_b = np.gradient(b)
    return float(np.mean([np.mean(np.abs(x - y)) for x, y in zip(grads_a, grads_b)]))


def high_frequency_mae(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from scipy import ndimage

        a_blur = ndimage.uniform_filter(a, size=3)
        b_blur = ndimage.uniform_filter(b, size=3)
    except ImportError:
        a_blur = a
        b_blur = b
    return float(np.mean(np.abs((a - a_blur) - (b - b_blur))))


def lesion_boundary(mask: np.ndarray) -> np.ndarray:
    lesion = np.asarray(mask, dtype=bool)
    if not lesion.any():
        return lesion
    try:
        from scipy import ndimage

        dilated = ndimage.binary_dilation(lesion, iterations=2)
        eroded = ndimage.binary_erosion(lesion, iterations=1)
        return dilated & ~eroded
    except ImportError:
        return lesion


def summarize_numeric(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"count": len(rows)}
    if not rows:
        return summary
    keys = sorted({key for row in rows for key in row})
    for key in keys:
        values = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, bool) or value in ("", None):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                values.append(number)
        if values:
            arr = np.asarray(values, dtype=np.float64)
            summary[f"{key}_mean"] = float(np.mean(arr))
            summary[f"{key}_std"] = float(np.std(arr))
            summary[f"{key}_min"] = float(np.min(arr))
            summary[f"{key}_max"] = float(np.max(arr))
    return summary


def load_checkpoint_model(checkpoint_path: Path, device: torch.device, args: argparse.Namespace) -> tuple[VAE3D, dict[str, Any]]:
    checkpoint = torch_load_compatible(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config", {})
    config = checkpoint.get("config", {})
    target_shape = tuple(model_config.get("target_shape") or config.get("target_shape") or parse_shape(args.target_shape))
    base_channels = int(model_config.get("base_channels", config.get("base_channels", args.base_channels)))
    latent_channels = int(model_config.get("latent_channels", config.get("latent_channels", args.latent_channels)))
    model = VAE3D(target_shape, base_channels, latent_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, {
        "target_shape": target_shape,
        "base_channels": base_channels,
        "latent_channels": latent_channels,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "checkpoint_config": config,
    }


def select_cases(args: argparse.Namespace, checkpoint_config: dict[str, Any]) -> list[Any]:
    datasets = parse_csv_set(args.datasets) or set()
    splits = parse_csv_set(args.splits)
    cases = load_cases(args.data_root, datasets, splits)
    if args.limit_cases > 0:
        cases = cases[: args.limit_cases]
    if args.eval_split in {"train", "val"}:
        val_fraction = float(checkpoint_config.get("val_fraction", args.val_fraction))
        seed = int(checkpoint_config.get("seed", args.seed))
        train_cases, val_cases = split_cases(cases, val_fraction, seed)
        cases = val_cases if args.eval_split == "val" else train_cases
    if not cases:
        raise RuntimeError("No cases found for Step 14B evaluation.")
    return cases


def case_metrics(image: np.ndarray, recon: np.ndarray, lesion: np.ndarray, foreground: np.ndarray, threshold: float) -> dict[str, Any]:
    diff = image - recon
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    lesion_mask = lesion > 0.5
    foreground_mask = foreground > 0.5
    lesion_voxels = int(lesion_mask.sum())
    nonlesion_foreground = foreground_mask & ~lesion_mask
    lesion_mae = float(np.mean(np.abs(diff[lesion_mask]))) if lesion_voxels else math.nan
    nonlesion_mae = float(np.mean(np.abs(diff[nonlesion_foreground]))) if nonlesion_foreground.any() else math.nan
    boundary = lesion_boundary(lesion_mask)
    boundary_mae = float(np.mean(np.abs(diff[boundary]))) if boundary.any() else math.nan
    real_grad = gradient_energy(image)
    recon_grad = gradient_energy(recon)
    return {
        "mae": float(np.mean(np.abs(diff))),
        "mse": mse,
        "rmse": rmse,
        "psnr": 20.0 * math.log10(2.0 / rmse) if rmse > 0 else math.inf,
        "pearson_corr": pearson_corr(image, recon),
        "ssim3d_global": global_ssim_3d(image, recon),
        "gradient_mae": gradient_mae(image, recon),
        "high_frequency_mae": high_frequency_mae(image, recon),
        "real_gradient_energy": real_grad,
        "recon_gradient_energy": recon_grad,
        "recon_gradient_energy_ratio": recon_grad / real_grad if real_grad > 0 else math.nan,
        "foreground_dice": dice(image > threshold, recon > threshold),
        "lesion_voxels": lesion_voxels,
        "lesion_mae": lesion_mae,
        "nonlesion_foreground_mae": nonlesion_mae,
        "lesion_to_nonlesion_mae_ratio": lesion_mae / nonlesion_mae if nonlesion_mae and nonlesion_mae > 0 else math.nan,
        "lesion_boundary_mae": boundary_mae,
    }


def normalize_slice(slice_arr: np.ndarray) -> Image.Image:
    arr = np.asarray(slice_arr, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        scaled = np.zeros(arr.shape, dtype=np.uint8)
    else:
        lo = float(np.percentile(finite, 1))
        hi = float(np.percentile(finite, 99))
        if hi <= lo:
            scaled = np.zeros(arr.shape, dtype=np.uint8)
        else:
            scaled = (np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(np.flipud(np.rot90(scaled)), mode="L").convert("RGB")


def colorize_diff(slice_arr: np.ndarray) -> Image.Image:
    arr = np.abs(np.asarray(slice_arr, dtype=np.float32))
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        norm = np.zeros(arr.shape, dtype=np.float32)
    else:
        hi = max(float(np.percentile(finite, 99)), 1e-8)
        norm = np.clip(arr / hi, 0.0, 1.0)
    rgb = np.stack([(norm * 255), (np.sqrt(norm) * 160), ((1.0 - norm) * 35)], axis=-1).astype(np.uint8)
    return Image.fromarray(np.flipud(np.rot90(rgb)), mode="RGB")


def label_panel(image: Image.Image, label: str, size: int) -> Image.Image:
    panel = image.resize((size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size + 22), "white")
    canvas.paste(panel, (0, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
    draw.text((4, 5), label[:36], fill=(0, 0, 0), font=font)
    return canvas


def write_montage(samples: list[dict[str, Any]], figure_path: Path, panel_size: int) -> None:
    rows = []
    for sample in samples:
        image = sample["image"]
        recon = sample["recon"]
        lesion = sample["lesion"]
        if lesion.any():
            z = int(np.clip(np.round(np.mean(np.argwhere(lesion > 0.5)[:, 2])), 0, image.shape[2] - 1))
        else:
            z = image.shape[2] // 2
        panels = [
            label_panel(normalize_slice(image[:, :, z]), f"real {sample['subject_id']}", panel_size),
            label_panel(normalize_slice(recon[:, :, z]), "recon", panel_size),
            label_panel(colorize_diff(image[:, :, z] - recon[:, :, z]), "abs diff", panel_size),
        ]
        width = sum(panel.width for panel in panels)
        row = Image.new("RGB", (width, panels[0].height), "white")
        x = 0
        for panel in panels:
            row.paste(panel, (x, 0))
            x += panel.width
        rows.append(row)
    if not rows:
        return
    montage = Image.new("RGB", (max(row.width for row in rows), sum(row.height for row in rows)), "white")
    y = 0
    for row in rows:
        montage.paste(row, (0, y))
        y += row.height
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(figure_path)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    metrics = summary.get("metric_summary", {})
    lines = [
        "# Step 14B Autoencoder Evaluation Report",
        "",
        f"- created_at: {summary.get('created_at')}",
        f"- checkpoint: {summary.get('checkpoint_path')}",
        f"- eval_split: {summary.get('eval_split')}",
        f"- cases: {metrics.get('count')}",
        "",
        "## Core Metrics",
        "",
    ]
    for key in [
        "mae_mean",
        "rmse_mean",
        "pearson_corr_mean",
        "ssim3d_global_mean",
        "gradient_mae_mean",
        "high_frequency_mae_mean",
        "recon_gradient_energy_ratio_mean",
        "lesion_mae_mean",
        "nonlesion_foreground_mae_mean",
        "lesion_to_nonlesion_mae_ratio_mean",
        "lesion_boundary_mae_mean",
    ]:
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            lines.append(f"- {key}: {value:.6f}")
    lines.extend(["", "## Per-case Summary", ""])
    lines.append("| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        def fmt(value: Any) -> str:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return "NA"
            return f"{number:.4f}" if math.isfinite(number) else "NA"

        lines.append(
            f"| {row['subject_id']} | {row['dataset']} | {fmt(row['mae'])} | {fmt(row['rmse'])} | "
            f"{fmt(row['pearson_corr'])} | {fmt(row['ssim3d_global'])} | {fmt(row['recon_gradient_energy_ratio'])} | "
            f"{fmt(row['lesion_mae'])} | {fmt(row['lesion_boundary_mae'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, model_info = load_checkpoint_model(args.checkpoint, device, args)
    checkpoint_config = model_info.get("checkpoint_config", {})
    cases = select_cases(args, checkpoint_config)
    if args.max_cases > 0:
        cases = cases[: args.max_cases]

    run_name = args.run_name or f"step14b_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = args.output_root / run_name
    figure_dir = args.figure_root / run_name
    recon_dir = output_dir / "reconstructions"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    dataset = HQAutoencoderDataset(cases, tuple(model_info["target_shape"]), args.percentile_low, args.percentile_high)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    rows: list[dict[str, Any]] = []
    montage_samples: list[dict[str, Any]] = []
    torch_metrics: list[dict[str, float]] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device=device, dtype=torch.float32)
            lesion = batch["lesion"].to(device=device, dtype=torch.float32)
            foreground = batch["foreground"].to(device=device, dtype=torch.float32)
            mu, logvar = model.encode(image)
            latent = model.reparameterize(mu, logvar) if args.decode_source == "sample" else mu
            recon = model.decode(latent)
            torch_metrics.append(
                {
                    "gradient_l1": float(gradient_l1(recon, image).detach().cpu()),
                    "high_frequency_l1": float(high_frequency_l1(recon, image).detach().cpu()),
                }
            )
            for i in range(image.shape[0]):
                image_np = image[i, 0].cpu().numpy()
                recon_np = recon[i, 0].cpu().numpy()
                lesion_np = lesion[i, 0].cpu().numpy()
                foreground_np = foreground[i, 0].cpu().numpy()
                subject_id = str(batch["subject_id"][i])
                dataset_name = str(batch["dataset"][i])
                row = {
                    "dataset": dataset_name,
                    "subject_id": subject_id,
                    "decode_source": args.decode_source,
                    **case_metrics(image_np, recon_np, lesion_np, foreground_np, args.foreground_threshold),
                }
                rows.append(row)
                if args.save_reconstructions and len(rows) <= args.max_saved_reconstructions:
                    prefix = f"{len(rows) - 1:03d}_{dataset_name}_{subject_id}"
                    write_nifti_float32(recon_dir / f"{prefix}_input.nii.gz", image_np)
                    write_nifti_float32(recon_dir / f"{prefix}_recon.nii.gz", recon_np)
                if len(montage_samples) < args.max_montage_cases:
                    montage_samples.append({"image": image_np, "recon": recon_np, "lesion": lesion_np, "subject_id": subject_id})
            print(f"[eval] cases={len(rows)}", flush=True)

    metric_summary = summarize_numeric(rows)
    if torch_metrics:
        metric_summary.update({f"torch_{k}_mean": float(np.mean([row[k] for row in torch_metrics])) for k in torch_metrics[0]})
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint_path": args.checkpoint,
        "eval_split": args.eval_split,
        "decode_source": args.decode_source,
        "data_root": args.data_root,
        "datasets": args.datasets,
        "splits": args.splits,
        "model_info": model_info,
        "metric_summary": metric_summary,
        "output_dir": output_dir,
        "figure_dir": figure_dir,
    }
    write_csv(output_dir / "reconstruction_metrics.csv", rows)
    write_json(output_dir / "evaluation_summary.json", summary)
    write_report(output_dir / "evaluation_report.md", summary, rows)
    write_montage(montage_samples, figure_dir / "real_vs_reconstruction.png", args.panel_size)
    print(f"[done] wrote Step 14B evaluation to {output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Step 14B high-quality autoencoder checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data-new"))
    parser.add_argument("--output-root", type=Path, default=Path("code/ultra/14b_high_quality_autoencoder/evaluation"))
    parser.add_argument("--figure-root", type=Path, default=Path("code/ultra/14b_high_quality_autoencoder/figures"))
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--datasets", type=str, default="BONBID_HIE")
    parser.add_argument("--splits", type=str, default="train")
    parser.add_argument("--eval-split", choices=["all", "train", "val"], default="val")
    parser.add_argument("--target-shape", type=str, default="128,128,128")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--decode-source", choices=["mu", "sample"], default="mu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--percentile-low", type=float, default=1.0)
    parser.add_argument("--percentile-high", type=float, default=99.0)
    parser.add_argument("--foreground-threshold", type=float, default=-0.95)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260625)
    parser.add_argument("--limit-cases", type=int, default=0)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--save-reconstructions", action="store_true")
    parser.add_argument("--max-saved-reconstructions", type=int, default=8)
    parser.add_argument("--max-montage-cases", type=int, default=8)
    parser.add_argument("--panel-size", type=int, default=128)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
