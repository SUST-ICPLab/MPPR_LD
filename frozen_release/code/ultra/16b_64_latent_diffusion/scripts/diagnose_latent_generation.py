#!/usr/bin/env python
"""Audit sampled latent manifold position and frozen-decoder local robustness."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    EXPECTED_LATENT_SHAPE,
    normalization_from_payload,
    set_global_seed,
    torch_load_compatible,
    validate_metadata,
    write_json,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
AUTOENCODER_SCRIPTS = REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts"
if str(AUTOENCODER_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(AUTOENCODER_SCRIPTS))
from train_highres_autoencoder import (  # noqa: E402
    HighResAutoencoder,
    center_crop_or_pad,
    read_nifti,
    robust_normalize,
    write_nifti_float32,
)


def resolve_source_path(path_text: str, data_root: Path) -> Path:
    raw = Path(str(path_text).strip().strip('"').replace("\\", "/"))
    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend([Path.cwd() / raw, REPO_ROOT / raw, data_root / raw])
    lowered = str(raw).lower().replace("\\", "/")
    marker = lowered.find("data-new/")
    if marker >= 0:
        candidates.append(REPO_ROOT / str(raw).replace("\\", "/")[marker:])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve source path: {path_text}")


def tensor_distribution(value: torch.Tensor) -> dict[str, Any]:
    value = value.detach().float().cpu()
    sampled = value[..., ::2, ::2, ::2]
    quantile_points = torch.tensor([0.001, 0.01, 0.5, 0.99, 0.999])
    channels = []
    for channel in range(value.shape[1]):
        full_channel = value[:, channel]
        quantiles = torch.quantile(sampled[:, channel].flatten(), quantile_points)
        gradients = torch.stack([
            full_channel.diff(dim=axis).abs().mean() for axis in (1, 2, 3)
        ]).mean()
        high_frequency = (full_channel - F.avg_pool3d(full_channel[:, None], 3, 1, 1)[:, 0]).abs().mean()
        channels.append({
            "mean": float(full_channel.mean()),
            "std": float(full_channel.std(unbiased=False)),
            "min": float(full_channel.min()),
            "q001_q01_q50_q99_q999": [float(item) for item in quantiles],
            "max": float(full_channel.max()),
            "fraction_abs_gt_3": float((full_channel.abs() > 3).float().mean()),
            "fraction_abs_gt_5": float((full_channel.abs() > 5).float().mean()),
            "gradient_energy": float(gradients),
            "high_frequency_energy": float(high_frequency),
        })
    flattened = value.flatten(2)
    centered0 = flattened[:, 0] - flattened[:, 0].mean(dim=1, keepdim=True)
    centered1 = flattened[:, 1] - flattened[:, 1].mean(dim=1, keepdim=True)
    correlations = (centered0 * centered1).mean(dim=1) / (
        centered0.std(dim=1, unbiased=False) * centered1.std(dim=1, unbiased=False)
    ).clamp_min(1e-8)
    return {
        "sample_count": int(value.shape[0]),
        "channels": channels,
        "within_case_channel_correlation_mean": float(correlations.mean()),
        "within_case_channel_correlation_min": float(correlations.min()),
        "within_case_channel_correlation_max": float(correlations.max()),
    }


def pooled_features(value: torch.Tensor) -> torch.Tensor:
    pooled = F.avg_pool3d(value.float(), kernel_size=4, stride=4)
    return pooled.flatten(1)


def rms_cdist(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.cdist(left.float(), right.float()) / math.sqrt(left.shape[1])


def full_resolution_nearest(query: torch.Tensor, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nearest_values, nearest_indices = [], []
    for item in query:
        distances = (reference - item[None]).square().mean(dim=(1, 2, 3, 4)).sqrt()
        value, index = distances.min(dim=0)
        nearest_values.append(value)
        nearest_indices.append(index)
    return torch.stack(nearest_values), torch.stack(nearest_indices)


def quantiles(value: torch.Tensor) -> dict[str, float]:
    value = value.detach().float().cpu()
    points = torch.tensor([0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    result = torch.quantile(value, points)
    return {name: float(item) for name, item in zip(("min", "p05", "p25", "median", "p75", "p95", "max"), result)}


def reconstruction_metrics(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    foreground: torch.Tensor,
    lesion: torch.Tensor,
    boundary: torch.Tensor,
    baseline: torch.Tensor,
) -> dict[str, float]:
    absolute = (reconstruction - target).abs()
    gradient_mae = torch.stack([
        F.l1_loss(reconstruction.diff(dim=axis), target.diff(dim=axis)) for axis in (2, 3, 4)
    ]).mean()
    return {
        "mae": float(absolute.mean()),
        "foreground_mae": float((absolute * foreground).sum() / foreground.sum().clamp_min(1.0)),
        "lesion_mae": float((absolute * lesion).sum() / lesion.sum().clamp_min(1.0)),
        "lesion_boundary_mae": float((absolute * boundary).sum() / boundary.sum().clamp_min(1.0)),
        "gradient_mae": float(gradient_mae),
        "change_from_mu_reconstruction_mae": float((reconstruction - baseline).abs().mean()),
        "min": float(reconstruction.min()),
        "max": float(reconstruction.max()),
        "finite_fraction": float(torch.isfinite(reconstruction).float().mean()),
    }


def save_decoder_montage(
    target: np.ndarray, lesion: np.ndarray, decoded: list[tuple[float, np.ndarray]], path: Path
) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("[warning] Pillow unavailable; decoder robustness montage was not written.", flush=True)
        return
    locations = np.argwhere(lesion > 0.5)
    z = int(np.median(locations[:, 2])) if locations.size else target.shape[2] // 2

    def grayscale(array: np.ndarray) -> Image.Image:
        value = np.clip((np.rot90(array[:, :, z]) + 1.0) * 127.5, 0, 255).astype(np.uint8)
        return Image.fromarray(value, mode="L").convert("RGB").resize((220, 220), Image.Resampling.BILINEAR)

    entries = [("real normalized", target)] + [(f"mu + {scale:.3g} sigma", array) for scale, array in decoded]
    columns = 3
    rows = math.ceil(len(entries) / columns)
    montage = Image.new("RGB", (columns * 220, rows * 244), "black")
    draw = ImageDraw.Draw(montage)
    for index, (label, array) in enumerate(entries):
        x, y = (index % columns) * 220, (index // columns) * 244
        montage.paste(grayscale(array), (x, y + 24))
        draw.text((x + 5, y + 5), label, fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def diagnose(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Diagnostic output exists: {args.output_dir}. Use --overwrite only for a deliberate rerun.")
    set_global_seed(args.seed, deterministic=True)
    device = torch.device(args.device)
    real_payload = torch_load_compatible(args.real_latents, "cpu")
    real_raw = real_payload.get("latents")
    metadata = real_payload.get("metadata") or []
    if not isinstance(real_raw, torch.Tensor) or tuple(real_raw.shape) != (82, *EXPECTED_LATENT_SHAPE):
        raise RuntimeError(f"Unexpected real latent tensor: {getattr(real_raw, 'shape', None)}")
    split_indices = validate_metadata(metadata)
    mean, std = normalization_from_payload(real_payload, real_raw.float(), split_indices["train"])
    real_normalized = (real_raw.float() - mean) / std
    train = real_normalized[split_indices["train"]].contiguous()
    validation = real_normalized[split_indices["val"]].contiguous()
    train_ids = [str(metadata[index]["subject_id"]) for index in split_indices["train"]]
    validation_ids = [str(metadata[index]["subject_id"]) for index in split_indices["val"]]
    if args.subject_id not in validation_ids:
        raise RuntimeError(f"Perturbation subject {args.subject_id} must be in validation; available={validation_ids}")

    train_features = pooled_features(train)
    validation_features = pooled_features(validation)
    train_pairwise = rms_cdist(train_features, train_features)
    train_pairwise.fill_diagonal_(float("inf"))
    train_nearest = train_pairwise.min(dim=1).values
    validation_nearest = rms_cdist(validation_features, train_features).min(dim=1).values
    validation_full_nearest, _ = full_resolution_nearest(validation, train)
    distance_reference = {
        "feature_contract": "channel-normalized latent average-pooled 64^3 to 16^3; RMS Euclidean distance",
        "train_leave_one_out_nearest": quantiles(train_nearest),
        "validation_to_train_nearest": quantiles(validation_nearest),
        "full_resolution_contract": "channel-normalized full 2x64^3 latent RMS distance",
        "validation_to_train_full_resolution_nearest": quantiles(validation_full_nearest),
    }

    sample_reports: list[dict[str, Any]] = []
    for sample_path in args.sampled_latents:
        sample_payload = torch_load_compatible(sample_path, "cpu")
        normalized = sample_payload.get("normalized_latents")
        raw = sample_payload.get("latents")
        sample_metadata = sample_payload.get("metadata") or []
        if not isinstance(normalized, torch.Tensor) or tuple(normalized.shape[1:]) != EXPECTED_LATENT_SHAPE:
            raise RuntimeError(f"Unexpected sampled normalized latent in {sample_path}: {getattr(normalized, 'shape', None)}")
        if not isinstance(raw, torch.Tensor) or raw.shape != normalized.shape:
            raise RuntimeError(f"Missing or mismatched raw sampled latent in {sample_path}")
        if any(str(row.get("split")) == "test" for row in sample_metadata):
            raise RuntimeError(f"Test sample detected in diagnostic input: {sample_path}")
        reconstructed_raw = normalized.float() * std + mean
        consistency_error = float((reconstructed_raw - raw.float()).abs().max())
        if consistency_error > 1e-5:
            raise RuntimeError(f"Sample normalization inversion mismatch in {sample_path}: {consistency_error}")
        features = pooled_features(normalized.float())
        distances = rms_cdist(features, train_features)
        full_nearest_values, full_nearest_indices = full_resolution_nearest(normalized.float(), train)
        for sample_index in range(normalized.shape[0]):
            sorted_distance, sorted_index = distances[sample_index].sort()
            subject = str(sample_metadata[sample_index].get("subject_id", "")) if sample_index < len(sample_metadata) else ""
            target_distance = None
            if subject in validation_ids:
                target_feature = validation_features[validation_ids.index(subject) : validation_ids.index(subject) + 1]
                target_distance = float(rms_cdist(features[sample_index : sample_index + 1], target_feature)[0, 0])
            nearest = float(sorted_distance[0])
            sample_reports.append({
                "sample_path": str(sample_path).replace("\\", "/"),
                "sample_index": sample_index,
                "subject_id": subject,
                "normalization_max_abs_error": consistency_error,
                "pooled_nearest_train_rms": nearest,
                "nearest_train_subject": train_ids[int(sorted_index[0])],
                "top5_train_subjects": [train_ids[int(index)] for index in sorted_index[:5]],
                "top5_train_rms": [float(value) for value in sorted_distance[:5]],
                "distance_to_condition_subject_real_latent": target_distance,
                "percentile_vs_validation_to_train": float((validation_nearest <= nearest).float().mean() * 100.0),
                "ratio_to_validation_nearest_median": nearest / float(validation_nearest.median()),
                "full_resolution_nearest_train_rms": float(full_nearest_values[sample_index]),
                "full_resolution_nearest_train_subject": train_ids[int(full_nearest_indices[sample_index])],
                "full_resolution_percentile_vs_validation_to_train": float(
                    (validation_full_nearest <= full_nearest_values[sample_index]).float().mean() * 100.0
                ),
                "full_resolution_ratio_to_validation_nearest_median": float(
                    full_nearest_values[sample_index] / validation_full_nearest.median()
                ),
                "distribution": tensor_distribution(normalized[sample_index : sample_index + 1]),
            })

    checkpoint = torch_load_compatible(args.autoencoder_checkpoint, "cpu")
    model_config = checkpoint.get("model_config") or {}
    required = {"input_shape", "base_channels", "latent_channels", "spatial_downsample"}
    if missing := sorted(required - set(model_config)):
        raise RuntimeError(f"Autoencoder checkpoint lacks fields: {missing}")
    if (int(model_config["latent_channels"]), int(model_config["spatial_downsample"])) != (2, 2):
        raise RuntimeError("Decoder robustness audit requires frozen c2-s64 autoencoder.")
    autoencoder = HighResAutoencoder(
        tuple(int(value) for value in model_config["input_shape"]),
        int(model_config["base_channels"]),
        int(model_config["latent_channels"]),
        int(model_config["spatial_downsample"]),
    ).to(device)
    autoencoder.load_state_dict(checkpoint["model_state"], strict=True)
    autoencoder.eval().requires_grad_(False)
    subject_index = next(index for index, row in enumerate(metadata) if str(row["subject_id"]) == args.subject_id)
    subject_row = metadata[subject_index]
    image_path = resolve_source_path(str(subject_row["image_path"]), args.data_root)
    mask_path = resolve_source_path(str(subject_row["mask_path"]), args.data_root)
    image, spacing = read_nifti(image_path)
    mask, _ = read_nifti(mask_path)
    config = checkpoint.get("config") or {}
    low, high = float(config.get("percentile_low", 1.0)), float(config.get("percentile_high", 99.0))
    input_shape = tuple(int(value) for value in model_config["input_shape"])
    target_np = center_crop_or_pad(robust_normalize(image, low, high), input_shape).astype(np.float32)
    lesion_np = center_crop_or_pad((mask > 0).astype(np.float32), input_shape)
    target = torch.from_numpy(target_np)[None, None].to(device)
    lesion = torch.from_numpy(lesion_np)[None, None].to(device)
    foreground = (target > -0.95).float()
    boundary = (F.max_pool3d(lesion, 3, 1, 1) - lesion).clamp(0, 1)
    raw_mu = real_raw[subject_index : subject_index + 1].float().to(device)
    channel_std = std.to(device)
    generator = torch.Generator(device=device).manual_seed(args.perturbation_seed)
    direction = torch.randn(raw_mu.shape, device=device, generator=generator)
    decoded_arrays: list[tuple[float, np.ndarray]] = []
    perturbation_rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        baseline = autoencoder.decode(raw_mu).float()
        for scale in args.perturbation_scales:
            perturbed = raw_mu + float(scale) * channel_std * direction
            decoded = autoencoder.decode(perturbed).float()
            row = {
                "subject_id": args.subject_id,
                "normalized_noise_sigma": float(scale),
                **reconstruction_metrics(decoded, target, foreground, lesion, boundary, baseline),
            }
            perturbation_rows.append(row)
            decoded_np = decoded[0, 0].cpu().numpy()
            decoded_arrays.append((float(scale), decoded_np))
            write_nifti_float32(
                args.output_dir / "decoder_perturbations" / f"subject_{args.subject_id}_sigma_{scale:g}.nii.gz",
                decoded_np,
                tuple(float(value) for value in spacing),
            )

    report = {
        "status": "complete",
        "test_used": False,
        "real_latent_contract": {
            "shape": list(real_raw.shape),
            "split_counts": {key: len(value) for key, value in split_indices.items()},
            "normalization_fit_split": "train",
            "channel_mean": mean.flatten(),
            "channel_std": std.flatten(),
        },
        "real_train_normalized_distribution": tensor_distribution(train),
        "real_validation_normalized_distribution": tensor_distribution(validation),
        "distance_reference": distance_reference,
        "sample_reports": sample_reports,
        "decoder_robustness": {
            "checkpoint": args.autoencoder_checkpoint,
            "subject_id": args.subject_id,
            "split": "val",
            "perturbation_contract": "fixed Gaussian direction scaled by train channel std in raw-mu space",
            "rows": perturbation_rows,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "latent_generation_diagnostic.json", report)
    flat_sample_rows = [{key: value for key, value in row.items() if key != "distribution"} for row in sample_reports]
    write_csv(args.output_dir / "sample_manifold_distances.csv", flat_sample_rows)
    write_csv(args.output_dir / "decoder_perturbation_metrics.csv", perturbation_rows)
    save_decoder_montage(
        target_np,
        lesion_np,
        decoded_arrays,
        args.output_dir / "decoder_robustness_axial.png",
    )
    lines = [
        "# Step16B Latent Generation Diagnostic",
        "",
        "- Status: complete",
        "- Test used: false",
        f"- Train/val reference: {len(split_indices['train'])}/{len(split_indices['val'])}",
        f"- Perturbation subject: validation `{args.subject_id}`",
        "",
        "## Manifold distances",
        "",
        "| sample | subject | pooled NN RMS | full NN RMS | full percentile vs val | full ratio to val median |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in sample_reports:
        lines.append(
            f"| {Path(row['sample_path']).parent.name} | {row['subject_id']} | "
            f"{row['pooled_nearest_train_rms']:.6f} | {row['full_resolution_nearest_train_rms']:.6f} | "
            f"{row['full_resolution_percentile_vs_validation_to_train']:.1f}% | "
            f"{row['full_resolution_ratio_to_validation_nearest_median']:.3f} |"
        )
    lines.extend([
        "",
        "## Decoder perturbation robustness",
        "",
        "| normalized sigma | MAE | change from mu reconstruction | lesion MAE | boundary MAE | gradient MAE |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in perturbation_rows:
        lines.append(
            f"| {row['normalized_noise_sigma']:.3g} | {row['mae']:.6f} | "
            f"{row['change_from_mu_reconstruction_mae']:.6f} | {row['lesion_mae']:.6f} | "
            f"{row['lesion_boundary_mae']:.6f} | {row['gradient_mae']:.6f} |"
        )
    lines.extend([
        "",
        "Interpretation must compare generated-to-train distance with the real validation-to-train reference and "
        "must not use test subjects. Decoder robustness is descriptive; do not change Step14 based on test.",
    ])
    (args.output_dir / "latent_generation_diagnostic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] latent generation diagnostic: {args.output_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Diagnose Step16B generated latent manifold and decoder robustness.")
    result.add_argument("--real-latents", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    result.add_argument("--sampled-latents", type=Path, nargs="+", required=True)
    result.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/16b_64_latent_diffusion/audit/latent_generation_step16b_v1")
    result.add_argument("--subject-id", default="014")
    result.add_argument("--perturbation-scales", type=float, nargs="+", default=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2))
    result.add_argument("--seed", type=int, default=20260723)
    result.add_argument("--perturbation-seed", type=int, default=20260724)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    diagnose(parser().parse_args())
