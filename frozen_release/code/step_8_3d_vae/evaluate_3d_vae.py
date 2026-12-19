#!/usr/bin/env python
"""Evaluate Step 8 VAE reconstruction quality.

The evaluator reads reconstruction pairs saved by train_3d_vae.py and reports
metrics that support the VAE stage in the paper: reconstruction fidelity,
structural preservation, lesion preservation, latent KL behavior, and
overfitting/checkpoint selection.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np


NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


def open_binary(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def read_nifti(path: Path) -> np.ndarray:
    raw = open_binary(path)
    if len(raw) < 352:
        raise ValueError(f"NIfTI file is too small or empty: {path}")
    sizeof_hdr_le = struct.unpack("<i", raw[:4])[0]
    sizeof_hdr_be = struct.unpack(">i", raw[:4])[0]
    if sizeof_hdr_le == 348:
        endian = "<"
    elif sizeof_hdr_be == 348:
        endian = ">"
    else:
        raise ValueError(f"Invalid NIfTI header size in {path}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    if int(dim[0]) < 3:
        raise ValueError(f"Expected a 3D NIfTI volume, got dim={dim} in {path}")
    shape = tuple(int(x) for x in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
    vox_offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    scl_slope = struct.unpack(endian + "f", raw[112:116])[0]
    scl_inter = struct.unpack(endian + "f", raw[116:120])[0]
    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype {datatype} in {path}")
    dtype = np.dtype(NIFTI_DTYPES[datatype]).newbyteorder(endian)
    expected_bytes = math.prod(shape) * (bitpix // 8)
    payload = raw[vox_offset : vox_offset + expected_bytes]
    if len(payload) != expected_bytes:
        raise ValueError(f"NIfTI payload size mismatch in {path}")
    arr = np.frombuffer(payload, dtype=dtype).reshape(shape, order="F")
    arr = np.asarray(arr, dtype=np.float32)
    if scl_slope not in (0.0, 1.0) and np.isfinite(scl_slope):
        arr = arr * scl_slope + scl_inter
    elif scl_inter != 0.0:
        arr = arr + scl_inter
    return arr


def resolve_path(path_text: str, data_root: Path) -> Path:
    path = Path(str(path_text).strip().strip('"').replace("\\", "/"))
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([Path.cwd() / path, data_root / path, data_root.parent / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def load_metadata(data_root: Path) -> dict[str, dict[str, str]]:
    metadata_path = data_root / "BONBID_HIE" / "metadata.csv"
    rows: dict[str, dict[str, str]] = {}
    if not metadata_path.exists():
        return rows
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            subject_id = row.get("subject_id", "").strip()
            if subject_id:
                rows[subject_id] = row
    return rows


def robust_normalize(volume: np.ndarray, percentile_low: float = 1.0, percentile_high: float = 99.0) -> np.ndarray:
    arr = np.asarray(volume, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.float32)
    lo = float(np.percentile(finite, percentile_low))
    hi = float(np.percentile(finite, percentile_high))
    if not math.isfinite(hi - lo) or hi <= lo:
        mean = float(np.mean(finite))
        std = float(np.std(finite)) or 1.0
        return np.clip((arr - mean) / std, -5.0, 5.0) / 5.0
    arr = np.clip(arr, lo, hi)
    arr = (arr - lo) / (hi - lo)
    return (arr * 2.0 - 1.0).astype(np.float32)


def center_crop_or_pad(volume: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    result = np.zeros(target_shape, dtype=np.float32)
    src_slices = []
    dst_slices = []
    for src_size, dst_size in zip(volume.shape, target_shape):
        if src_size >= dst_size:
            start = (src_size - dst_size) // 2
            src_slices.append(slice(start, start + dst_size))
            dst_slices.append(slice(0, dst_size))
        else:
            start = (dst_size - src_size) // 2
            src_slices.append(slice(0, src_size))
            dst_slices.append(slice(start, start + src_size))
    result[tuple(dst_slices)] = volume[tuple(src_slices)]
    return result


def dice(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 1.0
    return 2.0 * int((a & b).sum()) / denom


def pearson_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        x = a[mask]
        y = b[mask]
    else:
        x = a.ravel()
        y = b.ravel()
    if x.size < 2 or float(np.std(x)) < 1e-8 or float(np.std(y)) < 1e-8:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def global_ssim_3d(a: np.ndarray, b: np.ndarray, data_range: float = 2.0) -> float:
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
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


def gradient_mae(a: np.ndarray, b: np.ndarray) -> float:
    grads_a = np.gradient(a)
    grads_b = np.gradient(b)
    return float(np.mean([np.mean(np.abs(x - y)) for x, y in zip(grads_a, grads_b)]))


def local_shell(mask: np.ndarray, iterations: int = 3) -> np.ndarray:
    try:
        from scipy import ndimage
    except ImportError:
        return ~mask
    outer = ndimage.binary_dilation(mask, iterations=iterations)
    return outer & ~mask


def subject_from_recon_name(path: Path) -> str:
    name = path.name.replace("_input.nii.gz", "")
    parts = name.split("_")
    return parts[-1]


def find_pairs(reconstruction_dir: Path) -> list[tuple[Path, Path, str]]:
    pairs = []
    for input_path in sorted(reconstruction_dir.glob("*_input.nii.gz")):
        recon_path = Path(str(input_path).replace("_input.nii.gz", "_recon.nii.gz"))
        if recon_path.exists():
            pairs.append((input_path, recon_path, subject_from_recon_name(input_path)))
    return pairs


def load_training_summary(run_dir: Path) -> dict[str, Any]:
    history_path = run_dir / "training_history.json"
    if not history_path.exists():
        return {}
    history = json.loads(history_path.read_text(encoding="utf-8")).get("history", [])
    if not history:
        return {}
    best = min(history, key=lambda row: row.get("val_loss", math.inf))
    last = history[-1]
    return {
        "epochs": len(history),
        "best_epoch": best.get("epoch"),
        "best_val_loss": best.get("val_loss"),
        "best_val_recon_l1": best.get("val_recon_l1"),
        "best_val_kl": best.get("val_kl"),
        "last_epoch": last.get("epoch"),
        "last_train_loss": last.get("train_loss"),
        "last_val_loss": last.get("val_loss"),
        "last_train_recon_l1": last.get("train_recon_l1"),
        "last_val_recon_l1": last.get("val_recon_l1"),
        "last_train_kl": last.get("train_kl"),
        "last_val_kl": last.get("val_kl"),
        "generalization_gap_last": (
            float(last["val_loss"]) - float(last["train_loss"])
            if "val_loss" in last and "train_loss" in last
            else math.nan
        ),
    }


def lesion_metrics(
    input_volume: np.ndarray,
    recon_volume: np.ndarray,
    lesion_mask: np.ndarray | None,
) -> dict[str, float]:
    if lesion_mask is None or int(lesion_mask.sum()) == 0:
        return {
            "lesion_voxels": 0,
            "lesion_mae": math.nan,
            "nonlesion_mae": math.nan,
            "lesion_corr": math.nan,
            "lesion_contrast_input": math.nan,
            "lesion_contrast_recon": math.nan,
            "lesion_contrast_preservation_ratio": math.nan,
        }
    lesion = lesion_mask.astype(bool)
    background = local_shell(lesion)
    if int(background.sum()) < 16:
        background = ~lesion
    lesion_input_mean = float(np.mean(input_volume[lesion]))
    lesion_recon_mean = float(np.mean(recon_volume[lesion]))
    bg_input_mean = float(np.mean(input_volume[background]))
    bg_recon_mean = float(np.mean(recon_volume[background]))
    input_contrast = lesion_input_mean - bg_input_mean
    recon_contrast = lesion_recon_mean - bg_recon_mean
    if abs(input_contrast) < 1e-8:
        contrast_ratio = math.nan
    else:
        contrast_ratio = recon_contrast / input_contrast
    nonlesion = ~lesion
    return {
        "lesion_voxels": int(lesion.sum()),
        "lesion_mae": float(np.mean(np.abs(input_volume[lesion] - recon_volume[lesion]))),
        "nonlesion_mae": float(np.mean(np.abs(input_volume[nonlesion] - recon_volume[nonlesion]))),
        "lesion_corr": pearson_corr(input_volume, recon_volume, lesion),
        "lesion_contrast_input": input_contrast,
        "lesion_contrast_recon": recon_contrast,
        "lesion_contrast_preservation_ratio": contrast_ratio,
    }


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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_reconstruction_pairs": len(rows)}
    numeric_keys = [
        key
        for key in rows[0].keys()
        if key not in {"subject_id", "input_path", "recon_path", "mask_path"}
        and isinstance(rows[0].get(key), (int, float, np.integer, np.floating))
    ] if rows else []
    for key in numeric_keys:
        values = np.asarray([float(row[key]) for row in rows if row.get(key) not in ("", None)], dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size:
            summary[f"{key}_mean"] = float(np.mean(values))
            summary[f"{key}_std"] = float(np.std(values))
            summary[f"{key}_min"] = float(np.min(values))
            summary[f"{key}_max"] = float(np.max(values))
    return summary


def write_markdown(path: Path, training_summary: dict[str, Any], metric_summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Step 8 VAE Evaluation Report",
        "",
        "## Training Summary",
        "",
    ]
    if training_summary:
        for key, value in training_summary.items():
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- training_history.json not found")
    lines.extend(["", "## Reconstruction Metrics", ""])
    for key in [
        "mae_mean",
        "rmse_mean",
        "psnr_mean",
        "pearson_corr_mean",
        "ssim3d_global_mean",
        "foreground_dice_mean",
        "lesion_mae_mean",
        "nonlesion_mae_mean",
        "lesion_contrast_preservation_ratio_mean",
    ]:
        if key in metric_summary:
            lines.append(f"- {key}: {metric_summary[key]:.6f}")
    lines.extend(["", "## Per-Case Summary", ""])
    lines.append("| subject | MAE | RMSE | Corr | SSIM | FG Dice | Lesion MAE | Contrast Ratio |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        def fmt(value: Any) -> str:
            if value is None or value == "":
                return "NA"
            try:
                x = float(value)
            except (TypeError, ValueError):
                return str(value)
            if not math.isfinite(x):
                return "NA"
            return f"{x:.4f}"
        lines.append(
            "| {subject_id} | {mae} | {rmse} | {corr} | {ssim} | {fg} | {lesion_mae} | {ratio} |".format(
                subject_id=row["subject_id"],
                mae=fmt(row["mae"]),
                rmse=fmt(row["rmse"]),
                corr=fmt(row["pearson_corr"]),
                ssim=fmt(row["ssim3d_global"]),
                fg=fmt(row["foreground_dice"]),
                lesion_mae=fmt(row["lesion_mae"]),
                ratio=fmt(row["lesion_contrast_preservation_ratio"]),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(args: argparse.Namespace) -> None:
    reconstruction_dir = args.run_dir / "reconstructions"
    output_dir = args.output_dir or (args.run_dir / "evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(args.data_root)
    pairs = find_pairs(reconstruction_dir)
    if not pairs:
        raise RuntimeError(f"No reconstruction pairs found in {reconstruction_dir}")
    rows = []
    for input_path, recon_path, subject_id in pairs:
        input_volume = read_nifti(input_path)
        recon_volume = read_nifti(recon_path)
        if input_volume.shape != recon_volume.shape:
            raise ValueError(f"Shape mismatch for {subject_id}: {input_volume.shape} vs {recon_volume.shape}")
        row_meta = metadata.get(subject_id, {})
        mask_path = None
        lesion_mask = None
        if row_meta.get("mask_path"):
            candidate = resolve_path(row_meta["mask_path"], args.data_root)
            if candidate.exists():
                mask_path = candidate
                lesion_mask = read_nifti(candidate) > 0
                lesion_mask = center_crop_or_pad(lesion_mask.astype(np.float32), input_volume.shape) > 0
        diff = input_volume - recon_volume
        mse = float(np.mean(diff * diff))
        rmse = math.sqrt(mse)
        mae = float(np.mean(np.abs(diff)))
        data_range = 2.0
        psnr = 20.0 * math.log10(data_range / rmse) if rmse > 0 else math.inf
        input_fg = input_volume > args.foreground_threshold
        recon_fg = recon_volume > args.foreground_threshold
        lesion = lesion_metrics(input_volume, recon_volume, lesion_mask)
        rows.append(
            {
                "subject_id": subject_id,
                "input_path": str(input_path).replace("\\", "/"),
                "recon_path": str(recon_path).replace("\\", "/"),
                "mask_path": "" if mask_path is None else str(mask_path).replace("\\", "/"),
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "psnr": psnr,
                "pearson_corr": pearson_corr(input_volume, recon_volume),
                "ssim3d_global": global_ssim_3d(input_volume, recon_volume),
                "gradient_mae": gradient_mae(input_volume, recon_volume),
                "foreground_dice": dice(input_fg, recon_fg),
                "input_foreground_fraction": float(np.mean(input_fg)),
                "recon_foreground_fraction": float(np.mean(recon_fg)),
                **lesion,
            }
        )
    training_summary = load_training_summary(args.run_dir)
    metric_summary = aggregate(rows)
    report = {
        "run_dir": str(args.run_dir).replace("\\", "/"),
        "training_summary": training_summary,
        "metric_summary": metric_summary,
    }
    write_csv(output_dir / "vae_reconstruction_metrics.csv", rows)
    (output_dir / "vae_evaluation_summary.json").write_text(
        json.dumps(json_sanitize(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(output_dir / "vae_evaluation_report.md", training_summary, metric_summary, rows)
    print(f"[done] wrote evaluation to {output_dir}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Step 8 VAE reconstruction outputs.")
    parser.add_argument("--run-dir", type=Path, required=True, help="VAE run directory containing training_history.json and reconstructions/")
    parser.add_argument("--data-root", type=Path, default=Path("data-new"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--foreground-threshold", type=float, default=-0.95)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
