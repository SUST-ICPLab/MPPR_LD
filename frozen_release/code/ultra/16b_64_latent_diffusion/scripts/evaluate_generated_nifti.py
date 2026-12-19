#!/usr/bin/env python
"""Dependency-light visual/quantitative QC for one normalized generated MRI volume."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


DTYPES = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32}


def read_nifti(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    little, big = struct.unpack("<i", raw[:4])[0], struct.unpack(">i", raw[:4])[0]
    endian = "<" if little == 348 else ">" if big == 348 else None
    if endian is None:
        raise ValueError(f"Invalid NIfTI header: {path}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(value) for value in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    slope = struct.unpack(endian + "f", raw[112:116])[0]
    intercept = struct.unpack(endian + "f", raw[116:120])[0]
    if datatype not in DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype {datatype}: {path}")
    dtype = np.dtype(DTYPES[datatype]).newbyteorder(endian)
    count = math.prod(shape)
    array = np.frombuffer(raw[offset : offset + count * (bitpix // 8)], dtype=dtype, count=count)
    array = array.reshape(shape, order="F").astype(np.float32)
    if slope not in (0.0, 1.0) and np.isfinite(slope):
        array = array * slope + intercept
    elif intercept != 0.0:
        array = array + intercept
    return array, tuple(float(value) for value in pixdim[1:4])


def robust_normalize(array: np.ndarray, low: float, high: float) -> np.ndarray:
    finite = array[np.isfinite(array)]
    lower, upper = np.percentile(finite, [low, high])
    if upper <= lower:
        return np.zeros_like(array, dtype=np.float32)
    clean = np.nan_to_num(array, nan=float(lower), posinf=float(upper), neginf=float(lower))
    return ((np.clip(clean, lower, upper) - lower) / (upper - lower) * 2.0 - 1.0).astype(np.float32)


def gradient_energy(array: np.ndarray, mask: np.ndarray) -> float:
    values = []
    for axis in range(3):
        difference = np.abs(np.diff(array, axis=axis))
        left = [slice(None)] * 3
        right = [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        valid = mask[tuple(left)] & mask[tuple(right)]
        if valid.any():
            values.append(difference[valid])
    return float(np.concatenate(values).mean()) if values else math.nan


def high_frequency_energy(array: np.ndarray, mask: np.ndarray) -> float:
    center = array[1:-1, 1:-1, 1:-1]
    smooth = (
        array[:-2, 1:-1, 1:-1] + array[2:, 1:-1, 1:-1]
        + array[1:-1, :-2, 1:-1] + array[1:-1, 2:, 1:-1]
        + array[1:-1, 1:-1, :-2] + array[1:-1, 1:-1, 2:]
    ) / 6.0
    valid = mask[1:-1, 1:-1, 1:-1]
    return float(np.abs(center - smooth)[valid].mean()) if valid.any() else math.nan


def dilate_once(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant")
    result = np.zeros_like(mask, dtype=bool)
    for dx in range(3):
        for dy in range(3):
            for dz in range(3):
                result |= padded[dx : dx + mask.shape[0], dy : dy + mask.shape[1], dz : dz + mask.shape[2]]
    return result


def statistics(array: np.ndarray, foreground: np.ndarray, lesion: np.ndarray) -> dict[str, float | list[float]]:
    finite = array[np.isfinite(array)]
    ring = dilate_once(lesion) & foreground & ~lesion
    lesion_mean = float(array[lesion].mean()) if lesion.any() else math.nan
    ring_mean = float(array[ring].mean()) if ring.any() else math.nan
    return {
        "finite_fraction": float(np.isfinite(array).mean()),
        "min": float(finite.min()),
        "p01_p50_p99": [float(value) for value in np.percentile(finite, [1, 50, 99])],
        "max": float(finite.max()),
        "foreground_mean": float(array[foreground].mean()),
        "foreground_std": float(array[foreground].std()),
        "gradient_energy": gradient_energy(array, foreground),
        "high_frequency_energy": high_frequency_energy(array, foreground),
        "fraction_at_minus_one": float((array <= -0.99).mean()),
        "fraction_at_plus_one": float((array >= 0.99).mean()),
        "lesion_mean": lesion_mean,
        "lesion_ring_mean": ring_mean,
        "lesion_minus_ring": lesion_mean - ring_mean,
        "absolute_lesion_contrast": abs(lesion_mean - ring_mean),
    }


def panel(array: np.ndarray, lesion: np.ndarray, axis: int, index: int, overlay: bool, label: str) -> Image.Image:
    image_slice = np.rot90(np.take(array, index, axis=axis))
    mask_slice = np.rot90(np.take(lesion, index, axis=axis))
    gray = np.clip((image_slice + 1.0) * 127.5, 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if overlay:
        rgb[mask_slice] = (0.35 * rgb[mask_slice] + 0.65 * np.array([255, 30, 30])).astype(np.uint8)
    image = Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (256, 280), "black")
    canvas.paste(image, (0, 24))
    ImageDraw.Draw(canvas).text((6, 6), label, fill="white")
    return canvas


def main(args: argparse.Namespace) -> None:
    generated, generated_spacing = read_nifti(args.generated)
    real, real_spacing = read_nifti(args.real)
    lesion_raw, mask_spacing = read_nifti(args.mask)
    if generated.shape != real.shape or generated.shape != lesion_raw.shape:
        raise RuntimeError(f"Shape mismatch: generated={generated.shape}, real={real.shape}, mask={lesion_raw.shape}")
    real_normalized = robust_normalize(real, args.percentile_low, args.percentile_high)
    lesion = lesion_raw > 0
    foreground = real_normalized > -0.95
    location = tuple(int(round(value)) for value in np.argwhere(lesion).mean(axis=0)) if lesion.any() else tuple(size // 2 for size in generated.shape)
    generated_stats = statistics(generated, foreground, lesion)
    real_stats = statistics(real_normalized, foreground, lesion)
    generated_foreground = generated > -0.95
    intersection = int((generated_foreground & foreground).sum())
    predicted_count = int(generated_foreground.sum())
    target_count = int(foreground.sum())
    background = ~foreground
    report = {
        "status": "PASS" if np.isfinite(generated).all() and generated.shape == (128, 128, 128) else "FAIL",
        "shape": list(generated.shape),
        "generated_spacing": list(generated_spacing),
        "real_spacing": list(real_spacing),
        "mask_spacing": list(mask_spacing),
        "lesion_voxels": int(lesion.sum()),
        "lesion_centroid_index": list(location),
        "generated": generated_stats,
        "real_normalized": real_stats,
        "generated_to_real_gradient_ratio": generated_stats["gradient_energy"] / real_stats["gradient_energy"],
        "generated_to_real_high_frequency_ratio": generated_stats["high_frequency_energy"] / real_stats["high_frequency_energy"],
        "foreground_condition_adherence": {
            "dice_at_minus_0.95": 2.0 * intersection / max(predicted_count + target_count, 1),
            "precision_at_minus_0.95": intersection / max(predicted_count, 1),
            "recall_at_minus_0.95": intersection / max(target_count, 1),
            "outside_foreground_mean_abs_distance_from_minus_one": float(np.abs(generated[background] + 1.0).mean()),
            "outside_foreground_leak_fraction_above_minus_0.95": float((generated[background] > -0.95).mean()),
        },
        "interpretation_note": "This is conditional generation, not paired reconstruction; voxelwise MAE/SSIM is not valid.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sample_qc.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    axes = ((0, "sagittal"), (1, "coronal"), (2, "axial"))
    rows = []
    for source, name, overlay in ((real_normalized, "real normalized", False), (generated, "generated", False), (generated, "generated + lesion", True)):
        rows.append([panel(source, lesion, axis, location[axis], overlay, f"{name} | {axis_name}={location[axis]}") for axis, axis_name in axes])
    montage = Image.new("RGB", (256 * 3, 280 * 3), "black")
    for row_index, row in enumerate(rows):
        for column_index, image in enumerate(row):
            montage.paste(image, (column_index * 256, row_index * 280))
    montage.save(args.output_dir / "real_vs_generated_lesion_views.png")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--generated", type=Path, required=True)
    result.add_argument("--real", type=Path, required=True)
    result.add_argument("--mask", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--percentile-low", type=float, default=1.0)
    result.add_argument("--percentile-high", type=float, default=99.0)
    return result


if __name__ == "__main__":
    main(parser().parse_args())
