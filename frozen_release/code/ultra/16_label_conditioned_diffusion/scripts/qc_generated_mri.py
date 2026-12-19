#!/usr/bin/env python
"""Lightweight QC for generated 3D MRI NIfTI samples."""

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
from PIL import Image, ImageDraw, ImageFont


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


def read_nifti(path: Path) -> np.ndarray:
    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    if len(raw) < 352:
        raise ValueError(f"NIfTI file is too small: {path}")
    sizeof_hdr_le = struct.unpack("<i", raw[:4])[0]
    sizeof_hdr_be = struct.unpack(">i", raw[:4])[0]
    if sizeof_hdr_le == 348:
        endian = "<"
    elif sizeof_hdr_be == 348:
        endian = ">"
    else:
        raise ValueError(f"Invalid NIfTI header: {path}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(x) for x in dim[1:4])
    dtype_code = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
    offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    slope = struct.unpack(endian + "f", raw[112:116])[0]
    inter = struct.unpack(endian + "f", raw[116:120])[0]
    dtype = np.dtype(NIFTI_DTYPES[dtype_code]).newbyteorder(endian)
    expected_bytes = math.prod(shape) * (bitpix // 8)
    arr = np.frombuffer(raw[offset : offset + expected_bytes], dtype=dtype).reshape(shape, order="F").astype(np.float32)
    if slope not in (0.0, 1.0) and np.isfinite(slope):
        arr = arr * slope + inter
    elif inter != 0.0:
        arr = arr + inter
    return arr


def gradient_energy(arr: np.ndarray) -> float:
    grads = np.gradient(np.asarray(arr, dtype=np.float32))
    return float(np.mean([np.mean(np.abs(g)) for g in grads]))


def sample_metrics(path: Path, foreground_threshold: float) -> dict[str, Any]:
    arr = read_nifti(path)
    values = arr[np.isfinite(arr)]
    if values.size == 0:
        return {"sample": path.name, "finite": False, "empty": True}
    p01 = float(np.percentile(values, 1))
    p99 = float(np.percentile(values, 99))
    return {
        "sample": path.name,
        "finite": bool(np.isfinite(arr).all()),
        "empty": bool(np.allclose(values, 0.0)),
        "shape": "x".join(str(x) for x in arr.shape),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p01": p01,
        "p99": p99,
        "dynamic_range_p01_p99": p99 - p01,
        "foreground_fraction": float(np.mean(values > foreground_threshold)),
        "gradient_energy": gradient_energy(arr),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"count": len(rows)}
    if not rows:
        return summary
    for key in sorted({key for row in rows for key in row}):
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


def normalize_slice(slice_arr: np.ndarray) -> Image.Image:
    arr = np.asarray(slice_arr, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        scaled = np.zeros(arr.shape, dtype=np.uint8)
    else:
        lo = float(np.percentile(finite, 1))
        hi = float(np.percentile(finite, 99))
        scaled = (np.clip((arr - lo) / max(hi - lo, 1e-8), 0.0, 1.0) * 255).astype(np.uint8)
    return Image.fromarray(np.flipud(np.rot90(scaled)), mode="L").convert("RGB")


def write_montage(paths: list[Path], output_path: Path, panel_size: int) -> None:
    try:
        font = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
    panels = []
    for index, path in enumerate(paths):
        arr = read_nifti(path)
        z = arr.shape[2] // 2
        image = normalize_slice(arr[:, :, z]).resize((panel_size, panel_size), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (panel_size, panel_size + 22), "white")
        canvas.paste(image, (0, 22))
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 5), f"{index}: {path.stem[:18]}", fill=(0, 0, 0), font=font)
        panels.append(canvas)
    if not panels:
        return
    columns = min(4, len(panels))
    rows = int(math.ceil(len(panels) / columns))
    montage = Image.new("RGB", (columns * panel_size, rows * (panel_size + 22)), "white")
    for index, panel in enumerate(panels):
        montage.paste(panel, ((index % columns) * panel_size, (index // columns) * (panel_size + 22)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(output_path)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="QC generated MRI NIfTI samples.")
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--foreground-threshold", type=float, default=-0.95)
    parser.add_argument("--panel-size", type=int, default=128)
    args = parser.parse_args()

    generated_dir = args.sample_dir / "generated_mri"
    paths = sorted(generated_dir.glob("*.nii.gz"))
    if not paths:
        raise RuntimeError(f"No generated NIfTI files found in {generated_dir}")
    rows = [sample_metrics(path, args.foreground_threshold) for path in paths]
    summary = summarize(rows)
    write_csv(args.sample_dir / "generated_qc_metrics.csv", rows)
    (args.sample_dir / "generated_qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_montage(paths, args.sample_dir / "generated_montage.png", args.panel_size)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
