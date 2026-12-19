#!/usr/bin/env python
"""Create Step 11 axial/coronal/sagittal QC montage with lesion and foreground overlays."""

from __future__ import annotations

import argparse
import gzip
import json
import struct
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from PIL import Image, ImageDraw
except Exception:  # pragma: no cover
    Image = None
    ImageDraw = None


def read_nifti(path: Path) -> np.ndarray:
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    if len(raw) < 352:
        raise ValueError(f"NIfTI file is too small: {path}")
    le = struct.unpack("<i", raw[:4])[0]
    be = struct.unpack(">i", raw[:4])[0]
    if le == 348:
        endian = "<"
    elif be == 348:
        endian = ">"
    else:
        raise ValueError(f"Invalid NIfTI header: {path}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(x) for x in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    offset = int(struct.unpack(endian + "f", raw[108:112])[0] or 352)
    dtype_map = {
        2: np.uint8,
        4: np.int16,
        8: np.int32,
        16: np.float32,
        64: np.float64,
        256: np.int8,
        512: np.uint16,
        768: np.uint32,
    }
    if datatype not in dtype_map:
        raise ValueError(f"Unsupported NIfTI datatype {datatype}: {path}")
    dtype = np.dtype(dtype_map[datatype]).newbyteorder(endian)
    arr = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=offset).astype(np.float32)
    return arr.reshape(shape, order="F")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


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


def resolve_path(path_text: str, cwd: Path) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    candidates = [path, cwd / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_sample_config(sample_dir: Path) -> dict[str, Any]:
    return json.loads((sample_dir / "sampling_config.json").read_text(encoding="utf-8-sig"))


def foreground_from_volume(volume: np.ndarray, percentile: float = 10.0) -> np.ndarray:
    finite = np.nan_to_num(volume.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    threshold = np.percentile(finite, percentile)
    return finite > threshold


def load_condition_masks(sample_dir: Path, target_shape: tuple[int, int, int]) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    config = load_sample_config(sample_dir)
    metadata = config.get("condition_metadata") or []
    row = metadata[0] if metadata else {}
    lesion_path = resolve_path(str(row.get("mask_path", "")), Path.cwd())
    image_path = resolve_path(str(row.get("image_path", "")), Path.cwd())
    lesion = None
    foreground = None
    if lesion_path:
        lesion = center_crop_or_pad((read_nifti(lesion_path) > 0).astype(np.float32), target_shape) > 0
    if image_path:
        image = center_crop_or_pad(read_nifti(image_path).astype(np.float32), target_shape)
        foreground = foreground_from_volume(image)
    return lesion, foreground, row


def normalize_slice(slice_2d: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(slice_2d, [1, 99])
    return np.clip((slice_2d - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)


def overlay_mask(rgb: np.ndarray, mask: np.ndarray, color: tuple[float, float, float], alpha: float) -> np.ndarray:
    out = rgb.copy()
    if mask is None:
        return out
    mask_bool = mask > 0
    color_arr = np.asarray(color, dtype=np.float32)[None, None, :]
    out[mask_bool] = (1.0 - alpha) * out[mask_bool] + alpha * color_arr
    return out


def view_slices(volume: np.ndarray, lesion: np.ndarray | None, foreground: np.ndarray | None) -> list[tuple[str, np.ndarray]]:
    center = tuple(int(x // 2) for x in volume.shape)
    views = [
        ("axial", np.rot90(volume[:, :, center[2]]), None if lesion is None else np.rot90(lesion[:, :, center[2]]), None if foreground is None else np.rot90(foreground[:, :, center[2]])),
        ("coronal", np.rot90(volume[:, center[1], :]), None if lesion is None else np.rot90(lesion[:, center[1], :]), None if foreground is None else np.rot90(foreground[:, center[1], :])),
        ("sagittal", np.rot90(volume[center[0], :, :]), None if lesion is None else np.rot90(lesion[center[0], :, :]), None if foreground is None else np.rot90(foreground[center[0], :, :])),
    ]
    rendered = []
    for name, sl, lesion_sl, foreground_sl in views:
        gray = normalize_slice(sl)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        if foreground_sl is not None:
            rgb = overlay_mask(rgb, foreground_sl, (0.1, 0.45, 1.0), 0.18)
        if lesion_sl is not None:
            rgb = overlay_mask(rgb, lesion_sl, (1.0, 0.05, 0.05), 0.55)
        rendered.append((name, (rgb * 255).astype(np.uint8)))
    return rendered


def make_montage(sample_dirs: list[Path], output_dir: Path, max_samples: int) -> dict[str, Any]:
    if Image is None:
        raise RuntimeError("Pillow is required for montage generation. Install pillow in the active conda environment.")
    tiles: list[tuple[str, list[tuple[str, np.ndarray]]]] = []
    metrics = []
    for sample_dir in sample_dirs:
        paths = sorted((sample_dir / "generated_mri").glob("*.nii.gz"))[:max_samples]
        if not paths:
            continue
        first_shape = read_nifti(paths[0]).shape
        lesion, foreground, condition_meta = load_condition_masks(sample_dir, first_shape)
        for path in paths:
            volume = read_nifti(path)
            finite = np.isfinite(volume)
            tiles.append((f"{sample_dir.name}/{path.name}", view_slices(volume, lesion, foreground)))
            metrics.append(
                {
                    "sample_dir": sample_dir.name,
                    "file": path.name,
                    "shape": list(volume.shape),
                    "finite_fraction": float(finite.mean()),
                    "min": float(np.nanmin(volume)),
                    "p01": float(np.nanpercentile(volume, 1)),
                    "p50": float(np.nanpercentile(volume, 50)),
                    "p99": float(np.nanpercentile(volume, 99)),
                    "max": float(np.nanmax(volume)),
                    "condition_subject_id": condition_meta.get("subject_id", ""),
                    "condition_index": condition_meta.get("condition_index", ""),
                }
            )

    tile_size = 128
    label_h = 28
    cols = 3
    rows = len(tiles)
    canvas = Image.new("RGB", (cols * tile_size, rows * (tile_size + label_h)), "white")
    draw = ImageDraw.Draw(canvas)
    for row_index, (label, views) in enumerate(tiles):
        y = row_index * (tile_size + label_h)
        for col_index, (view_name, arr) in enumerate(views):
            x = col_index * tile_size
            image = Image.fromarray(arr).resize((tile_size, tile_size))
            canvas.paste(image, (x, y + label_h))
            draw.text((x + 2, y + 2), f"{label[:22]} | {view_name}", fill=(0, 0, 0))
    output_dir.mkdir(parents=True, exist_ok=True)
    montage_path = output_dir / "step11_three_view_overlay_montage.png"
    canvas.save(montage_path)
    write_json(output_dir / "step11_three_view_overlay_metrics.json", {"created_at": datetime.now(), "metrics": metrics})
    return {"montage_path": montage_path, "metrics_count": len(metrics)}


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create Step 11 three-view overlay QC montage.")
    parser.add_argument("--sample-dirs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/samples/qc_summary"),
    )
    parser.add_argument("--max-samples", type=int, default=4)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    result = make_montage(args.sample_dirs, args.output_dir, args.max_samples)
    print(f"[done] montage: {result['montage_path']}", flush=True)


if __name__ == "__main__":
    main()
