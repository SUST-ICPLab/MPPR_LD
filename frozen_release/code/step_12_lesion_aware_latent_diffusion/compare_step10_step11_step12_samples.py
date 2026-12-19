#!/usr/bin/env python
"""Compare Step 10, Step 11, and Step 12 generated samples with proxy metrics."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import struct
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def read_nifti(path: Path) -> np.ndarray:
    raw = gzip.open(path, "rb").read() if str(path).endswith(".gz") else path.read_bytes()
    le = struct.unpack("<i", raw[:4])[0]
    be = struct.unpack(">i", raw[:4])[0]
    endian = "<" if le == 348 else ">" if be == 348 else None
    if endian is None:
        raise ValueError(f"Invalid NIfTI header: {path}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(x) for x in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    offset = int(struct.unpack(endian + "f", raw[108:112])[0] or 352)
    dtype_map = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32}
    dtype = np.dtype(dtype_map[datatype]).newbyteorder(endian)
    arr = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=offset).astype(np.float32)
    return arr.reshape(shape, order="F")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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
    for candidate in [path, cwd / path]:
        if candidate.exists():
            return candidate
    return None


def sample_root(sample_dir: Path) -> Path:
    return sample_dir.parent if sample_dir.name == "generated_mri" else sample_dir


def load_config(sample_dir: Path) -> dict[str, Any]:
    root = sample_root(sample_dir)
    config_path = root / "sampling_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"sampling_config.json not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8-sig"))


def load_images(sample_dir: Path) -> list[np.ndarray]:
    image_dir = sample_dir if sample_dir.name == "generated_mri" else sample_dir / "generated_mri"
    paths = sorted(image_dir.glob("*.nii.gz"))
    if not paths:
        raise FileNotFoundError(f"No generated MRI files found: {image_dir}")
    return [read_nifti(path) for path in paths]


def foreground_from_volume(volume: np.ndarray, percentile: float = 10.0) -> np.ndarray:
    finite = np.nan_to_num(volume.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return finite > np.percentile(finite, percentile)


def load_reference_masks(sample_dir: Path, target_shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    config = load_config(sample_dir)
    metadata = config.get("condition_metadata") or []
    row = metadata[0] if metadata else {}
    lesion_path = resolve_path(str(row.get("mask_path", "")), Path.cwd())
    image_path = resolve_path(str(row.get("image_path", "")), Path.cwd())
    lesion = center_crop_or_pad((read_nifti(lesion_path) > 0).astype(np.float32), target_shape) > 0 if lesion_path else np.zeros(target_shape, dtype=bool)
    foreground = foreground_from_volume(center_crop_or_pad(read_nifti(image_path).astype(np.float32), target_shape)) if image_path else np.ones(target_shape, dtype=bool)
    return lesion, foreground


def evaluate_stage(stage: str, sample_dir: Path, reference_dir: Path | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    images = load_images(sample_dir)
    target_shape = images[0].shape
    lesion_mask, foreground_mask = load_reference_masks(reference_dir or sample_dir, target_shape)
    rows = []
    for index, arr in enumerate(images):
        finite = np.isfinite(arr)
        generated_fg = foreground_from_volume(arr)
        fg_inter = np.logical_and(generated_fg, foreground_mask).sum()
        fg_union = np.logical_or(generated_fg, foreground_mask).sum()
        lesion_values = arr[lesion_mask & finite]
        nonlesion_values = arr[(foreground_mask & ~lesion_mask) & finite]
        nonmask_values = arr[(~lesion_mask) & finite]
        rows.append(
            {
                "stage": stage,
                "sample_dir": sample_dir.name,
                "sample_index": index,
                "finite_fraction": float(finite.mean()),
                "foreground_dice_proxy": float(2 * fg_inter / max(generated_fg.sum() + foreground_mask.sum(), 1)),
                "foreground_iou_proxy": float(fg_inter / max(fg_union, 1)),
                "lesion_mean": float(lesion_values.mean()) if lesion_values.size else math.nan,
                "nonlesion_foreground_mean": float(nonlesion_values.mean()) if nonlesion_values.size else math.nan,
                "lesion_minus_nonlesion_foreground": float(lesion_values.mean() - nonlesion_values.mean()) if lesion_values.size and nonlesion_values.size else math.nan,
                "nonmask_std": float(nonmask_values.std()) if nonmask_values.size else math.nan,
                "global_mean": float(arr[finite].mean()),
                "global_std": float(arr[finite].std()),
            }
        )
    stack = np.stack(images, axis=0)
    std_map = stack.std(axis=0)
    diversity = {
        "stage": stage,
        "sample_dir": sample_dir.name,
        "voxelwise_std_global": float(std_map.mean()),
        "voxelwise_std_foreground": float(std_map[foreground_mask].mean()) if foreground_mask.any() else math.nan,
        "voxelwise_std_lesion": float(std_map[lesion_mask].mean()) if lesion_mask.any() else math.nan,
        "voxelwise_std_nonlesion_foreground": float(std_map[foreground_mask & ~lesion_mask].mean()) if (foreground_mask & ~lesion_mask).any() else math.nan,
    }
    return rows, diversity


def nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else math.nan


def nanstd(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanstd(arr)) if np.isfinite(arr).any() else math.nan


def summarize(rows: list[dict[str, Any]], diversities: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = ["foreground_dice_proxy", "foreground_iou_proxy", "lesion_minus_nonlesion_foreground", "nonmask_std", "global_std"]
    stages = sorted({row["stage"] for row in rows})
    summary: dict[str, Any] = {}
    for stage in stages:
        selected = [row for row in rows if row["stage"] == stage]
        div = next((item for item in diversities if item["stage"] == stage), {})
        summary[stage] = {
            metric: {
                "mean": nanmean([row[metric] for row in selected]),
                "std": nanstd([row[metric] for row in selected]),
            }
            for metric in metrics
        }
        summary[stage].update({k: v for k, v in div.items() if k not in {"stage", "sample_dir"}})
    if "step12" in summary:
        for baseline in ["step10", "step11"]:
            if baseline not in summary:
                continue
            key = f"delta_step12_minus_{baseline}"
            summary[key] = {}
            for metric in metrics:
                summary[key][metric] = summary["step12"][metric]["mean"] - summary[baseline][metric]["mean"]
            for metric in ["voxelwise_std_global", "voxelwise_std_foreground", "voxelwise_std_lesion", "voxelwise_std_nonlesion_foreground"]:
                summary[key][metric] = summary["step12"].get(metric, math.nan) - summary[baseline].get(metric, math.nan)
    return summary


def write_report(path: Path, summary: dict[str, Any], sample_map: dict[str, Path]) -> None:
    lines = ["# Step 10 / Step 11 / Step 12 Sample Comparison", "", f"- created_at: {datetime.now().isoformat(timespec='seconds')}", ""]
    for stage, path_value in sample_map.items():
        lines.append(f"- {stage}: `{path_value}`")
    lines.extend(["", "## Stage Metrics", ""])
    for stage in ["step10", "step11", "step12"]:
        if stage not in summary:
            continue
        s = summary[stage]
        lines.extend(
            [
                f"### {stage}",
                "",
                f"- foreground_dice_proxy: {s['foreground_dice_proxy']['mean']:.6f}",
                f"- lesion_minus_nonlesion_foreground: {s['lesion_minus_nonlesion_foreground']['mean']:.6f}",
                f"- nonmask_std: {s['nonmask_std']['mean']:.6f}",
                f"- global_std: {s['global_std']['mean']:.6f}",
                f"- voxelwise_std_global: {s.get('voxelwise_std_global', math.nan):.6f}",
                f"- voxelwise_std_lesion: {s.get('voxelwise_std_lesion', math.nan):.6f}",
                "",
            ]
        )
    for key in ["delta_step12_minus_step10", "delta_step12_minus_step11"]:
        if key not in summary:
            continue
        d = summary[key]
        lines.extend(
            [
                f"## {key}",
                "",
                f"- foreground_dice_proxy: {d['foreground_dice_proxy']:.6f}",
                f"- lesion_minus_nonlesion_foreground: {d['lesion_minus_nonlesion_foreground']:.6f}",
                f"- nonmask_std: {d['nonmask_std']:.6f}",
                f"- voxelwise_std_global: {d['voxelwise_std_global']:.6f}",
                f"- voxelwise_std_lesion: {d['voxelwise_std_lesion']:.6f}",
                "",
            ]
        )
    lines.extend(["## Interpretation Rule", "", "Step 12 should only be considered better if lesion contrast improves without foreground consistency, non-mask stability, or repeated-sampling diversity collapsing.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_sample_args(items: list[str]) -> dict[str, Path]:
    sample_map = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--sample must be formatted as stage=path, got: {item}")
        stage, path = item.split("=", 1)
        sample_map[stage.strip()] = Path(path.strip())
    return sample_map


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare generated samples across steps.")
    parser.add_argument("--sample", action="append", required=True, help="stage=sample_dir, e.g. step10=path")
    parser.add_argument("--reference", action="append", default=[], help="optional stage=reference_sample_dir")
    parser.add_argument("--output-dir", type=Path, default=Path("code/step_12_lesion_aware_latent_diffusion/evaluation/step10_step11_step12"))
    return parser


def main() -> None:
    args = make_parser().parse_args()
    sample_map = parse_sample_args(args.sample)
    reference_map = parse_sample_args(args.reference) if args.reference else {}
    out_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    diversities = []
    for stage, sample_dir in sample_map.items():
        stage_rows, stage_div = evaluate_stage(stage, sample_dir, reference_map.get(stage))
        rows.extend(stage_rows)
        diversities.append(stage_div)
    summary = summarize(rows, diversities)
    write_csv(out_dir / "sample_metrics.csv", rows)
    write_csv(out_dir / "diversity_metrics.csv", diversities)
    write_json(out_dir / "comparison_summary.json", summary)
    write_report(out_dir / "comparison_report.md", summary, sample_map)
    print(f"[done] comparison: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
