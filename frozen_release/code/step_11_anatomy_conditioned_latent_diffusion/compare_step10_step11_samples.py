#!/usr/bin/env python
"""Quantitatively compare Step 10 and Step 11 generated samples."""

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


def load_config(sample_dir: Path) -> dict[str, Any]:
    return json.loads((sample_dir / "sampling_config.json").read_text(encoding="utf-8-sig"))


def load_images(sample_dir: Path) -> list[np.ndarray]:
    paths = sorted((sample_dir / "generated_mri").glob("*.nii.gz"))
    if not paths:
        raise FileNotFoundError(f"No generated MRI files found under {sample_dir / 'generated_mri'}")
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
    if lesion_path:
        lesion = center_crop_or_pad((read_nifti(lesion_path) > 0).astype(np.float32), target_shape) > 0
    else:
        lesion = np.zeros(target_shape, dtype=bool)
    if image_path:
        image = center_crop_or_pad(read_nifti(image_path).astype(np.float32), target_shape)
        foreground = foreground_from_volume(image)
    else:
        foreground = np.ones(target_shape, dtype=bool)
    return lesion, foreground


def sample_rows(stage: str, sample_dir: Path, reference_dir: Path | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    images = load_images(sample_dir)
    target_shape = images[0].shape
    mask_source = reference_dir or sample_dir
    lesion_mask, foreground_mask = load_reference_masks(mask_source, target_shape)
    rows = []
    for index, arr in enumerate(images):
        finite = np.isfinite(arr)
        foreground_values = arr[foreground_mask & finite]
        background_values = arr[(~foreground_mask) & finite]
        lesion_values = arr[lesion_mask & finite]
        nonlesion_fg_values = arr[(foreground_mask & ~lesion_mask) & finite]
        generated_fg = foreground_from_volume(arr)
        foreground_intersection = np.logical_and(generated_fg, foreground_mask).sum()
        foreground_union = np.logical_or(generated_fg, foreground_mask).sum()
        rows.append(
            {
                "stage": stage,
                "sample_dir": sample_dir.name,
                "sample_index": index,
                "finite_fraction": float(finite.mean()),
                "foreground_dice_proxy": float(2 * foreground_intersection / max(generated_fg.sum() + foreground_mask.sum(), 1)),
                "foreground_iou_proxy": float(foreground_intersection / max(foreground_union, 1)),
                "foreground_mean": float(foreground_values.mean()) if foreground_values.size else math.nan,
                "background_mean": float(background_values.mean()) if background_values.size else math.nan,
                "foreground_minus_background": float(foreground_values.mean() - background_values.mean()) if foreground_values.size and background_values.size else math.nan,
                "lesion_mean": float(lesion_values.mean()) if lesion_values.size else math.nan,
                "nonlesion_foreground_mean": float(nonlesion_fg_values.mean()) if nonlesion_fg_values.size else math.nan,
                "lesion_minus_nonlesion_foreground": float(lesion_values.mean() - nonlesion_fg_values.mean()) if lesion_values.size and nonlesion_fg_values.size else math.nan,
                "nonmask_std": float(nonlesion_fg_values.std()) if nonlesion_fg_values.size else math.nan,
                "global_mean": float(arr[finite].mean()),
                "global_std": float(arr[finite].std()),
            }
        )
    stack = np.stack(images, axis=0)
    diversity = {
        "stage": stage,
        "sample_dir": sample_dir.name,
        "voxelwise_std_global": float(stack.std(axis=0).mean()),
        "voxelwise_std_foreground": float(stack.std(axis=0)[foreground_mask].mean()) if foreground_mask.any() else math.nan,
        "voxelwise_std_lesion": float(stack.std(axis=0)[lesion_mask].mean()) if lesion_mask.any() else math.nan,
        "voxelwise_std_nonlesion_foreground": float(stack.std(axis=0)[foreground_mask & ~lesion_mask].mean()) if (foreground_mask & ~lesion_mask).any() else math.nan,
    }
    return rows, diversity


def summarize(rows: list[dict[str, Any]], diversities: list[dict[str, Any]]) -> dict[str, Any]:
    stages = sorted({row["stage"] for row in rows})
    summary = {}
    metrics = [
        "foreground_dice_proxy",
        "foreground_iou_proxy",
        "foreground_minus_background",
        "lesion_minus_nonlesion_foreground",
        "nonmask_std",
        "global_std",
    ]
    for stage in stages:
        selected = [row for row in rows if row["stage"] == stage]
        div = [row for row in diversities if row["stage"] == stage]
        summary[stage] = {
            metric: {
                "mean": float(np.nanmean([row[metric] for row in selected])),
                "std": float(np.nanstd([row[metric] for row in selected])),
            }
            for metric in metrics
        }
        if div:
            for key, value in div[0].items():
                if key not in {"stage", "sample_dir"}:
                    summary[stage][key] = value
    if "step10" in summary and "step11" in summary:
        summary["delta_step11_minus_step10"] = {}
        for metric in metrics:
            summary["delta_step11_minus_step10"][metric] = (
                summary["step11"][metric]["mean"] - summary["step10"][metric]["mean"]
            )
        for metric in ["voxelwise_std_global", "voxelwise_std_foreground", "voxelwise_std_lesion", "voxelwise_std_nonlesion_foreground"]:
            summary["delta_step11_minus_step10"][metric] = summary["step11"].get(metric, math.nan) - summary["step10"].get(metric, math.nan)
    return summary


def write_report(path: Path, summary: dict[str, Any], args: argparse.Namespace) -> None:
    lines = [
        "# Step 10 vs Step 11 Sample Comparison",
        "",
        f"- created_at: {datetime.now().isoformat(timespec='seconds')}",
        f"- step10_dir: `{args.step10_dir}`",
        f"- step11_dir: `{args.step11_dir}`",
        "",
        "## Key Metrics",
        "",
    ]
    for stage in ["step10", "step11"]:
        if stage not in summary:
            continue
        s = summary[stage]
        lines.extend(
            [
                f"### {stage}",
                "",
                f"- foreground_dice_proxy mean: {s['foreground_dice_proxy']['mean']:.6f}",
                f"- lesion_minus_nonlesion_foreground mean: {s['lesion_minus_nonlesion_foreground']['mean']:.6f}",
                f"- nonmask_std mean: {s['nonmask_std']['mean']:.6f}",
                f"- voxelwise_std_global: {s.get('voxelwise_std_global', math.nan):.6f}",
                f"- voxelwise_std_foreground: {s.get('voxelwise_std_foreground', math.nan):.6f}",
                "",
            ]
        )
    if "delta_step11_minus_step10" in summary:
        d = summary["delta_step11_minus_step10"]
        lines.extend(
            [
                "## Delta: Step 11 - Step 10",
                "",
                f"- foreground_dice_proxy: {d['foreground_dice_proxy']:.6f}",
                f"- lesion_minus_nonlesion_foreground: {d['lesion_minus_nonlesion_foreground']:.6f}",
                f"- nonmask_std: {d['nonmask_std']:.6f}",
                f"- voxelwise_std_global: {d['voxelwise_std_global']:.6f}",
                f"- voxelwise_std_foreground: {d['voxelwise_std_foreground']:.6f}",
                "",
            ]
        )
    lines.extend(
        [
            "## Caution",
            "",
            "These are proxy metrics computed from generated MRI intensities and reference masks.",
            "They should be interpreted together with visual QC rather than used as standalone proof of clinical controllability.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare Step 10 and Step 11 generated samples.")
    parser.add_argument("--step10-dir", type=Path, required=True)
    parser.add_argument("--step11-dir", type=Path, required=True)
    parser.add_argument("--step10-reference-dir", type=Path, default=None)
    parser.add_argument("--step11-reference-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/outputs/evaluation/step10_vs_step11"),
    )
    return parser


def main() -> None:
    args = make_parser().parse_args()
    output_dir = args.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows10, div10 = sample_rows("step10", args.step10_dir, args.step10_reference_dir)
    rows11, div11 = sample_rows("step11", args.step11_dir, args.step11_reference_dir)
    rows = rows10 + rows11
    diversities = [div10, div11]
    summary = summarize(rows, diversities)
    write_csv(output_dir / "sample_metrics.csv", rows)
    write_csv(output_dir / "diversity_metrics.csv", diversities)
    write_json(output_dir / "comparison_summary.json", summary)
    write_report(output_dir / "comparison_report.md", summary, args)
    print(f"[done] comparison report: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
