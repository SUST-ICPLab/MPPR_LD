#!/usr/bin/env python
"""Evaluate whether counterfactual differences localize to changed lesions."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import struct
from datetime import datetime
from itertools import combinations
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


def resolve_path(path_text: str, cwd: Path) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    for candidate in [path, cwd / path]:
        if candidate.exists():
            return candidate
    return None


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


def foreground_from_volume(volume: np.ndarray, percentile: float = 10.0) -> np.ndarray:
    finite = np.nan_to_num(volume.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return finite > np.percentile(finite, percentile)


def load_config(sample_dir: Path) -> dict[str, Any]:
    config_path = sample_dir / "sampling_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"sampling_config.json not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8-sig"))


def load_images(sample_dir: Path) -> list[np.ndarray]:
    image_paths = sorted((sample_dir / "generated_mri").glob("*.nii.gz"))
    if not image_paths:
        raise FileNotFoundError(f"No generated MRI files found in {sample_dir / 'generated_mri'}")
    return [read_nifti(path) for path in image_paths]


def lesion_mask_from_metadata(row: dict[str, Any], target_shape: tuple[int, int, int], cwd: Path) -> np.ndarray:
    lesion_index = row.get("lesion_index")
    if lesion_index is None:
        return np.zeros(target_shape, dtype=bool)
    lesion_meta = row.get("lesion_metadata") or {}
    mask_path = resolve_path(str(lesion_meta.get("mask_path", "")), cwd)
    if mask_path is None:
        return np.zeros(target_shape, dtype=bool)
    return center_crop_or_pad((read_nifti(mask_path) > 0).astype(np.float32), target_shape) > 0


def foreground_mask_from_metadata(row: dict[str, Any], target_shape: tuple[int, int, int], cwd: Path) -> np.ndarray:
    foreground_meta = row.get("foreground_metadata") or {}
    image_path = resolve_path(str(foreground_meta.get("image_path", "")), cwd)
    if image_path is None:
        return np.ones(target_shape, dtype=bool)
    return foreground_from_volume(center_crop_or_pad(read_nifti(image_path), target_shape))


def binary_erode_once(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    result = np.ones_like(mask, dtype=bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                result &= padded[
                    1 + dx : 1 + dx + mask.shape[0],
                    1 + dy : 1 + dy + mask.shape[1],
                    1 + dz : 1 + dz + mask.shape[2],
                ]
    return result


def foreground_boundary_and_interior(foreground: np.ndarray, erosions: int = 2) -> tuple[np.ndarray, np.ndarray]:
    interior = foreground.astype(bool)
    for _ in range(max(erosions, 0)):
        interior = binary_erode_once(interior)
    boundary = foreground.astype(bool) & ~interior
    return boundary, interior


def comparison_type(a: dict[str, Any], b: dict[str, Any]) -> str:
    same_foreground = a.get("foreground_index") == b.get("foreground_index")
    same_lesion = a.get("lesion_index") == b.get("lesion_index")
    if same_foreground and not same_lesion:
        return "same_foreground_different_lesion"
    if same_lesion and not same_foreground:
        return "same_lesion_different_foreground"
    if same_foreground and same_lesion:
        return "duplicate_condition"
    return "mixed_foreground_and_lesion"


def evaluate_pair(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    meta_a: dict[str, Any],
    meta_b: dict[str, Any],
    cwd: Path,
) -> dict[str, Any]:
    target_shape = arr_a.shape
    lesion_a = lesion_mask_from_metadata(meta_a, target_shape, cwd)
    lesion_b = lesion_mask_from_metadata(meta_b, target_shape, cwd)
    foreground_a = foreground_mask_from_metadata(meta_a, target_shape, cwd)
    foreground_b = foreground_mask_from_metadata(meta_b, target_shape, cwd)
    foreground = foreground_a & foreground_b
    foreground_boundary, foreground_interior = foreground_boundary_and_interior(foreground)
    lesion_union = lesion_a | lesion_b
    nonlesion_foreground = foreground & ~lesion_union
    nonlesion_interior = foreground_interior & ~lesion_union
    nonlesion_boundary = foreground_boundary & ~lesion_union
    finite = np.isfinite(arr_a) & np.isfinite(arr_b)
    abs_diff = np.abs(arr_a - arr_b)
    foreground_finite = foreground & finite
    lesion_finite = lesion_union & finite
    nonlesion_finite = nonlesion_foreground & finite
    nonlesion_interior_finite = nonlesion_interior & finite
    nonlesion_boundary_finite = nonlesion_boundary & finite
    lesion_abs = float(abs_diff[lesion_finite].mean()) if lesion_finite.any() else math.nan
    nonlesion_abs = float(abs_diff[nonlesion_finite].mean()) if nonlesion_finite.any() else math.nan
    nonlesion_interior_abs = float(abs_diff[nonlesion_interior_finite].mean()) if nonlesion_interior_finite.any() else math.nan
    nonlesion_boundary_abs = float(abs_diff[nonlesion_boundary_finite].mean()) if nonlesion_boundary_finite.any() else math.nan
    foreground_abs_sum = float(abs_diff[foreground_finite].sum()) if foreground_finite.any() else math.nan
    lesion_abs_sum = float(abs_diff[lesion_finite].sum()) if lesion_finite.any() else math.nan
    nonlesion_interior_abs_sum = float(abs_diff[nonlesion_interior_finite].sum()) if nonlesion_interior_finite.any() else math.nan
    return {
        "pair_id": meta_a.get("pair_id"),
        "comparison_type": comparison_type(meta_a, meta_b),
        "variant_a": meta_a.get("variant_name"),
        "variant_b": meta_b.get("variant_name"),
        "foreground_index_a": meta_a.get("foreground_index"),
        "foreground_index_b": meta_b.get("foreground_index"),
        "lesion_index_a": meta_a.get("lesion_index"),
        "lesion_index_b": meta_b.get("lesion_index"),
        "repeat_index": meta_a.get("repeat_index"),
        "global_abs_change": float(abs_diff[finite].mean()) if finite.any() else math.nan,
        "foreground_abs_change": float(abs_diff[foreground_finite].mean()) if foreground_finite.any() else math.nan,
        "lesion_union_abs_change": lesion_abs,
        "nonlesion_foreground_abs_change": nonlesion_abs,
        "nonlesion_interior_abs_change": nonlesion_interior_abs,
        "nonlesion_boundary_abs_change": nonlesion_boundary_abs,
        "localization_ratio": float(lesion_abs / max(nonlesion_abs, 1e-8)) if math.isfinite(lesion_abs) and math.isfinite(nonlesion_abs) else math.nan,
        "interior_localization_ratio": float(lesion_abs / max(nonlesion_interior_abs, 1e-8)) if math.isfinite(lesion_abs) and math.isfinite(nonlesion_interior_abs) else math.nan,
        "boundary_to_interior_ratio": float(nonlesion_boundary_abs / max(nonlesion_interior_abs, 1e-8)) if math.isfinite(nonlesion_boundary_abs) and math.isfinite(nonlesion_interior_abs) else math.nan,
        "lesion_focus_fraction": float(lesion_abs_sum / max(foreground_abs_sum, 1e-8)) if math.isfinite(lesion_abs_sum) and math.isfinite(foreground_abs_sum) else math.nan,
        "lesion_vs_interior_change_fraction": float(lesion_abs_sum / max(lesion_abs_sum + nonlesion_interior_abs_sum, 1e-8))
        if math.isfinite(lesion_abs_sum) and math.isfinite(nonlesion_interior_abs_sum)
        else math.nan,
        "lesion_union_voxels": int(lesion_union.sum()),
        "foreground_voxels": int(foreground.sum()),
        "nonlesion_interior_voxels": int(nonlesion_interior.sum()),
        "nonlesion_boundary_voxels": int(nonlesion_boundary.sum()),
        "lesion_union_fraction_of_foreground": float(lesion_union.sum() / max(foreground.sum(), 1)),
    }


def nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else math.nan


def nanstd(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanstd(arr)) if np.isfinite(arr).any() else math.nan


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [
        "global_abs_change",
        "foreground_abs_change",
        "lesion_union_abs_change",
        "nonlesion_foreground_abs_change",
        "nonlesion_interior_abs_change",
        "nonlesion_boundary_abs_change",
        "localization_ratio",
        "interior_localization_ratio",
        "boundary_to_interior_ratio",
        "lesion_focus_fraction",
        "lesion_vs_interior_change_fraction",
        "lesion_union_fraction_of_foreground",
    ]
    summary: dict[str, Any] = {"created_at": datetime.now().isoformat(timespec="seconds"), "num_pairwise_comparisons": len(rows)}
    for ctype in sorted({row["comparison_type"] for row in rows}):
        selected = [row for row in rows if row["comparison_type"] == ctype]
        summary[ctype] = {
            "count": len(selected),
            **{metric: {"mean": nanmean([row[metric] for row in selected]), "std": nanstd([row[metric] for row in selected])} for metric in metrics},
        }
    primary = summary.get("same_foreground_different_lesion", {})
    if primary:
        ratio = primary.get("localization_ratio", {}).get("mean", math.nan)
        focus = primary.get("lesion_focus_fraction", {}).get("mean", math.nan)
        volume_fraction = primary.get("lesion_union_fraction_of_foreground", {}).get("mean", math.nan)
        interior_ratio = primary.get("interior_localization_ratio", {}).get("mean", math.nan)
        boundary_ratio = primary.get("boundary_to_interior_ratio", {}).get("mean", math.nan)
        summary["interpretation_flags"] = {
            "lesion_change_exceeds_nonlesion_change": bool(math.isfinite(ratio) and ratio > 1.0),
            "lesion_change_exceeds_nonlesion_interior_change": bool(math.isfinite(interior_ratio) and interior_ratio > 1.0),
            "focus_exceeds_volume_fraction": bool(math.isfinite(focus) and math.isfinite(volume_fraction) and focus > volume_fraction),
            "boundary_change_is_present": bool(math.isfinite(boundary_ratio) and boundary_ratio > 1.25),
            "primary_localization_ratio": ratio,
            "primary_interior_localization_ratio": interior_ratio,
            "primary_boundary_to_interior_ratio": boundary_ratio,
            "primary_lesion_focus_fraction": focus,
            "primary_lesion_volume_fraction": volume_fraction,
        }
    return summary


def write_report(path: Path, sample_dir: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Step 13 Counterfactual Evaluation",
        "",
        f"- created_at: {summary.get('created_at')}",
        f"- sample_dir: `{sample_dir}`",
        f"- pairwise_comparisons: {summary.get('num_pairwise_comparisons')}",
        "",
        "## Primary Test",
        "",
        "The main test is `same_foreground_different_lesion`: foreground/anatomy is fixed and only the lesion channel changes.",
        "",
    ]
    for ctype in ["same_foreground_different_lesion", "same_lesion_different_foreground", "mixed_foreground_and_lesion"]:
        if ctype not in summary:
            continue
        item = summary[ctype]
        lines.extend(
            [
                f"## {ctype}",
                "",
                f"- count: {item['count']}",
                f"- lesion_union_abs_change: {item['lesion_union_abs_change']['mean']:.6f}",
                f"- nonlesion_foreground_abs_change: {item['nonlesion_foreground_abs_change']['mean']:.6f}",
                f"- nonlesion_interior_abs_change: {item['nonlesion_interior_abs_change']['mean']:.6f}",
                f"- nonlesion_boundary_abs_change: {item['nonlesion_boundary_abs_change']['mean']:.6f}",
                f"- localization_ratio: {item['localization_ratio']['mean']:.6f}",
                f"- interior_localization_ratio: {item['interior_localization_ratio']['mean']:.6f}",
                f"- boundary_to_interior_ratio: {item['boundary_to_interior_ratio']['mean']:.6f}",
                f"- lesion_focus_fraction: {item['lesion_focus_fraction']['mean']:.6f}",
                f"- lesion_vs_interior_change_fraction: {item['lesion_vs_interior_change_fraction']['mean']:.6f}",
                f"- lesion_union_fraction_of_foreground: {item['lesion_union_fraction_of_foreground']['mean']:.6f}",
                "",
            ]
        )
    flags = summary.get("interpretation_flags", {})
    if flags:
        lines.extend(
            [
                "## Interpretation Flags",
                "",
                f"- lesion_change_exceeds_nonlesion_change: {flags.get('lesion_change_exceeds_nonlesion_change')}",
                f"- lesion_change_exceeds_nonlesion_interior_change: {flags.get('lesion_change_exceeds_nonlesion_interior_change')}",
                f"- focus_exceeds_volume_fraction: {flags.get('focus_exceeds_volume_fraction')}",
                f"- boundary_change_is_present: {flags.get('boundary_change_is_present')}",
                "",
                "A scientifically useful result should have localization_ratio > 1, interior_localization_ratio > 1, and lesion_focus_fraction greater than the lesion volume fraction.",
                "If boundary_change_is_present is true, report that visual differences are not perfectly localized and include boundary/global residuals.",
                "Use this as synthetic counterfactual evidence only, not real causal evidence.",
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate(args: argparse.Namespace) -> None:
    sample_dir = args.sample_dir
    config = load_config(sample_dir)
    metadata = config.get("condition_metadata") or []
    images = load_images(sample_dir)
    if len(metadata) != len(images):
        raise RuntimeError(f"Metadata count {len(metadata)} does not match image count {len(images)}.")
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(metadata):
        groups.setdefault(str(row.get("pair_id")), []).append(index)
    rows = []
    for pair_id, indices in groups.items():
        if len(indices) < 2:
            continue
        for i, j in combinations(indices, 2):
            row = evaluate_pair(images[i], images[j], metadata[i], metadata[j], Path.cwd())
            row["sample_index_a"] = i
            row["sample_index_b"] = j
            row["pair_id"] = pair_id
            rows.append(row)
    summary = summarize(rows)
    output_dir = args.output_dir or Path("code/step_13_counterfactual_sampling/evaluation") / sample_dir.name
    write_csv(output_dir / "counterfactual_pair_metrics.csv", rows)
    write_json(output_dir / "counterfactual_summary.json", summary)
    write_report(output_dir / "counterfactual_report.md", sample_dir, summary)
    print(f"[done] Step 13 evaluation: {output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Step 13 counterfactual samples.")
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
