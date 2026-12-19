#!/usr/bin/env python
"""Audit the actual NIfTI preprocessing contract before Step14D training."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def resolve_path(value: str) -> Path:
    raw = Path(str(value).strip().strip('"').replace("\\", "/"))
    for candidate in (raw, Path.cwd() / raw, REPO_ROOT / raw):
        if candidate.exists():
            return candidate.resolve()
    return raw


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
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distribution(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(Counter(str(row[key]) for row in rows).most_common())


def audit(args: argparse.Namespace) -> None:
    try:
        import nibabel as nib
    except ImportError as error:
        raise RuntimeError("Step14D preprocessing audit requires nibabel in the infants environment.") from error

    split_rows = {row["subject_id"]: row["split"] for row in read_csv(args.split_manifest)}
    metadata_rows = {row["subject_id"]: row for row in read_csv(args.metadata)}
    missing_metadata = sorted(set(split_rows) - set(metadata_rows))
    if missing_metadata:
        raise RuntimeError(f"Split subjects missing from metadata: {missing_metadata}")

    rows: list[dict[str, Any]] = []
    all_flags: list[str] = []
    selected_ids = sorted(split_rows)
    if args.max_cases > 0:
        selected_ids = selected_ids[: args.max_cases]
    for index, subject_id in enumerate(selected_ids, start=1):
        metadata = metadata_rows[subject_id]
        image_path = resolve_path(metadata["image_path"])
        mask_path = resolve_path(metadata["mask_path"])
        flags: list[str] = []
        if not image_path.exists() or not mask_path.exists():
            flags.append("missing_file")
            rows.append({
                "subject_id": subject_id, "split": split_rows[subject_id],
                "image_path": image_path, "mask_path": mask_path,
                "actual_shape": "", "actual_spacing": "", "axis_codes": "",
                "qform_code": "", "sform_code": "",
                "original_shape": metadata.get("original_shape", ""),
                "original_spacing": metadata.get("original_spacing", ""),
                "mask_shape_match": False, "mask_affine_match": False,
                "finite_fraction": math.nan, "intensity_min": math.nan,
                "intensity_p01": math.nan, "intensity_median": math.nan,
                "intensity_p99": math.nan, "intensity_max": math.nan,
                "mask_unique_count": "",
                "flags": ";".join(flags),
            })
            continue

        image = nib.load(str(image_path))
        mask = nib.load(str(mask_path))
        shape = tuple(int(value) for value in image.shape)
        mask_shape = tuple(int(value) for value in mask.shape)
        spacing = tuple(float(value) for value in image.header.get_zooms()[:3])
        axis_codes = "".join(value or "?" for value in nib.aff2axcodes(image.affine))
        mask_shape_match = shape == mask_shape
        mask_affine_match = bool(np.allclose(image.affine, mask.affine, atol=args.affine_tolerance, rtol=0.0))
        if len(shape) != 3:
            flags.append("image_not_3d")
        if shape[:3] != tuple(args.expected_shape):
            flags.append("unexpected_actual_shape")
        if not np.allclose(spacing, tuple(args.expected_spacing), atol=args.spacing_tolerance, rtol=0.0):
            flags.append("unexpected_actual_spacing")
        if not mask_shape_match:
            flags.append("mask_shape_mismatch")
        if not mask_affine_match:
            flags.append("mask_affine_mismatch")
        if axis_codes != args.expected_axis_codes:
            flags.append("unexpected_axis_codes")
        if not np.isfinite(image.affine).all() or abs(float(np.linalg.det(image.affine[:3, :3]))) < 1e-8:
            flags.append("invalid_affine")

        array = np.asarray(image.dataobj, dtype=np.float32)
        finite_mask = np.isfinite(array)
        finite = array[finite_mask]
        finite_fraction = float(finite_mask.mean())
        if finite_fraction < 1.0:
            flags.append("nonfinite_intensity")
        if finite.size == 0:
            percentiles = [math.nan] * 5
            flags.append("no_finite_intensity")
        else:
            percentiles = [float(value) for value in np.percentile(finite, [0, 1, 50, 99, 100])]
            if percentiles[-1] <= percentiles[0]:
                flags.append("constant_intensity")
        mask_values = np.asarray(mask.dataobj)
        if not np.isfinite(mask_values).all():
            flags.append("nonfinite_mask")
        unique_mask = np.unique(mask_values)
        if unique_mask.size > args.max_mask_unique_values:
            flags.append("mask_not_discrete")

        row = {
            "subject_id": subject_id,
            "split": split_rows[subject_id],
            "image_path": image_path,
            "mask_path": mask_path,
            "actual_shape": "x".join(map(str, shape)),
            "actual_spacing": "x".join(f"{value:.6g}" for value in spacing),
            "axis_codes": axis_codes,
            "qform_code": int(image.header["qform_code"]),
            "sform_code": int(image.header["sform_code"]),
            "original_shape": metadata.get("original_shape", ""),
            "original_spacing": metadata.get("original_spacing", ""),
            "mask_shape_match": mask_shape_match,
            "mask_affine_match": mask_affine_match,
            "finite_fraction": finite_fraction,
            "intensity_min": percentiles[0],
            "intensity_p01": percentiles[1],
            "intensity_median": percentiles[2],
            "intensity_p99": percentiles[3],
            "intensity_max": percentiles[4],
            "mask_unique_count": int(unique_mask.size),
            "flags": ";".join(flags),
        }
        rows.append(row)
        all_flags.extend(flags)
        print(f"[audit] {index}/{len(selected_ids)} subject={subject_id} flags={row['flags'] or 'none'}", flush=True)

    split_counts = dict(Counter(row["split"] for row in rows))
    full_fixed_split = split_counts == {"train": 56, "val": 10, "test": 16}
    expected_shape_text = "x".join(map(str, args.expected_shape))
    expected_spacing_text = "x".join(f"{value:.6g}" for value in args.expected_spacing)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "case_count": len(rows),
        "split_counts": split_counts,
        "full_fixed_split": full_fixed_split,
        "expected_shape": args.expected_shape,
        "expected_spacing": args.expected_spacing,
        "expected_axis_codes": args.expected_axis_codes,
        "actual_shape_distribution": distribution(rows, "actual_shape"),
        "actual_spacing_distribution": distribution(rows, "actual_spacing"),
        "axis_code_distribution": distribution(rows, "axis_codes"),
        "original_shape_distribution": distribution(rows, "original_shape"),
        "original_spacing_distribution": distribution(rows, "original_spacing"),
        "flag_counts": dict(Counter(all_flags).most_common()),
        "clean_case_count": sum(not row["flags"] for row in rows),
        "image_mask_shape_match_count": sum(bool(row["mask_shape_match"]) for row in rows),
        "image_mask_affine_match_count": sum(bool(row["mask_affine_match"]) for row in rows),
        "decision": {
            "isotropic_64_latent_allowed": full_fixed_split and all(row["actual_shape"] == expected_shape_text and "unexpected_actual_spacing" not in str(row["flags"]) and row["axis_codes"] == args.expected_axis_codes and bool(row["mask_shape_match"]) and bool(row["mask_affine_match"]) and float(row["finite_fraction"]) == 1.0 for row in rows),
            "note": "This checks array/affine consistency. It cannot prove that interpolated thick-slice data contain true through-plane detail or that ADC units are harmonized.",
        },
    }
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "preprocessing_case_audit.csv", rows)
    write_json(output_dir / "preprocessing_audit_summary.json", summary)
    lines = [
        "# Step14D Preprocessing Contract Audit", "",
        f"- Cases: {len(rows)}", f"- Split counts: {split_counts}",
        f"- Expected processed spacing: {expected_spacing_text}",
        f"- Clean cases: {summary['clean_case_count']}",
        f"- Image/mask affine matches: {summary['image_mask_affine_match_count']}/{len(rows)}",
        f"- Isotropic 64 latent allowed by structural checks: {summary['decision']['isotropic_64_latent_allowed']}",
        "", "## Actual distributions", "",
        f"- Shapes: {summary['actual_shape_distribution']}",
        f"- Spacings: {summary['actual_spacing_distribution']}",
        f"- Axis codes: {summary['axis_code_distribution']}",
        f"- Flags: {summary['flag_counts']}",
        "", "## Interpretation", "",
        "Proceed to isotropic 64^3 latent training only when all processed images are 128^3 with a common axis convention and image/mask affines match. Absolute ADC unit harmonization requires a separate domain audit; percentile normalization does not preserve physical ADC scale.",
    ]
    (output_dir / "preprocessing_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] Step14D preprocessing audit: {output_dir}", flush=True)
    if not summary["decision"]["isotropic_64_latent_allowed"]:
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit actual NIfTI preprocessing before Step14D.")
    result.add_argument("--metadata", type=Path, default=REPO_ROOT / "data-new/BONBID_HIE/metadata.csv")
    result.add_argument("--split-manifest", type=Path, default=REPO_ROOT / "code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv")
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/audit/preprocessing_contract")
    result.add_argument("--expected-shape", type=int, nargs=3, default=(128, 128, 128))
    result.add_argument("--expected-spacing", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    result.add_argument("--spacing-tolerance", type=float, default=1e-4)
    result.add_argument("--expected-axis-codes", default="RAS")
    result.add_argument("--affine-tolerance", type=float, default=1e-4)
    result.add_argument("--max-mask-unique-values", type=int, default=16)
    result.add_argument("--max-cases", type=int, default=0)
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
