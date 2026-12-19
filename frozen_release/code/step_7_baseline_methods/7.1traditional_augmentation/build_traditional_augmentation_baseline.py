#!/usr/bin/env python
"""Step 7.1 baseline: traditional paired augmentation for BONBID-HIE.

This script creates a reproducible traditional augmentation baseline for
lesion-conditioned neonatal brain MRI experiments. It applies paired spatial
transforms to image and lesion mask, applies intensity-only transforms to the
image, and writes QC reports that check whether augmented samples remain
reasonable.

Do not use this baseline as a generative model. Its purpose is to test whether
ordinary augmentation is enough to address limited injured-brain samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

np = None
ndimage = None
nib = None


DEFAULT_DATA_ROOT = Path("data-new/BONBID_HIE")
DEFAULT_STEP6_OUTPUT_DIR = Path("code/step_6_lesion_prior_modeling/outputs")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


@dataclass
class Case:
    subject_id: str
    image_path: Path
    mask_path: Path
    split: str
    image_type: str
    volume_group: str = ""
    injury_severity: str = ""
    pattern: str = ""


@dataclass
class AugmentationPlan:
    subject_id: str
    variant_id: int
    seed: int
    flip_x: int
    flip_y: int
    flip_z: int
    rotate_xy_deg: float
    rotate_xz_deg: float
    rotate_yz_deg: float
    scale: float
    elastic_alpha: float
    elastic_sigma: float
    intensity_shift: float
    noise_std: float
    blur_sigma: float
    gamma: float


def ensure_dependencies() -> None:
    global np, ndimage, nib
    missing = []
    try:
        import numpy as _np
    except ImportError:
        missing.append("numpy")
    try:
        from scipy import ndimage as _ndimage
    except ImportError:
        missing.append("scipy")
    try:
        import nibabel as _nib
    except ImportError:
        missing.append("nibabel")
    if missing:
        packages = " ".join(missing)
        raise RuntimeError(f"Missing dependencies: {packages}. Install with: pip install {packages}")
    np = _np
    ndimage = _ndimage
    nib = _nib


def normalize_path_text(path_text: str) -> str:
    return path_text.strip().strip('"').replace("\\", "/")


def resolve_path(path_text: str, data_root: Path) -> Path:
    path = Path(normalize_path_text(path_text))
    candidates = [path]
    if not path.is_absolute():
        candidates.extend([Path.cwd() / path, data_root / path, data_root.parent.parent / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_step6_features(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path)
    return {row["subject_id"]: row for row in rows if row.get("subject_id")}


def load_cases(data_root: Path, step6_output_dir: Path, include_no_lesion: bool) -> list[Case]:
    metadata_rows = read_csv(data_root / "metadata.csv")
    if not metadata_rows:
        raise RuntimeError(f"metadata.csv not found or empty under {data_root}")

    features = load_step6_features(step6_output_dir / "lesion_case_features.csv")
    cases: list[Case] = []
    for row in metadata_rows:
        subject_id = row.get("subject_id", "").strip()
        image_text = row.get("image_path", "").strip()
        mask_text = row.get("mask_path", "").strip()
        if not subject_id or not image_text or not mask_text:
            continue

        feature = features.get(subject_id, {})
        volume_group = feature.get("volume_group", "")
        if volume_group == "no_lesion" and not include_no_lesion:
            continue

        image_path = resolve_path(image_text, data_root)
        mask_path = resolve_path(mask_text, data_root)
        if not image_path.exists() or not mask_path.exists():
            continue

        cases.append(
            Case(
                subject_id=subject_id,
                image_path=image_path,
                mask_path=mask_path,
                split=row.get("split", "").strip(),
                image_type=row.get("image_type", "").strip() or "ADC",
                volume_group=volume_group,
                injury_severity=feature.get("injury_severity", ""),
                pattern=feature.get("pattern", ""),
            )
        )
    return cases


def center_crop_or_pad(data: np.ndarray, target_shape: tuple[int, int, int], pad_value: float) -> np.ndarray:
    result = data
    for axis, target in enumerate(target_shape):
        size = result.shape[axis]
        if size > target:
            start = (size - target) // 2
            end = start + target
            slices = [slice(None)] * 3
            slices[axis] = slice(start, end)
            result = result[tuple(slices)]
        elif size < target:
            before = (target - size) // 2
            after = target - size - before
            pad_width = [(0, 0), (0, 0), (0, 0)]
            pad_width[axis] = (before, after)
            result = np.pad(result, pad_width, mode="constant", constant_values=pad_value)
    return result


def robust_body_mask(image: np.ndarray) -> np.ndarray:
    finite = np.isfinite(image)
    nonzero = finite & (np.abs(image) > 1e-6)
    if int(nonzero.sum()) > 0:
        return nonzero
    return finite


def apply_flip(data: np.ndarray, plan: AugmentationPlan) -> np.ndarray:
    result = data
    for axis, do_flip in enumerate((plan.flip_x, plan.flip_y, plan.flip_z)):
        if do_flip:
            result = np.flip(result, axis=axis)
    return result


def apply_rotation(data: np.ndarray, plan: AugmentationPlan, order: int) -> np.ndarray:
    result = data
    rotation_steps = [
        (plan.rotate_xy_deg, (0, 1)),
        (plan.rotate_xz_deg, (0, 2)),
        (plan.rotate_yz_deg, (1, 2)),
    ]
    for angle, axes in rotation_steps:
        if abs(angle) > 1e-6:
            result = ndimage.rotate(result, angle=angle, axes=axes, reshape=False, order=order, mode="constant", cval=0.0)
    return result


def apply_scaling(data: np.ndarray, plan: AugmentationPlan, order: int, target_shape: tuple[int, int, int]) -> np.ndarray:
    if abs(plan.scale - 1.0) < 1e-6:
        return data
    scaled = ndimage.zoom(data, zoom=(plan.scale, plan.scale, plan.scale), order=order)
    return center_crop_or_pad(scaled, target_shape, pad_value=0.0)


def smooth_random_field(rng: np.random.Generator, shape: tuple[int, int, int], alpha: float, sigma: float) -> list[np.ndarray]:
    fields = []
    for _ in range(3):
        noise = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)
        field = ndimage.gaussian_filter(noise, sigma=sigma, mode="reflect") * alpha
        fields.append(field)
    return fields


def apply_elastic_with_fields(data: np.ndarray, fields: list[np.ndarray] | None, order: int) -> np.ndarray:
    if fields is None:
        return data
    dx, dy, dz = fields
    grid = np.meshgrid(
        np.arange(data.shape[0], dtype=np.float32),
        np.arange(data.shape[1], dtype=np.float32),
        np.arange(data.shape[2], dtype=np.float32),
        indexing="ij",
    )
    coords = [grid[0] + dx, grid[1] + dy, grid[2] + dz]
    return ndimage.map_coordinates(data, coords, order=order, mode="constant", cval=0.0)


def apply_spatial_transforms(
    image: np.ndarray,
    mask: np.ndarray,
    plan: AugmentationPlan,
) -> tuple[np.ndarray, np.ndarray]:
    target_shape = image.shape
    rng = np.random.default_rng(plan.seed)

    aug_image = apply_flip(image, plan)
    aug_mask = apply_flip(mask, plan)

    aug_image = apply_rotation(aug_image, plan, order=1)
    aug_mask = apply_rotation(aug_mask, plan, order=0)

    aug_image = apply_scaling(aug_image, plan, order=1, target_shape=target_shape)
    aug_mask = apply_scaling(aug_mask, plan, order=0, target_shape=target_shape)

    elastic_fields = None
    if plan.elastic_alpha > 0 and plan.elastic_sigma > 0:
        elastic_fields = smooth_random_field(rng, target_shape, plan.elastic_alpha, plan.elastic_sigma)
    aug_image = apply_elastic_with_fields(aug_image, elastic_fields, order=1)
    aug_mask = apply_elastic_with_fields(aug_mask, elastic_fields, order=0)

    aug_mask = (aug_mask > 0.5).astype(np.uint8)
    return aug_image.astype(np.float32), aug_mask


def apply_intensity_transforms(image: np.ndarray, plan: AugmentationPlan) -> np.ndarray:
    rng = np.random.default_rng(plan.seed + 1000003)
    result = image.astype(np.float32).copy()
    body = robust_body_mask(result)
    values = result[body]
    if values.size == 0:
        return result

    std = float(np.std(values))
    if std <= 1e-6 or not math.isfinite(std):
        std = 1.0

    if abs(plan.intensity_shift) > 1e-8:
        result[body] = result[body] + plan.intensity_shift * std

    if plan.gamma > 0 and abs(plan.gamma - 1.0) > 1e-8:
        values = result[body]
        lo = float(np.percentile(values, 1))
        hi = float(np.percentile(values, 99))
        if hi > lo:
            clipped = np.clip(result[body], lo, hi)
            normalized = (clipped - lo) / (hi - lo)
            result[body] = np.power(normalized, plan.gamma) * (hi - lo) + lo

    if plan.noise_std > 0:
        result[body] = result[body] + rng.normal(0.0, plan.noise_std * std, size=int(body.sum()))

    if plan.blur_sigma > 0:
        blurred = ndimage.gaussian_filter(result, sigma=plan.blur_sigma)
        result[body] = blurred[body]

    return result.astype(np.float32)


def make_plan_for_case(
    subject_id: str,
    variant_id: int,
    base_seed: int,
    args: argparse.Namespace,
) -> AugmentationPlan:
    seed = base_seed + stable_subject_int(subject_id) * 1009 + variant_id * 9176
    rng = random.Random(seed)
    return AugmentationPlan(
        subject_id=subject_id,
        variant_id=variant_id,
        seed=seed,
        flip_x=int(rng.random() < args.flip_x_prob),
        flip_y=int(rng.random() < args.flip_y_prob),
        flip_z=int(rng.random() < args.flip_z_prob),
        rotate_xy_deg=rng.uniform(-args.max_rotation_deg, args.max_rotation_deg),
        rotate_xz_deg=rng.uniform(-args.max_rotation_deg, args.max_rotation_deg),
        rotate_yz_deg=rng.uniform(-args.max_rotation_deg, args.max_rotation_deg),
        scale=rng.uniform(args.min_scale, args.max_scale),
        elastic_alpha=rng.uniform(0.0, args.elastic_alpha),
        elastic_sigma=args.elastic_sigma,
        intensity_shift=rng.uniform(-args.max_intensity_shift_std, args.max_intensity_shift_std),
        noise_std=rng.uniform(0.0, args.max_noise_std),
        blur_sigma=rng.uniform(0.0, args.max_blur_sigma),
        gamma=rng.uniform(args.min_gamma, args.max_gamma),
    )


def stable_subject_int(subject_id: str) -> int:
    value = 0
    for char in subject_id:
        value = (value * 131 + ord(char)) % 1_000_000_007
    return value


def plan_to_row(plan: AugmentationPlan) -> dict[str, Any]:
    return {
        "subject_id": plan.subject_id,
        "variant_id": plan.variant_id,
        "seed": plan.seed,
        "flip_x": plan.flip_x,
        "flip_y": plan.flip_y,
        "flip_z": plan.flip_z,
        "rotate_xy_deg": plan.rotate_xy_deg,
        "rotate_xz_deg": plan.rotate_xz_deg,
        "rotate_yz_deg": plan.rotate_yz_deg,
        "scale": plan.scale,
        "elastic_alpha": plan.elastic_alpha,
        "elastic_sigma": plan.elastic_sigma,
        "intensity_shift": plan.intensity_shift,
        "noise_std": plan.noise_std,
        "blur_sigma": plan.blur_sigma,
        "gamma": plan.gamma,
    }


def row_to_plan(row: dict[str, str]) -> AugmentationPlan:
    return AugmentationPlan(
        subject_id=row["subject_id"],
        variant_id=int(row["variant_id"]),
        seed=int(row["seed"]),
        flip_x=int(row["flip_x"]),
        flip_y=int(row["flip_y"]),
        flip_z=int(row["flip_z"]),
        rotate_xy_deg=float(row["rotate_xy_deg"]),
        rotate_xz_deg=float(row["rotate_xz_deg"]),
        rotate_yz_deg=float(row["rotate_yz_deg"]),
        scale=float(row["scale"]),
        elastic_alpha=float(row["elastic_alpha"]),
        elastic_sigma=float(row["elastic_sigma"]),
        intensity_shift=float(row["intensity_shift"]),
        noise_std=float(row["noise_std"]),
        blur_sigma=float(row["blur_sigma"]),
        gamma=float(row["gamma"]),
    )


def generate_plans(cases: list[Case], args: argparse.Namespace) -> list[AugmentationPlan]:
    plans = []
    for case in cases:
        for variant_id in range(1, args.variants_per_case + 1):
            plans.append(make_plan_for_case(case.subject_id, variant_id, args.seed, args))
    return plans


def load_or_create_plans(cases: list[Case], args: argparse.Namespace) -> list[AugmentationPlan]:
    plan_path = args.output_dir / "augmentation_plan.csv"
    if args.reuse_plan and plan_path.exists():
        return [row_to_plan(row) for row in read_csv(plan_path)]
    return generate_plans(cases, args)


def save_nifti_like(data: np.ndarray, reference_img: Any, path: Path, dtype: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = reference_img.header.copy()
    img = nib.Nifti1Image(data.astype(dtype), reference_img.affine, header)
    img.set_data_dtype(dtype)
    nib.save(img, str(path))


def finite_stats(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean": math.nan, "std": math.nan, "p01": math.nan, "p50": math.nan, "p99": math.nan}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p01": float(np.percentile(values, 1)),
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
    }


def component_count(mask: np.ndarray) -> int:
    structure = np.ones((3, 3, 3), dtype=np.uint8)
    _, count = ndimage.label(mask > 0, structure=structure)
    return int(count)


def compute_metrics(image: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    body = robust_body_mask(image)
    stats = finite_stats(image[body])
    unique_labels = sorted(int(x) for x in np.unique(mask))
    lesion_voxels = int((mask > 0).sum())
    return {
        "shape": "x".join(str(x) for x in image.shape),
        "finite_ratio": float(np.isfinite(image).mean()),
        "body_voxels": int(body.sum()),
        "image_mean": stats["mean"],
        "image_std": stats["std"],
        "image_p01": stats["p01"],
        "image_p50": stats["p50"],
        "image_p99": stats["p99"],
        "mask_unique_labels": "|".join(str(x) for x in unique_labels),
        "lesion_voxels": lesion_voxels,
        "lesion_components": component_count(mask),
        "mask_is_binary": int(set(unique_labels).issubset({0, 1})),
    }


def qc_row(
    case: Case,
    plan: AugmentationPlan,
    original_metrics: dict[str, Any],
    augmented_metrics: dict[str, Any],
    image_path: Path,
    mask_path: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    original_lesion = max(1, int(original_metrics["lesion_voxels"]))
    augmented_lesion = int(augmented_metrics["lesion_voxels"])
    volume_ratio = augmented_lesion / original_lesion

    original_std = float(original_metrics["image_std"])
    augmented_std = float(augmented_metrics["image_std"])
    std_ratio = augmented_std / original_std if original_std > 1e-8 else math.nan

    issues = []
    if augmented_metrics["finite_ratio"] < args.min_finite_ratio:
        issues.append("nonfinite_image_values")
    if not augmented_metrics["mask_is_binary"]:
        issues.append("mask_not_binary")
    if augmented_lesion <= 0:
        issues.append("empty_augmented_mask")
    if volume_ratio < args.min_lesion_volume_ratio or volume_ratio > args.max_lesion_volume_ratio:
        issues.append("lesion_volume_ratio_out_of_range")
    if math.isfinite(std_ratio) and (std_ratio < args.min_image_std_ratio or std_ratio > args.max_image_std_ratio):
        issues.append("image_std_ratio_out_of_range")
    if original_metrics["shape"] != augmented_metrics["shape"]:
        issues.append("shape_changed")

    return {
        "subject_id": case.subject_id,
        "variant_id": plan.variant_id,
        "image_path": str(image_path).replace("\\", "/"),
        "mask_path": str(mask_path).replace("\\", "/"),
        "original_lesion_voxels": original_metrics["lesion_voxels"],
        "augmented_lesion_voxels": augmented_metrics["lesion_voxels"],
        "lesion_volume_ratio": volume_ratio,
        "original_components": original_metrics["lesion_components"],
        "augmented_components": augmented_metrics["lesion_components"],
        "original_image_std": original_metrics["image_std"],
        "augmented_image_std": augmented_metrics["image_std"],
        "image_std_ratio": std_ratio,
        "finite_ratio": augmented_metrics["finite_ratio"],
        "mask_unique_labels": augmented_metrics["mask_unique_labels"],
        "qc_pass": int(not issues),
        "qc_issues": ";".join(issues),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_qc_markdown(path: Path, qc_rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    total = len(qc_rows)
    passed = sum(int(row["qc_pass"]) for row in qc_rows)
    issue_counts: dict[str, int] = {}
    for row in qc_rows:
        for issue in str(row["qc_issues"]).split(";"):
            if issue:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1

    lines = [
        "# Traditional Augmentation QC Report",
        "",
        "This report checks whether paired image/mask augmentation produced scientifically usable baseline samples.",
        "",
        "## QC Thresholds",
        "",
        f"- lesion_volume_ratio: {args.min_lesion_volume_ratio} to {args.max_lesion_volume_ratio}",
        f"- image_std_ratio: {args.min_image_std_ratio} to {args.max_image_std_ratio}",
        f"- finite_ratio >= {args.min_finite_ratio}",
        "",
        "## Summary",
        "",
        f"- total_augmented_samples: {total}",
        f"- qc_pass: {passed}",
        f"- qc_fail: {total - passed}",
        "",
        "## Issue Counts",
        "",
    ]
    if issue_counts:
        for issue, count in sorted(issue_counts.items()):
            lines.append(f"- {issue}: {count}")
    else:
        lines.append("- No QC issues.")

    lines.extend(["", "## Failed Samples", ""])
    failed = [row for row in qc_rows if not int(row["qc_pass"])]
    if not failed:
        lines.append("- None")
    for row in failed:
        lines.append(
            f"- subject={row['subject_id']} variant={row['variant_id']} issues={row['qc_issues']} "
            f"volume_ratio={float(row['lesion_volume_ratio']):.3f} std_ratio={float(row['image_std_ratio']):.3f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def metadata_row(case: Case, plan: AugmentationPlan, image_path: Path, mask_path: Path) -> dict[str, Any]:
    return {
        "dataset": "BONBID_HIE",
        "subject_id": f"{case.subject_id}_aug{plan.variant_id:02d}",
        "source_subject_id": case.subject_id,
        "variant_id": plan.variant_id,
        "split": case.split,
        "image_path": str(image_path).replace("\\", "/"),
        "mask_path": str(mask_path).replace("\\", "/"),
        "image_type": case.image_type,
        "mask_type": "lesion",
        "augmentation": "traditional",
        "volume_group": case.volume_group,
        "injury_severity": case.injury_severity,
        "pattern": case.pattern,
    }


def process_case(case: Case, plans: list[AugmentationPlan], args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reference_img = nib.load(str(case.image_path))
    image = np.asarray(reference_img.get_fdata(dtype=np.float32))
    mask_img = nib.load(str(case.mask_path))
    mask = np.asarray(mask_img.get_fdata(), dtype=np.float32)
    mask = (mask > 0.5).astype(np.uint8)

    original_metrics = compute_metrics(image, mask)
    metadata_rows = []
    qc_rows = []

    for plan in plans:
        aug_image, aug_mask = apply_spatial_transforms(image, mask, plan)
        aug_image = apply_intensity_transforms(aug_image, plan)
        aug_mask = (aug_mask > 0).astype(np.uint8)

        subject_name = f"{case.subject_id}_aug{plan.variant_id:02d}"
        image_path = args.output_dir / "images" / f"{subject_name}.nii.gz"
        mask_path = args.output_dir / "lesion_masks" / f"{subject_name}_lesion.nii.gz"

        if not args.dry_run:
            save_nifti_like(aug_image, reference_img, image_path, np.float32)
            save_nifti_like(aug_mask, mask_img, mask_path, np.uint8)

        augmented_metrics = compute_metrics(aug_image, aug_mask)
        metadata_rows.append(metadata_row(case, plan, image_path, mask_path))
        qc_rows.append(qc_row(case, plan, original_metrics, augmented_metrics, image_path, mask_path, args))

    return metadata_rows, qc_rows


def summarize_qc(qc_rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(qc_rows)
    passed = sum(int(row["qc_pass"]) for row in qc_rows)
    issue_counts: dict[str, int] = {}
    for row in qc_rows:
        for issue in str(row["qc_issues"]).split(";"):
            if issue:
                issue_counts[issue] = issue_counts.get(issue, 0) + 1
    return {
        "total_augmented_samples": total,
        "qc_pass": passed,
        "qc_fail": total - passed,
        "issue_counts": issue_counts,
    }


def run(args: argparse.Namespace) -> None:
    ensure_dependencies()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cases = load_cases(args.data_root, args.step6_output_dir, args.include_no_lesion)
    if args.limit > 0:
        cases = cases[: args.limit]
    if not cases:
        raise RuntimeError("No usable BONBID-HIE cases found for augmentation.")

    plans = load_or_create_plans(cases, args)
    plans_by_subject: dict[str, list[AugmentationPlan]] = {}
    for plan in plans:
        plans_by_subject.setdefault(plan.subject_id, []).append(plan)

    write_csv(args.output_dir / "augmentation_plan.csv", [plan_to_row(plan) for plan in plans])

    all_metadata_rows = []
    all_qc_rows = []
    for case in cases:
        case_plans = plans_by_subject.get(case.subject_id, [])
        metadata_rows, qc_rows = process_case(case, case_plans, args)
        all_metadata_rows.extend(metadata_rows)
        all_qc_rows.extend(qc_rows)

    write_csv(args.output_dir / "augmented_metadata.csv", all_metadata_rows)
    write_csv(args.output_dir / "qc_augmented_cases.csv", all_qc_rows)
    write_json(args.output_dir / "qc_summary.json", summarize_qc(all_qc_rows))
    write_qc_markdown(args.output_dir / "qc_report.md", all_qc_rows, args)
    print(f"[done] cases={len(cases)} augmented_samples={len(all_metadata_rows)} output={args.output_dir}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Step 7.1 traditional augmentation baseline for BONBID-HIE.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--step6-output-dir", type=Path, default=DEFAULT_STEP6_OUTPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--variants-per-case", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260615)
    parser.add_argument("--limit", type=int, default=0, help="Debug limit; 0 means all cases.")
    parser.add_argument("--dry-run", action="store_true", help="Create plan and QC in memory without writing NIfTI files.")
    parser.add_argument("--reuse-plan", action="store_true", help="Reuse output augmentation_plan.csv if it exists.")
    parser.add_argument("--include-no-lesion", action="store_true", help="Include no_lesion cases if present.")

    parser.add_argument("--flip-x-prob", type=float, default=0.5)
    parser.add_argument("--flip-y-prob", type=float, default=0.0)
    parser.add_argument("--flip-z-prob", type=float, default=0.0)
    parser.add_argument("--max-rotation-deg", type=float, default=10.0)
    parser.add_argument("--min-scale", type=float, default=0.90)
    parser.add_argument("--max-scale", type=float, default=1.10)
    parser.add_argument("--elastic-alpha", type=float, default=2.0)
    parser.add_argument("--elastic-sigma", type=float, default=8.0)
    parser.add_argument("--max-intensity-shift-std", type=float, default=0.15)
    parser.add_argument("--max-noise-std", type=float, default=0.05)
    parser.add_argument("--max-blur-sigma", type=float, default=0.7)
    parser.add_argument("--min-gamma", type=float, default=0.80)
    parser.add_argument("--max-gamma", type=float, default=1.25)

    parser.add_argument("--min-lesion-volume-ratio", type=float, default=0.65)
    parser.add_argument("--max-lesion-volume-ratio", type=float, default=1.35)
    parser.add_argument("--min-image-std-ratio", type=float, default=0.35)
    parser.add_argument("--max-image-std-ratio", type=float, default=3.00)
    parser.add_argument("--min-finite-ratio", type=float, default=1.0)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.variants_per_case < 1:
        raise ValueError("--variants-per-case must be >= 1")
    for name in ("flip_x_prob", "flip_y_prob", "flip_z_prob"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be between 0 and 1")
    if args.min_scale <= 0 or args.max_scale <= 0 or args.min_scale > args.max_scale:
        raise ValueError("Expected 0 < --min-scale <= --max-scale")
    if args.elastic_alpha < 0 or args.elastic_sigma < 0:
        raise ValueError("Elastic parameters must be non-negative")
    if args.min_gamma <= 0 or args.max_gamma <= 0 or args.min_gamma > args.max_gamma:
        raise ValueError("Expected 0 < --min-gamma <= --max-gamma")
    if args.min_lesion_volume_ratio <= 0 or args.min_lesion_volume_ratio > args.max_lesion_volume_ratio:
        raise ValueError("Invalid lesion volume ratio QC thresholds")


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    validate_args(args)
    run(args)


if __name__ == "__main__":
    main()
