#!/usr/bin/env python
"""Validate Stage 2 preprocessed NIfTI data.

The validator is read-only. It checks metadata, image/mask pairing, NIfTI
readability, shape, spacing, orientation, finite values, intensity ranges, and
mask label sanity. Reports are written to reports/preprocess_validation/ by
default.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

np = None
nib = None


DATASETS = ("BONBID_HIE", "dHCP", "FeTA")
MASK_DIRS = {
    "BONBID_HIE": "lesion_masks",
    "dHCP": "tissue_masks",
    "FeTA": "tissue_masks",
}
DEFAULT_REPORT_DIR = Path("reports/preprocess_validation")


@dataclass
class ValidationIssue:
    level: str
    dataset: str
    group: str
    subject_id: str
    check: str
    message: str
    path: str = ""


@dataclass
class Case:
    dataset: str
    group: str
    subject_id: str
    split: str
    image_path: Path
    mask_path: Path | None
    image_type: str
    mask_type: str


def ensure_dependencies() -> None:
    global np, nib
    missing = []
    try:
        import numpy as _np
    except ImportError:
        missing.append("numpy")
    try:
        import nibabel as _nib
    except ImportError:
        missing.append("nibabel")
    if missing:
        packages = " ".join(missing)
        raise RuntimeError(f"Missing dependencies: {packages}. Install with: pip install {packages}")
    np = _np
    nib = _nib


def choose_default_data_root() -> Path:
    preferred_outputs = (Path("data-new"), Path("processed_data"))
    for candidate in preferred_outputs:
        if candidate.exists():
            return candidate
    fallback = Path("code/data")
    if fallback.exists():
        return fallback
    return Path("data-new")


def has_nii_files(root: Path) -> bool:
    try:
        next(root.rglob("*.nii.gz"))
        return True
    except StopIteration:
        return False


def normalize_path_text(path_text: str) -> str:
    return path_text.strip().strip('"').replace("\\", "/")


def resolve_path(path_text: str, data_root: Path, dataset: str, role: str, group: str = "") -> Path:
    text = normalize_path_text(path_text)
    if not text:
        return Path()
    path = Path(text)
    if path.exists():
        return path

    candidates: list[Path] = []
    if not path.is_absolute():
        candidates.extend([path, data_root / path, data_root.parent / path])

    role_dir = "images" if role == "image" else MASK_DIRS.get(dataset, "masks")
    dataset_roots = []
    if group:
        dataset_roots.append(data_root / group / dataset)
    dataset_roots.append(data_root / dataset)

    names = [path.name]
    if dataset == "dHCP" and path.name.startswith("sub-"):
        names.append(f"dHCP_{path.name}")
    if dataset == "dHCP" and path.name.startswith("dHCP_sub-"):
        names.append(path.name.removeprefix("dHCP_"))

    for dataset_root in dataset_roots:
        for name in names:
            candidates.append(dataset_root / role_dir / name)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return path


def iter_dataset_roots(data_root: Path) -> list[tuple[str, str, Path]]:
    roots: list[tuple[str, str, Path]] = []
    for dataset in DATASETS:
        root = data_root / dataset
        if root.exists():
            roots.append(("", dataset, root))
    for group in ("normal", "abnormal"):
        for dataset in DATASETS:
            root = data_root / group / dataset
            if root.exists():
                roots.append((group, dataset, root))
    return roots


def load_cases(data_root: Path, include_inventory_without_metadata: bool) -> tuple[list[Case], list[ValidationIssue]]:
    cases: list[Case] = []
    issues: list[ValidationIssue] = []
    seen: set[tuple[str, str, str]] = set()

    for group, dataset, dataset_root in iter_dataset_roots(data_root):
        metadata_path = dataset_root / "metadata.csv"
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fields = set(reader.fieldnames or [])
                required = {"subject_id", "image_path"}
                missing = sorted(required - fields)
                if missing:
                    issues.append(
                        ValidationIssue(
                            "ERROR",
                            dataset,
                            group,
                            "",
                            "metadata_columns",
                            f"metadata.csv missing required columns: {', '.join(missing)}",
                            str(metadata_path),
                        )
                    )
                    continue
                for row_index, row in enumerate(reader, start=2):
                    subject_id = row.get("subject_id", "").strip()
                    image_text = row.get("image_path", "")
                    if not subject_id:
                        issues.append(
                            ValidationIssue("ERROR", dataset, group, "", "metadata_subject", f"row {row_index} has empty subject_id", str(metadata_path))
                        )
                        continue
                    if not image_text:
                        issues.append(
                            ValidationIssue("ERROR", dataset, group, subject_id, "metadata_image", f"row {row_index} has empty image_path", str(metadata_path))
                        )
                        continue
                    case_group = row.get("group", group).strip()
                    key = (case_group, dataset, subject_id)
                    if key in seen:
                        issues.append(
                            ValidationIssue("ERROR", dataset, case_group, subject_id, "duplicate_subject", "duplicate subject_id in metadata", str(metadata_path))
                        )
                    seen.add(key)
                    mask_text = row.get("mask_path", "").strip()
                    cases.append(
                        Case(
                            dataset=dataset,
                            group=case_group,
                            subject_id=subject_id,
                            split=row.get("split", "").strip(),
                            image_path=resolve_path(image_text, data_root, dataset, "image", case_group),
                            mask_path=None if not mask_text else resolve_path(mask_text, data_root, dataset, "mask", case_group),
                            image_type=row.get("image_type", "").strip(),
                            mask_type=row.get("mask_type", "").strip() or ("lesion" if dataset == "BONBID_HIE" else "tissue"),
                        )
                    )
            continue

        if include_inventory_without_metadata:
            cases.extend(inventory_cases(data_root, dataset, group, dataset_root))
        else:
            issues.append(
                ValidationIssue("ERROR", dataset, group, "", "metadata_exists", "metadata.csv not found", str(metadata_path))
            )

    if not cases and not issues:
        issues.append(ValidationIssue("ERROR", "", "", "", "data_root", "no dataset folders found", str(data_root)))
    return cases, issues


def inventory_cases(data_root: Path, dataset: str, group: str, dataset_root: Path) -> list[Case]:
    image_dir = dataset_root / "images"
    mask_dir = dataset_root / MASK_DIRS[dataset]
    cases: list[Case] = []
    for image_path in sorted(image_dir.glob("*.nii.gz")):
        subject_id = image_path.name.removesuffix(".nii.gz")
        mask_path = find_matching_mask(mask_dir, subject_id)
        cases.append(Case(dataset, group, subject_id, "", image_path, mask_path, "", "lesion" if dataset == "BONBID_HIE" else "tissue"))
    return cases


def find_matching_mask(mask_dir: Path, subject_id: str) -> Path | None:
    if not mask_dir.exists():
        return None
    simplified = subject_id.lower().replace("_adc", "").replace("_t2w", "").replace("_tissue", "").replace("_lesion", "")
    for path in sorted(mask_dir.glob("*.nii.gz")):
        name = path.name.lower().replace("_tissue", "").replace("_lesion", "")
        if simplified in name or subject_id.lower() in name:
            return path
    return None


def load_nifti(path: Path):
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32))
    return img, data


def spacing_of(img) -> tuple[float, float, float]:
    zooms = img.header.get_zooms()[:3]
    return tuple(float(x) for x in zooms)


def orientation_of(img) -> str:
    try:
        return "".join(nib.aff2axcodes(img.affine))
    except Exception:
        return "UNKNOWN"


def format_triplet(values: tuple[Any, Any, Any]) -> str:
    return "x".join(str(v) for v in values)


def nearly_equal_triplet(a: tuple[float, float, float], b: tuple[float, float, float], tol: float) -> bool:
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def image_stats(data) -> dict[str, str]:
    finite = np.isfinite(data)
    if not finite.any():
        return {
            "finite_ratio": "0",
            "nonzero_ratio": "0",
            "min": "nan",
            "max": "nan",
            "mean": "nan",
            "std": "nan",
            "p05": "nan",
            "p995": "nan",
        }
    values = data[finite]
    return {
        "finite_ratio": f"{float(finite.mean()):.6f}",
        "nonzero_ratio": f"{float((np.abs(data) > 1e-8).mean()):.6f}",
        "min": f"{float(values.min()):.6g}",
        "max": f"{float(values.max()):.6g}",
        "mean": f"{float(values.mean()):.6g}",
        "std": f"{float(values.std()):.6g}",
        "p05": f"{float(np.percentile(values, 0.5)):.6g}",
        "p995": f"{float(np.percentile(values, 99.5)):.6g}",
    }


def add_issue(
    issues: list[ValidationIssue],
    level: str,
    case: Case,
    check: str,
    message: str,
    path: Path | str = "",
) -> None:
    issues.append(ValidationIssue(level, case.dataset, case.group, case.subject_id, check, message, str(path)))


def validate_image(
    case: Case,
    expected_shape: tuple[int, int, int] | None,
    expected_spacing: tuple[float, float, float] | None,
    spacing_tol: float,
    expected_orientation: str,
    norm: str,
    issues: list[ValidationIssue],
) -> tuple[dict[str, str], Any | None, Any | None]:
    row = base_summary_row(case)
    row["image_path"] = str(case.image_path)

    if not case.image_path.exists():
        add_issue(issues, "ERROR", case, "image_exists", "image file does not exist", case.image_path)
        row["status"] = "ERROR"
        return row, None, None

    try:
        img, data = load_nifti(case.image_path)
    except Exception as exc:
        add_issue(issues, "ERROR", case, "image_read", f"failed to read NIfTI: {exc}", case.image_path)
        row["status"] = "ERROR"
        return row, None, None

    shape = tuple(int(x) for x in data.shape[:3])
    spacing = spacing_of(img)
    orientation = orientation_of(img)
    stats = image_stats(data)

    row.update(stats)
    row.update(
        {
            "shape": format_triplet(shape),
            "spacing": format_triplet(tuple(f"{x:.6g}" for x in spacing)),
            "orientation": orientation,
            "dtype": str(data.dtype),
            "status": "OK",
        }
    )

    if data.ndim != 3:
        add_issue(issues, "ERROR", case, "image_ndim", f"expected 3D image, got shape {data.shape}", case.image_path)
    if expected_shape is not None and shape != expected_shape:
        add_issue(issues, "ERROR", case, "image_shape", f"expected {format_triplet(expected_shape)}, got {format_triplet(shape)}", case.image_path)
    if expected_spacing is not None and not nearly_equal_triplet(spacing, expected_spacing, spacing_tol):
        add_issue(issues, "ERROR", case, "image_spacing", f"expected {format_triplet(expected_spacing)}, got {format_triplet(tuple(round(x, 6) for x in spacing))}", case.image_path)
    if expected_orientation and orientation != expected_orientation:
        add_issue(issues, "ERROR", case, "image_orientation", f"expected {expected_orientation}, got {orientation}", case.image_path)
    if float(stats["finite_ratio"]) < 1.0:
        add_issue(issues, "ERROR", case, "image_finite", f"finite_ratio={stats['finite_ratio']}", case.image_path)
    if float(stats["nonzero_ratio"]) < 0.001:
        add_issue(issues, "ERROR", case, "image_nonzero", f"image appears blank; nonzero_ratio={stats['nonzero_ratio']}", case.image_path)

    std = parse_float(stats["std"])
    mean = parse_float(stats["mean"])
    min_value = parse_float(stats["min"])
    max_value = parse_float(stats["max"])
    if std is not None and std < 1e-6:
        add_issue(issues, "ERROR", case, "image_variance", f"image has near-zero std={stats['std']}", case.image_path)
    if norm == "minmax":
        if min_value is not None and min_value < -1e-4:
            add_issue(issues, "WARN", case, "intensity_minmax", f"min is below 0: {stats['min']}", case.image_path)
        if max_value is not None and max_value > 1.0001:
            add_issue(issues, "WARN", case, "intensity_minmax", f"max is above 1: {stats['max']}", case.image_path)
    elif norm == "zscore":
        if mean is not None and abs(mean) > 0.5:
            add_issue(issues, "WARN", case, "intensity_zscore", f"mean is far from 0: {stats['mean']}", case.image_path)
        if std is not None and not (0.25 <= std <= 2.5):
            add_issue(issues, "WARN", case, "intensity_zscore", f"std is outside expected range: {stats['std']}", case.image_path)

    return row, img, data


def validate_mask(
    case: Case,
    image_img,
    image_data,
    max_mask_labels: int,
    spacing_tol: float,
    issues: list[ValidationIssue],
) -> dict[str, str]:
    row = {
        "dataset": case.dataset,
        "group": case.group,
        "subject_id": case.subject_id,
        "mask_path": "" if case.mask_path is None else str(case.mask_path),
        "mask_status": "not_expected" if case.mask_path is None else "OK",
        "mask_shape": "",
        "mask_spacing": "",
        "mask_orientation": "",
        "mask_unique_count": "",
        "mask_labels_preview": "",
        "mask_nonzero_voxels": "",
        "mask_nonzero_ratio": "",
    }
    if case.mask_path is None:
        if case.dataset == "BONBID_HIE":
            add_issue(issues, "ERROR", case, "mask_expected", "BONBID_HIE requires lesion masks")
            row["mask_status"] = "ERROR"
        return row
    if not case.mask_path.exists():
        add_issue(issues, "ERROR", case, "mask_exists", "mask file does not exist", case.mask_path)
        row["mask_status"] = "ERROR"
        return row

    try:
        mask_img, mask = load_nifti(case.mask_path)
    except Exception as exc:
        add_issue(issues, "ERROR", case, "mask_read", f"failed to read NIfTI: {exc}", case.mask_path)
        row["mask_status"] = "ERROR"
        return row

    mask_shape = tuple(int(x) for x in mask.shape[:3])
    mask_spacing = spacing_of(mask_img)
    mask_orientation = orientation_of(mask_img)
    finite = np.isfinite(mask)
    labels = np.unique(mask[finite]) if finite.any() else np.array([])
    nonzero = int(np.count_nonzero(mask))
    row.update(
        {
            "mask_shape": format_triplet(mask_shape),
            "mask_spacing": format_triplet(tuple(f"{x:.6g}" for x in mask_spacing)),
            "mask_orientation": mask_orientation,
            "mask_unique_count": str(int(labels.size)),
            "mask_labels_preview": "|".join(format_label(x) for x in labels[:20]),
            "mask_nonzero_voxels": str(nonzero),
            "mask_nonzero_ratio": f"{float(nonzero / mask.size):.6f}" if mask.size else "0",
        }
    )

    if image_data is not None and mask_shape != tuple(int(x) for x in image_data.shape[:3]):
        add_issue(issues, "ERROR", case, "mask_shape", f"mask shape {format_triplet(mask_shape)} differs from image shape {format_triplet(tuple(image_data.shape[:3]))}", case.mask_path)
    if image_img is not None and not nearly_equal_triplet(mask_spacing, spacing_of(image_img), spacing_tol):
        add_issue(issues, "ERROR", case, "mask_spacing", "mask spacing differs from image spacing", case.mask_path)
    if image_img is not None and not np.allclose(mask_img.affine, image_img.affine, atol=max(spacing_tol, 1e-5)):
        add_issue(issues, "WARN", case, "mask_affine", "mask affine differs from image affine", case.mask_path)
    if not finite.all():
        add_issue(issues, "ERROR", case, "mask_finite", "mask contains NaN or Inf", case.mask_path)
    if labels.size > max_mask_labels:
        add_issue(issues, "ERROR", case, "mask_labels", f"too many unique labels: {labels.size}", case.mask_path)
    if labels.size and not np.allclose(labels, np.rint(labels), atol=1e-4):
        add_issue(issues, "ERROR", case, "mask_integer", "mask contains non-integer labels", case.mask_path)
    if labels.size and float(labels.min()) < 0:
        add_issue(issues, "ERROR", case, "mask_negative", "mask contains negative labels", case.mask_path)

    is_lesion = case.dataset == "BONBID_HIE" or case.mask_type.lower() == "lesion"
    if is_lesion:
        allowed = {0, 1}
        rounded = {int(round(float(x))) for x in labels}
        if not rounded.issubset(allowed):
            add_issue(issues, "ERROR", case, "lesion_mask_binary", f"lesion mask labels should be 0/1, got {sorted(rounded)}", case.mask_path)
        if nonzero == 0:
            add_issue(issues, "WARN", case, "lesion_mask_empty", "lesion mask is empty", case.mask_path)

    return row


def format_label(value: float) -> str:
    if math.isclose(float(value), round(float(value)), abs_tol=1e-6):
        return str(int(round(float(value))))
    return f"{float(value):.6g}"


def parse_float(value: str) -> float | None:
    try:
        result = float(value)
    except ValueError:
        return None
    if not math.isfinite(result):
        return None
    return result


def base_summary_row(case: Case) -> dict[str, str]:
    return {
        "dataset": case.dataset,
        "group": case.group,
        "subject_id": case.subject_id,
        "split": case.split,
        "image_type": case.image_type,
        "mask_type": case.mask_type,
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(
    path: Path,
    data_root: Path,
    cases: list[Case],
    image_rows: list[dict[str, str]],
    mask_rows: list[dict[str, str]],
    issues: list[ValidationIssue],
    strict_failed: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    by_level = {"ERROR": 0, "WARN": 0}
    for issue in issues:
        by_level[issue.level] = by_level.get(issue.level, 0) + 1

    dataset_counts: dict[str, int] = {}
    for case in cases:
        key = case.dataset if not case.group else f"{case.group}/{case.dataset}"
        dataset_counts[key] = dataset_counts.get(key, 0) + 1

    lines = [
        "# Preprocessed Data Validation Report",
        "",
        f"- data_root: `{data_root}`",
        f"- cases: {len(cases)}",
        f"- errors: {by_level.get('ERROR', 0)}",
        f"- warnings: {by_level.get('WARN', 0)}",
        f"- result: {'FAILED' if strict_failed else 'PASSED'}",
        "",
        "## Dataset Counts",
        "",
    ]
    if dataset_counts:
        for name, count in sorted(dataset_counts.items()):
            lines.append(f"- {name}: {count}")
    else:
        lines.append("- none")

    lines.extend(["", "## Issue Preview", ""])
    if issues:
        for issue in issues[:50]:
            label = f"{issue.dataset}/{issue.subject_id}" if not issue.group else f"{issue.group}/{issue.dataset}/{issue.subject_id}"
            lines.append(f"- [{issue.level}] {label} `{issue.check}`: {issue.message}")
        if len(issues) > 50:
            lines.append(f"- ... {len(issues) - 50} more issues in validation_issues.csv")
    else:
        lines.append("- No issues found.")

    lines.extend(["", "## Output Files", ""])
    lines.append("- `validation_summary.csv`: image-level checks and intensity metrics")
    lines.append("- `validation_masks.csv`: mask-level checks and label metrics")
    lines.append("- `validation_issues.csv`: errors and warnings")
    lines.append("- `validation_summary.json`: machine-readable aggregate summary")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_json_summary(data_root: Path, cases: list[Case], issues: list[ValidationIssue]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for case in cases:
        key = case.dataset if not case.group else f"{case.group}/{case.dataset}"
        counts[key] = counts.get(key, 0) + 1
    return {
        "data_root": str(data_root),
        "case_count": len(cases),
        "dataset_counts": counts,
        "error_count": sum(1 for issue in issues if issue.level == "ERROR"),
        "warning_count": sum(1 for issue in issues if issue.level == "WARN"),
    }


def parse_triplet(values: list[str], cast) -> tuple[Any, Any, Any]:
    if len(values) != 3:
        raise argparse.ArgumentTypeError("Expected exactly 3 values.")
    return tuple(cast(v) for v in values)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate preprocessed NIfTI data produced by code/preprocess/preprocess_images.py.")
    parser.add_argument("--data-root", type=Path, default=None, help="Preprocessed output root. Defaults to data-new, processed_data, or code/data.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--expected-shape", nargs=3, default=("128", "128", "128"), help="Expected volume shape, or use --no-shape-check.")
    parser.add_argument("--no-shape-check", action="store_true")
    parser.add_argument("--expected-spacing", nargs=3, default=("1.0", "1.0", "1.0"), help="Expected voxel spacing, or use --no-spacing-check.")
    parser.add_argument("--no-spacing-check", action="store_true")
    parser.add_argument("--spacing-tol", type=float, default=1e-3)
    parser.add_argument("--expected-orientation", default="RAS", help="Expected axis orientation, empty string disables orientation check.")
    parser.add_argument("--norm", choices=["zscore", "minmax", "none"], default="zscore", help="Expected intensity normalization.")
    parser.add_argument("--max-mask-labels", type=int, default=256)
    parser.add_argument("--allow-inventory-without-metadata", action="store_true", help="Validate folders even if metadata.csv is missing.")
    parser.add_argument("--strict", action="store_true", help="Return non-zero on warnings as well as errors.")
    args = parser.parse_args()

    ensure_dependencies()
    data_root = args.data_root or choose_default_data_root()
    expected_shape = None if args.no_shape_check else parse_triplet(list(args.expected_shape), int)
    expected_spacing = None if args.no_spacing_check else parse_triplet(list(args.expected_spacing), float)

    issues: list[ValidationIssue] = []
    cases, load_issues = load_cases(data_root, args.allow_inventory_without_metadata)
    issues.extend(load_issues)

    image_rows: list[dict[str, str]] = []
    mask_rows: list[dict[str, str]] = []
    for case in cases:
        image_row, image_img, image_data = validate_image(
            case,
            expected_shape,
            expected_spacing,
            args.spacing_tol,
            args.expected_orientation,
            args.norm,
            issues,
        )
        image_rows.append(image_row)
        mask_rows.append(validate_mask(case, image_img, image_data, args.max_mask_labels, args.spacing_tol, issues))

    issue_rows = [issue.__dict__ for issue in issues]
    write_csv(args.out_dir / "validation_summary.csv", image_rows)
    write_csv(args.out_dir / "validation_masks.csv", mask_rows)
    write_csv(args.out_dir / "validation_issues.csv", issue_rows)
    summary = build_json_summary(data_root, cases, issues)
    (args.out_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    has_errors = summary["error_count"] > 0
    has_warnings = summary["warning_count"] > 0
    failed = has_errors or (args.strict and has_warnings)
    write_markdown_report(args.out_dir / "validation_report.md", data_root, cases, image_rows, mask_rows, issues, failed)

    print(f"[data_root] {data_root}")
    print(f"[cases] {summary['case_count']}")
    print(f"[errors] {summary['error_count']}")
    print(f"[warnings] {summary['warning_count']}")
    print(f"[report] {args.out_dir / 'validation_report.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        raise SystemExit(2)
