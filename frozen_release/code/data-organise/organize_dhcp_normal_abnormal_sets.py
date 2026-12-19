#!/usr/bin/env python
"""Create separate normal/abnormal dHCP-style folders.

Default input:

    E:/organized data dhcp/
        image/ or images/
        normal/
        abnormal/

Default output:

    E:/organized_data_dhcp_split/
        normal/
            dHCP/
                images/
                tissue_masks/
                metadata.csv
        abnormal/
            dHCP/
                images/
                tissue_masks/
                metadata.csv

The script is copy-only. It never deletes, moves, renames, or modifies files
under the source directory.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from dataclasses import dataclass
from pathlib import Path


MEDICAL_EXTS = (".nii.gz", ".nii", ".mha", ".mhd")
GROUPS = ("normal", "abnormal")
DEFAULT_SOURCE_ROOT = Path("E:/organized data dhcp")
SOURCE_ROOT_CANDIDATES = (
    DEFAULT_SOURCE_ROOT,
    Path("E:/organized_data_dhcp"),
    Path("E:/organized_data/dHCP"),
    Path("E:/organized_data/dhcp"),
    Path("E:/organized data/dHCP"),
    Path("E:/organized data/dhcp"),
)


@dataclass(frozen=True)
class Case:
    group: str
    subject_id: str
    image: Path
    mask: Path | None


def is_appledouble_file(path: Path) -> bool:
    return path.name.startswith("._")


def medical_suffix(path: Path) -> str:
    name = path.name.lower()
    for suffix in MEDICAL_EXTS:
        if name.endswith(suffix):
            return suffix
    return path.suffix


def strip_medical_suffix(name: str) -> str:
    lower = name.lower()
    for suffix in MEDICAL_EXTS:
        if lower.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def is_medical_file(path: Path) -> bool:
    lower = path.name.lower()
    return path.is_file() and not is_appledouble_file(path) and any(lower.endswith(ext) for ext in MEDICAL_EXTS)


def looks_like_mask(path: Path) -> bool:
    text = strip_medical_suffix(path.name).lower()
    return any(
        token in text
        for token in (
            "desc-drawem",
            "dseg",
            "tissue",
            "mask",
            "seg",
            "label",
            "labels",
            "segmentation",
        )
    )


def parse_subject_id(path: Path) -> str:
    text = str(path).replace("\\", "/")
    sub = re.search(r"(sub-[A-Za-z0-9]+)", text)
    ses = re.search(r"(ses-[A-Za-z0-9]+)", text)
    if sub and ses:
        return f"{sub.group(1)}_{ses.group(1)}"

    stem = strip_medical_suffix(path.name)
    cleaned = re.sub(r"^(dHCP|dhcp|normal|abnormal)[_-]+", "", stem, flags=re.I)
    cleaned = re.sub(r"(_|-)?(desc-restore|T2w|t2w)$", "", cleaned, flags=re.I)
    cleaned = re.sub(
        r"(_|-)?(desc-drawem87|desc-drawem9|space-T2w|space-t2w|dseg|tissue|mask|seg|label|labels)$",
        "",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", cleaned).strip("_-")
    if not cleaned:
        raise ValueError(f"Cannot parse subject ID from filename: {path}")
    return cleaned


def collect_medical_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    if root.is_file():
        return [root] if is_medical_file(root) else []
    return sorted(path for path in root.rglob("*") if is_medical_file(path))


def index_files(files: list[Path]) -> dict[str, Path]:
    indexed: dict[str, Path] = {}
    for path in files:
        subject_id = parse_subject_id(path)
        indexed.setdefault(subject_id, path)
    return indexed


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def path_from_metadata(value: str, metadata_path: Path) -> Path | None:
    value = value.strip()
    if not value:
        return None
    path = Path(value)
    if path.exists():
        return path
    candidate = metadata_path.parent / path
    if candidate.exists():
        return candidate
    return path


def cases_from_group_metadata(source_root: Path, group: str) -> list[Case]:
    metadata_path = source_root / group / "metadata.csv"
    if not metadata_path.exists():
        return []
    cases: list[Case] = []
    for row in read_csv(metadata_path):
        subject_id = row.get("subject_id", "").strip()
        image = path_from_metadata(row.get("image_path", ""), metadata_path)
        mask = path_from_metadata(row.get("mask_path", ""), metadata_path)
        if not subject_id and image is not None:
            subject_id = parse_subject_id(image)
        if not subject_id or image is None:
            continue
        cases.append(Case(group=group, subject_id=subject_id, image=image, mask=mask))
    return cases


def find_existing_dirs(source_root: Path, names: tuple[str, ...]) -> list[Path]:
    hits: list[Path] = []
    for name in names:
        candidate = source_root / name
        if candidate.exists() and candidate.is_dir():
            hits.append(candidate)
    return hits


def discover_cases(source_root: Path) -> tuple[list[Case], list[str]]:
    metadata_cases: list[Case] = []
    for group in GROUPS:
        metadata_cases.extend(cases_from_group_metadata(source_root, group))
    if metadata_cases:
        warnings: list[str] = []
        for case in metadata_cases:
            if not case.image.exists():
                warnings.append(f"[missing metadata image] group={case.group} subject_id={case.subject_id}: {case.image}")
            if case.mask is not None and not case.mask.exists():
                warnings.append(f"[missing metadata mask] group={case.group} subject_id={case.subject_id}: {case.mask}")
        return [case for case in metadata_cases if case.image.exists()], warnings

    image_dirs = find_existing_dirs(source_root, ("image", "images"))
    shared_image_files: list[Path] = []
    for image_dir in image_dirs:
        shared_image_files.extend(path for path in collect_medical_files(image_dir) if not looks_like_mask(path))
    shared_images = index_files(shared_image_files)

    cases: list[Case] = []
    warnings: list[str] = []
    for group in GROUPS:
        group_root = source_root / group
        if not group_root.exists():
            warnings.append(f"[missing group folder] {group_root}")
            continue

        group_files = collect_medical_files(group_root)
        group_images = index_files([path for path in group_files if not looks_like_mask(path)])
        group_masks = index_files([path for path in group_files if looks_like_mask(path)])
        subject_ids = sorted(set(group_images) | set(group_masks))
        if not subject_ids:
            warnings.append(f"[empty group folder] no medical files found in {group_root}")
            continue

        for subject_id in subject_ids:
            image = group_images.get(subject_id) or shared_images.get(subject_id)
            mask = group_masks.get(subject_id)
            if image is None:
                warnings.append(f"[skip missing image] group={group} subject_id={subject_id}")
                continue
            cases.append(Case(group=group, subject_id=subject_id, image=image, mask=mask))

    return cases, warnings


def copy_atomic(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists() and dst.stat().st_size == src.stat().st_size and not overwrite:
        return
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Output exists with different size; use --overwrite to replace: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(src, tmp)
    if tmp.stat().st_size != src.stat().st_size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Copied file size mismatch: {src} -> {dst}")
    tmp.replace(dst)


def write_metadata(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "subject_id",
        "group",
        "split",
        "image_path",
        "mask_path",
        "image_type",
        "mask_type",
        "source_image_path",
        "source_mask_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def has_expected_source_layout(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    has_group = any((path / group).is_dir() for group in GROUPS)
    has_images = any((path / name).is_dir() for name in ("image", "images"))
    return has_group and has_images


def nearby_e_drive_candidates() -> list[Path]:
    drive = Path("E:/")
    if not drive.exists():
        return []
    candidates: list[Path] = []
    for path in sorted(item for item in drive.iterdir() if item.is_dir()):
        text = path.name.lower().replace("_", " ")
        if "dhcp" in text or "organized" in text:
            candidates.append(path)
        for child in sorted(item for item in path.iterdir() if item.is_dir()):
            child_text = child.name.lower().replace("_", " ")
            if "dhcp" in child_text:
                candidates.append(child)
    return candidates


def resolve_source_root(requested: Path) -> Path:
    if requested.exists():
        return requested

    if requested == DEFAULT_SOURCE_ROOT:
        for candidate in SOURCE_ROOT_CANDIDATES:
            if has_expected_source_layout(candidate):
                print(f"[auto source] using existing source root: {candidate}")
                return candidate

    nearby = nearby_e_drive_candidates()
    nearby_text = "\n".join(f"  - {path}" for path in nearby[:20])
    hint = f"\nNearby E: candidates:\n{nearby_text}" if nearby_text else ""
    raise FileNotFoundError(f"Source root does not exist: {requested.resolve()}{hint}")


def assert_safe_paths(source_root: Path, out_root: Path) -> None:
    source = source_root.resolve()
    output = out_root.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source root does not exist: {source}")
    try:
        output.relative_to(source)
    except ValueError:
        return
    raise RuntimeError(f"Refusing to write output inside source root: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split E: dHCP data into normal and abnormal dHCP folders.")
    parser.add_argument("--source-root", type=Path, default=Path("E:/organized data dhcp"))
    parser.add_argument("--out-root", type=Path, default=Path("E:/organized_data_dhcp_split"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Scan and print planned copies without writing files.")
    parser.add_argument("--limit", type=int, default=0, help="Optional test limit per run; 0 means all cases.")
    args = parser.parse_args()

    args.source_root = resolve_source_root(args.source_root)
    assert_safe_paths(args.source_root, args.out_root)
    cases, warnings = discover_cases(args.source_root)
    if args.limit > 0:
        cases = cases[: args.limit]

    by_group = {group: [case for case in cases if case.group == group] for group in GROUPS}
    print(f"[source] {args.source_root}")
    print(f"[output] {args.out_root}")
    for group in GROUPS:
        with_masks = sum(1 for case in by_group[group] if case.mask is not None)
        print(f"[scan] {group}: cases={len(by_group[group])}, with_tissue_masks={with_masks}")
    for warning in warnings:
        print(warning)

    if args.dry_run:
        for case in cases[:10]:
            print(f"[plan] {case.group} {case.subject_id}: image={case.image.name}, mask={case.mask.name if case.mask else ''}")
        if len(cases) > 10:
            print(f"[plan] ... {len(cases) - 10} more cases")
        return

    for group in GROUPS:
        rows: list[dict[str, str]] = []
        group_root = args.out_root / group / "dHCP"
        image_dir = group_root / "images"
        mask_dir = group_root / "tissue_masks"
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        for index, case in enumerate(by_group[group], start=1):
            image_ext = medical_suffix(case.image)
            mask_ext = medical_suffix(case.mask) if case.mask is not None else ""
            dst_image = image_dir / f"dHCP_{case.subject_id}{image_ext}"
            dst_mask = mask_dir / f"dHCP_{case.subject_id}_tissue{mask_ext}" if case.mask is not None else None

            print(f"[copy {group} {index}/{len(by_group[group])}] {case.subject_id}")
            copy_atomic(case.image, dst_image, args.overwrite)
            if case.mask is not None and dst_mask is not None:
                copy_atomic(case.mask, dst_mask, args.overwrite)

            rows.append(
                {
                    "dataset": "dHCP",
                    "subject_id": case.subject_id,
                    "group": group,
                    "split": "all",
                    "image_path": str(dst_image).replace("\\", "/"),
                    "mask_path": "" if dst_mask is None else str(dst_mask).replace("\\", "/"),
                    "image_type": "T2w",
                    "mask_type": "tissue",
                    "source_image_path": str(case.image).replace("\\", "/"),
                    "source_mask_path": "" if case.mask is None else str(case.mask).replace("\\", "/"),
                }
            )

        write_metadata(group_root / "metadata.csv", rows)
        print(f"[metadata] {group_root / 'metadata.csv'}")

    print("[done] created normal and abnormal dHCP-style datasets")


if __name__ == "__main__":
    main()
