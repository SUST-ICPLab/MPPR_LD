#!/usr/bin/env python
"""Unify public neonatal/fetal MRI datasets into a common NIfTI layout.

This script only handles file organization and format conversion to .nii.gz.
It does not change orientation, spacing, intensity, crop size, or labels.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


IMAGE_EXTS = (".nii.gz", ".nii", ".mha", ".mhd")


@dataclass(frozen=True)
class Record:
    dataset: str
    subject_id: str
    split: str
    image: Path
    mask: Path | None
    image_type: str
    mask_type: str


def is_image_file(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(ext) for ext in IMAGE_EXTS)


def strip_medical_suffix(name: str) -> str:
    for suffix in (".nii.gz", ".nii", ".mha", ".mhd"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem


def ensure_layout(out_root: Path) -> None:
    for dataset, mask_dir in (
        ("BONBID_HIE", "lesion_masks"),
        ("dHCP", "tissue_masks"),
        ("FeTA", "tissue_masks"),
    ):
        (out_root / dataset / "images").mkdir(parents=True, exist_ok=True)
        (out_root / dataset / mask_dir).mkdir(parents=True, exist_ok=True)


def extract_zips(raw_root: Path, work_root: Path, names: Iterable[str]) -> None:
    work_root.mkdir(parents=True, exist_ok=True)
    for zip_name in names:
        zip_path = raw_root / zip_name
        target = work_root / zip_path.stem
        if not zip_path.exists() or target.exists():
            continue
        print(f"[extract] {zip_path} -> {target}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target)


def extract_zip_file(zip_path: Path, work_root: Path) -> None:
    target = work_root / zip_path.stem
    if not zip_path.exists() or target.exists():
        return
    work_root.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {zip_path} -> {target}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target)


def extract_bonbid_outer_zip(raw_root: Path, work_root: Path) -> None:
    """Extract Train/Val zips from an outer BONBID-HIE.zip, then unpack them."""
    outer_zip = raw_root if raw_root.is_file() else raw_root.with_suffix(".zip")
    if not outer_zip.exists():
        return

    work_root.mkdir(parents=True, exist_ok=True)
    wanted = {"BONBID2023_Train.zip", "BONBID2023_Val.zip"}
    print(f"[extract outer] {outer_zip} -> {work_root}")
    with zipfile.ZipFile(outer_zip) as outer:
        entries = {Path(item.filename).name: item for item in outer.infolist()}
        for name in wanted:
            if name not in entries:
                continue
            nested_zip = work_root / name
            if not nested_zip.exists():
                with outer.open(entries[name]) as src, nested_zip.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

    extract_zips(work_root, work_root, wanted)


def copy_or_convert_to_nii_gz(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists() and not overwrite:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)

    if src.name.lower().endswith(".nii.gz"):
        shutil.copy2(src, dst)
        return

    if src.suffix.lower() == ".nii":
        try:
            import nibabel as nib
        except ImportError as exc:
            raise RuntimeError("Converting .nii to .nii.gz requires nibabel.") from exc
        img = nib.load(str(src))
        nib.save(img, str(dst))
        return

    if src.suffix.lower() in {".mha", ".mhd"}:
        try:
            import SimpleITK as sitk
        except ImportError as exc:
            raise RuntimeError("Converting .mha/.mhd to .nii.gz requires SimpleITK.") from exc
        img = sitk.ReadImage(str(src))
        sitk.WriteImage(img, str(dst), True)
        return

    raise ValueError(f"Unsupported medical image format: {src}")


def convert_dicom_dir(src_dir: Path, dst: Path, overwrite: bool) -> None:
    if dst.exists() and not overwrite:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst.parent / f".{dst.name}.dcm2niix_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    try:
        cmd = [
            "dcm2niix",
            "-z",
            "y",
            "-f",
            dst.name.replace(".nii.gz", ""),
            "-o",
            str(tmp_dir),
            str(src_dir),
        ]
        subprocess.run(cmd, check=True)
        produced = sorted(tmp_dir.glob("*.nii.gz"))
        if not produced:
            raise RuntimeError(f"dcm2niix did not produce a .nii.gz file for {src_dir}")
        shutil.move(str(produced[0]), str(dst))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def write_metadata(path: Path, records: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "subject_id",
                "split",
                "image_path",
                "mask_path",
                "image_type",
                "mask_type",
            ],
        )
        writer.writeheader()
        for item in records:
            writer.writerow(
                {
                    "dataset": item.dataset,
                    "subject_id": item.subject_id,
                    "split": item.split,
                    "image_path": str(item.image).replace("\\", "/"),
                    "mask_path": "" if item.mask is None else str(item.mask).replace("\\", "/"),
                    "image_type": item.image_type,
                    "mask_type": item.mask_type,
                }
            )


def read_metadata(path: Path) -> list[Record]:
    if not path.exists():
        return []
    records: list[Record] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            records.append(
                Record(
                    dataset=row["dataset"],
                    subject_id=row["subject_id"],
                    split=row.get("split", "all"),
                    image=Path(row["image_path"]),
                    mask=None if not row.get("mask_path") else Path(row["mask_path"]),
                    image_type=row.get("image_type", "MRI"),
                    mask_type=row.get("mask_type", "mask"),
                )
            )
    return records


def find_first(root: Path, patterns: Iterable[str]) -> Path | None:
    for pattern in patterns:
        hits = sorted(root.rglob(pattern))
        if hits:
            return hits[0]
    return None


def find_existing_child(root: Path, *names: str) -> Path:
    for name in names:
        candidate = root / name
        if candidate.exists():
            return candidate
    return root / names[0]


def subject_from_bonbid_name(path: Path) -> str:
    stem = strip_medical_suffix(path.name)
    if "MGHNICU_" in stem:
        return stem.split("MGHNICU_", 1)[1].split("-VISIT", 1)[0].split("_lesion", 1)[0]
    return stem


def process_bonbid(raw_root: Path, out_root: Path, work_root: Path, overwrite: bool) -> list[Record]:
    extract_bonbid_outer_zip(raw_root, work_root)
    extract_zips(
        raw_root,
        work_root,
        ("BONBID2023_Train.zip", "BONBID2023_Val.zip"),
    )
    search_roots = [root for root in (raw_root, work_root) if root.exists()]
    images: list[tuple[str, Path]] = []
    for root in search_roots:
        for path in root.rglob("*ADC_ss*"):
            if is_image_file(path) and "1ADC_ss" in str(path):
                split = "val" if "val" in str(path).lower() else "train"
                images.append((split, path))

    records: list[Record] = []
    seen: set[str] = set()
    for split, src_img in sorted(images, key=lambda x: str(x[1])):
        sid = subject_from_bonbid_name(src_img)
        key = f"{split}:{sid}"
        if key in seen:
            continue
        seen.add(key)

        label = find_first(src_img.parents[1], (f"*{sid}*lesion*.mha", f"*{sid}*lesion*.nii*"))
        dst_img = out_root / "BONBID_HIE" / "images" / f"BONBID_HIE_{sid}_ADC.nii.gz"
        dst_mask = out_root / "BONBID_HIE" / "lesion_masks" / f"BONBID_HIE_{sid}_lesion.nii.gz"
        copy_or_convert_to_nii_gz(src_img, dst_img, overwrite)
        mask_out: Path | None = None
        if label is not None:
            copy_or_convert_to_nii_gz(label, dst_mask, overwrite)
            mask_out = dst_mask
        records.append(Record("BONBID_HIE", sid, split, dst_img, mask_out, "ADC", "lesion"))

    return records


def classify_feta(path: Path) -> str:
    text = path.name.lower()
    if any(token in text for token in ("seg", "label", "mask", "tissue", "dseg")):
        return "mask"
    return "image"


def subject_from_feta(path: Path) -> str:
    stem = strip_medical_suffix(path.name)
    parts = stem.replace("_", "-").split("-")
    for i, part in enumerate(parts):
        if part.lower().startswith("sub"):
            return "-".join(parts[i : i + 2]) if i + 1 < len(parts) and parts[i].lower() == "sub" else part
    return stem


def process_feta(raw_root: Path, out_root: Path, work_root: Path, overwrite: bool) -> list[Record]:
    extract_zips(raw_root, work_root, ("feta_2.4.zip",))
    extract_zip_file(raw_root / "files" / "feta_2.4.zip", work_root)
    source_roots = [raw_root / "files", work_root, raw_root]
    by_subject: dict[str, dict[str, Path]] = {}
    for root in source_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or not is_image_file(path):
                continue
            sid = subject_from_feta(path)
            role = classify_feta(path)
            by_subject.setdefault(sid, {})
            by_subject[sid].setdefault(role, path)

    records: list[Record] = []
    for sid, files in sorted(by_subject.items()):
        src_img = files.get("image")
        if src_img is None:
            continue
        src_mask = files.get("mask")
        dst_img = out_root / "FeTA" / "images" / f"FeTA_{sid}_T2w.nii.gz"
        dst_mask = out_root / "FeTA" / "tissue_masks" / f"FeTA_{sid}_tissue.nii.gz"
        copy_or_convert_to_nii_gz(src_img, dst_img, overwrite)
        mask_out: Path | None = None
        if src_mask is not None:
            copy_or_convert_to_nii_gz(src_mask, dst_mask, overwrite)
            mask_out = dst_mask
        records.append(Record("FeTA", sid, "all", dst_img, mask_out, "T2w", "tissue"))

    return records


def subject_from_dhcp(path: Path) -> str:
    name = path.name
    sub_match = re.search(r"(sub-[A-Za-z0-9]+)", name)
    ses_match = re.search(r"(ses-[A-Za-z0-9]+)", name)
    sub = sub_match.group(1) if sub_match else None
    ses = ses_match.group(1) if ses_match else None
    if sub and ses:
        return f"{sub}_{ses}"
    raise ValueError(f"Cannot parse dHCP subject/session from filename: {path}")


def classify_dhcp(path: Path) -> str | None:
    text = path.name.lower()
    if text.endswith("desc-restore_t2w.nii.gz"):
        return "image"
    if text.endswith("desc-drawem87_space-t2w_dseg.nii.gz"):
        return "mask"
    if text.endswith("desc-drawem9_space-t2w_dseg.nii.gz"):
        return "mask"
    return None


def find_dhcp_image_and_mask(anat_dir: Path) -> tuple[Path | None, Path | None]:
    image_hits = sorted(anat_dir.glob("*desc-restore_T2w.nii.gz"))
    mask_hits = sorted(anat_dir.glob("*desc-drawem87_space-T2w_dseg.nii.gz"))
    if not mask_hits:
        mask_hits = sorted(anat_dir.glob("*desc-drawem9_space-T2w_dseg.nii.gz"))
    image = image_hits[0] if image_hits else None
    mask = mask_hits[0] if mask_hits else None
    return image, mask


def process_dhcp(raw_root: Path, out_root: Path, overwrite: bool) -> list[Record]:
    metadata_path = out_root / "dHCP" / "metadata.csv"
    records = [] if overwrite else read_metadata(metadata_path)
    seen = {record.subject_id for record in records}
    if not raw_root.exists():
        print(f"[dHCP] raw root not found: {raw_root}")
        return records

    subject_dirs = sorted(path for path in raw_root.iterdir() if path.is_dir() and path.name.startswith("sub-"))
    for subject_dir in subject_dirs:
        session_dirs = sorted(path for path in subject_dir.iterdir() if path.is_dir() and path.name.startswith("ses-"))
        for session_dir in session_dirs:
            anat_dir = session_dir / "anat"
            if not anat_dir.exists():
                continue
            src_img, src_mask = find_dhcp_image_and_mask(anat_dir)
            if src_img is None:
                continue

            sid = subject_from_dhcp(src_img)
            if sid in {"sub_ses", "sub", "ses"} or not sid.startswith("sub-") or "_ses-" not in sid:
                raise RuntimeError(f"Unsafe dHCP subject_id parsed from {src_img}: {sid}")
            if sid in seen and not overwrite:
                print(f"[dHCP skip existing metadata] {sid}")
                continue

            dst_img = out_root / "dHCP" / "images" / f"dHCP_{sid}.nii.gz"
            dst_mask = out_root / "dHCP" / "tissue_masks" / f"dHCP_{sid}_tissue.nii.gz"
            print(f"[dHCP] {sid}")
            copy_or_convert_to_nii_gz(src_img, dst_img, overwrite)
            mask_out: Path | None = None
            if src_mask is not None:
                copy_or_convert_to_nii_gz(src_mask, dst_mask, overwrite)
                mask_out = dst_mask

            if not dst_img.exists() or dst_img.stat().st_size == 0:
                raise RuntimeError(f"Output image was not written correctly: {dst_img}")
            if mask_out is not None and (not mask_out.exists() or mask_out.stat().st_size == 0):
                raise RuntimeError(f"Output mask was not written correctly: {mask_out}")

            records.append(Record("dHCP", sid, "all", dst_img, mask_out, "T2w", "tissue"))
            seen.add(sid)
            write_metadata(metadata_path, records)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert/copy BONBID-HIE, dHCP, and FeTA files into data/*/*.nii.gz."
    )
    parser.add_argument("--raw-root", type=Path, default=Path("dataset"))
    parser.add_argument("--out-root", type=Path, default=Path("data"))
    parser.add_argument("--work-root", type=Path, default=Path("dataset") / "_extracted")
    parser.add_argument("--dataset", choices=["all", "bonbid", "dhcp", "feta"], default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    ensure_layout(args.out_root)

    if args.dataset in {"all", "bonbid"}:
        bonbid_root = find_existing_child(args.raw_root, "BONBID-HIE")
        records = process_bonbid(bonbid_root, args.out_root, args.work_root / "BONBID-HIE", args.overwrite)
        write_metadata(args.out_root / "BONBID_HIE" / "metadata.csv", records)
        print(f"[BONBID_HIE] {len(records)} cases")

    if args.dataset in {"all", "dhcp"}:
        dhcp_root = find_existing_child(args.raw_root, "dHCP", "dhcp")
        records = process_dhcp(dhcp_root, args.out_root, args.overwrite)
        write_metadata(args.out_root / "dHCP" / "metadata.csv", records)
        print(f"[dHCP] {len(records)} cases")

    if args.dataset in {"all", "feta"}:
        feta_root = find_existing_child(args.raw_root, "FeTA", "feta")
        records = process_feta(feta_root, args.out_root, args.work_root / "FeTA", args.overwrite)
        write_metadata(args.out_root / "FeTA" / "metadata.csv", records)
        print(f"[FeTA] {len(records)} cases")


if __name__ == "__main__":
    main()
