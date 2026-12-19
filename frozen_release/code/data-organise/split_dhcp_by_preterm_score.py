#!/usr/bin/env python
"""Split organized dHCP metadata into normal and abnormal groups.

Abnormal cases are defined by a labeled preterm score CSV. All participant IDs
present in that file are treated as abnormal/pathological, as requested.

This script does not copy, delete, or move NIfTI files by default. It writes
metadata/list files that point to the already organized files on E:.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def participant_from_subject_id(subject_id: str) -> str:
    match = re.search(r"sub-([A-Za-z0-9]+)", subject_id)
    if not match:
        raise ValueError(f"Cannot parse participant ID from subject_id: {subject_id}")
    return match.group(1)


def validate_paths(rows: list[dict[str, str]]) -> tuple[int, int]:
    missing_images = 0
    missing_masks = 0
    for row in rows:
        image = Path(row["image_path"])
        mask = Path(row["mask_path"]) if row.get("mask_path") else None
        if not image.exists() or image.stat().st_size <= 4096:
            missing_images += 1
        if mask is not None and (not mask.exists() or mask.stat().st_size <= 4096):
            missing_masks += 1
    return missing_images, missing_masks


def main() -> None:
    parser = argparse.ArgumentParser(description="Split dHCP metadata by preterm score labels.")
    parser.add_argument("--metadata", type=Path, default=Path("E:/organized_data/dHCP/metadata.csv"))
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("code/data-organise/dhcp_preterm_score_labeled.csv"),
    )
    parser.add_argument("--out-root", type=Path, default=Path("E:/organized_data/dHCP"))
    args = parser.parse_args()

    metadata = read_csv(args.metadata)
    labels = read_csv(args.labels)
    label_by_participant = {
        row["participant_id"].strip(): row
        for row in labels
        if row.get("participant_id", "").strip()
    }

    rows: list[dict[str, str]] = []
    normal_rows: list[dict[str, str]] = []
    abnormal_rows: list[dict[str, str]] = []
    for row in metadata:
        participant_id = participant_from_subject_id(row["subject_id"])
        label = label_by_participant.get(participant_id)
        out = dict(row)
        out["participant_id"] = participant_id
        if label is not None:
            out["clinical_group"] = "abnormal"
            out["use_for_healthy_training"] = "no"
            out["radiology_score"] = label.get("radiology_score", "")
            out["scan_age"] = label.get("scan_age", "")
            out["score_group"] = label.get("score_group", "")
            out["label_source"] = str(args.labels).replace("\\", "/")
            abnormal_rows.append(out)
        else:
            out["clinical_group"] = "normal"
            out["use_for_healthy_training"] = "yes"
            out["radiology_score"] = ""
            out["scan_age"] = ""
            out["score_group"] = ""
            out["label_source"] = ""
            normal_rows.append(out)
        rows.append(out)

    missing_images, missing_masks = validate_paths(rows)
    if missing_images or missing_masks:
        raise RuntimeError(f"Invalid organized paths: missing_images={missing_images}, missing_masks={missing_masks}")

    write_csv(args.out_root / "metadata_clinical.csv", rows)
    write_csv(args.out_root / "normal" / "metadata.csv", normal_rows)
    write_csv(args.out_root / "abnormal" / "metadata.csv", abnormal_rows)
    write_csv(
        Path("reports") / "dhcp_normal_abnormal_summary.csv",
        [
            {"clinical_group": "normal", "count": str(len(normal_rows))},
            {"clinical_group": "abnormal", "count": str(len(abnormal_rows))},
        ],
    )

    print(f"[all] {len(rows)} -> {args.out_root / 'metadata_clinical.csv'}")
    print(f"[normal] {len(normal_rows)} -> {args.out_root / 'normal' / 'metadata.csv'}")
    print(f"[abnormal] {len(abnormal_rows)} -> {args.out_root / 'abnormal' / 'metadata.csv'}")


if __name__ == "__main__":
    main()
