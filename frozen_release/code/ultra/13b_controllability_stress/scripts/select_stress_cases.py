#!/usr/bin/env python
"""Select representative lesion conditions for Step 13b stress testing."""

from __future__ import annotations

import argparse
import csv
import json
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def sanitize_subject_id(text: str) -> str:
    return str(text).strip().zfill(3)


def to_float(text: str, default: float = 0.0) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def join_metadata(condition_rows: list[dict[str, str]], lesion_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    lesion_by_subject = {sanitize_subject_id(row.get("subject_id", "")): row for row in lesion_rows}
    joined = []
    for condition in condition_rows:
        subject_id = sanitize_subject_id(condition.get("subject_id", ""))
        lesion = lesion_by_subject.get(subject_id)
        if not lesion:
            continue
        joined.append(
            {
                "condition_index": int(condition["index"]),
                "subject_id": subject_id,
                "image_path": condition.get("image_path", ""),
                "mask_path": condition.get("mask_path", ""),
                "lesion_voxels": int(float(lesion.get("lesion_voxels", "0") or 0)),
                "lesion_volume_ml": to_float(lesion.get("lesion_volume_ml", "0")),
                "lesion_fraction_image": to_float(condition.get("lesion_fraction_image", "0")),
                "lesion_fraction_condition": to_float(condition.get("lesion_fraction_condition", "0")),
                "lesion_number": int(float(lesion.get("lesion_number", "0") or 0)),
                "volume_group": lesion.get("volume_group", "unknown") or "unknown",
                "injury_severity": lesion.get("injury_severity", "unknown") or "unknown",
                "pattern": lesion.get("pattern", "unknown") or "unknown",
                "hemisphere": lesion.get("hemisphere", "unknown") or "unknown",
                "bilateral": int(float(lesion.get("bilateral", "0") or 0)),
                "slice_span_fraction": to_float(lesion.get("slice_span_fraction", "0")),
            }
        )
    return joined


def pick_one(rows: list[dict[str, Any]], used: set[int], key: str, value: str) -> dict[str, Any] | None:
    candidates = [row for row in rows if str(row.get(key)) == value and int(row["condition_index"]) not in used]
    if not candidates:
        return None
    candidates.sort(key=lambda row: (-float(row["lesion_fraction_condition"]), int(row["condition_index"])))
    return candidates[0]


def pick_representative_cases(rows: list[dict[str, Any]], max_cases: int) -> list[dict[str, Any]]:
    used: set[int] = set()
    selected: list[dict[str, Any]] = []
    targets = [
        ("volume_group", "small"),
        ("volume_group", "medium"),
        ("volume_group", "large"),
        ("pattern", "focal"),
        ("pattern", "multifocal"),
        ("pattern", "diffuse"),
        ("hemisphere", "left"),
        ("hemisphere", "right"),
        ("hemisphere", "bilateral"),
    ]
    for key, value in targets:
        row = pick_one(rows, used, key, value)
        if row:
            item = dict(row)
            item["selection_reason"] = f"{key}:{value}"
            selected.append(item)
            used.add(int(row["condition_index"]))
        if len(selected) >= max_cases:
            return selected

    remaining = [row for row in rows if int(row["condition_index"]) not in used]
    remaining.sort(key=lambda row: (-float(row["lesion_fraction_condition"]), int(row["condition_index"])))
    for row in remaining:
        item = dict(row)
        item["selection_reason"] = "fill_high_lesion_fraction"
        selected.append(item)
        used.add(int(row["condition_index"]))
        if len(selected) >= max_cases:
            break
    return selected


def summarize_selection(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "num_selected": len(rows),
        "condition_indices": [row["condition_index"] for row in rows],
    }
    for key in ["volume_group", "pattern", "hemisphere", "injury_severity"]:
        counts: OrderedDict[str, int] = OrderedDict()
        for row in rows:
            value = str(row.get(key, "unknown"))
            counts[value] = counts.get(value, 0) + 1
        summary[f"{key}_counts"] = counts
    return summary


def select(args: argparse.Namespace) -> None:
    condition_rows = read_csv(args.condition_metadata)
    lesion_rows = read_csv(args.lesion_features)
    joined = join_metadata(condition_rows, lesion_rows)
    if not joined:
        raise RuntimeError("No joined metadata rows found. Check subject_id consistency.")
    selected = pick_representative_cases(joined, args.max_cases)
    output_dir = args.output_dir or Path("code/ultra/selection") / f"ultra_selection_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    write_csv(output_dir / "joined_cases.csv", joined)
    write_csv(output_dir / "selected_cases.csv", selected)
    write_json(output_dir / "selection_summary.json", summarize_selection(selected))
    indices = ",".join(str(row["condition_index"]) for row in selected)
    (output_dir / "selected_indices.txt").write_text(indices + "\n", encoding="utf-8")
    print(f"[done] selected {len(selected)} stress-test cases: {output_dir}", flush=True)
    print(f"[indices] {indices}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Select representative Step 13b stress-test cases.")
    parser.add_argument(
        "--condition-metadata",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_condition_metadata.csv"),
    )
    parser.add_argument(
        "--lesion-features",
        type=Path,
        default=Path("code/step_6_lesion_prior_modeling/outputs/lesion_case_features.csv"),
    )
    parser.add_argument("--max-cases", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    select(args)


if __name__ == "__main__":
    main()
