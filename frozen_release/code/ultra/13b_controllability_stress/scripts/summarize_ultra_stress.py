#!/usr/bin/env python
"""Summarize Step 13b stress-test metrics by lesion attributes."""

from __future__ import annotations

import argparse
import csv
import json
import math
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


def to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def mean(values: list[float]) -> float:
    clean = [value for value in values if math.isfinite(value)]
    return sum(clean) / len(clean) if clean else math.nan


def load_selected_cases(path: Path) -> dict[int, dict[str, str]]:
    rows = read_csv(path)
    return {int(row["condition_index"]): row for row in rows}


def enrich_rows(metric_rows: list[dict[str, str]], selected_by_index: dict[int, dict[str, str]]) -> list[dict[str, Any]]:
    enriched = []
    for row in metric_rows:
        if row.get("comparison_type") != "same_foreground_different_lesion":
            continue
        lesion_indices = []
        for key in ["lesion_index_a", "lesion_index_b"]:
            text = str(row.get(key, "")).strip()
            if text:
                lesion_indices.append(int(float(text)))
        case_rows = [selected_by_index[index] for index in lesion_indices if index in selected_by_index]
        if case_rows:
            primary_case = max(case_rows, key=lambda item: float(item.get("lesion_fraction_condition", "0") or 0))
        else:
            primary_case = {}
        item: dict[str, Any] = dict(row)
        item.update(
            {
                "primary_condition_index": primary_case.get("condition_index", ""),
                "primary_subject_id": primary_case.get("subject_id", ""),
                "volume_group": primary_case.get("volume_group", "unknown"),
                "pattern": primary_case.get("pattern", "unknown"),
                "hemisphere": primary_case.get("hemisphere", "unknown"),
                "injury_severity": primary_case.get("injury_severity", "unknown"),
            }
        )
        enriched.append(item)
    return enriched


def summarize_group(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    metrics = [
        "lesion_union_abs_change",
        "nonlesion_foreground_abs_change",
        "nonlesion_interior_abs_change",
        "localization_ratio",
        "interior_localization_ratio",
        "lesion_focus_fraction",
        "boundary_to_interior_ratio",
    ]
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        groups.setdefault(str(row.get(key, "unknown")), []).append(row)
    summary_rows = []
    for value, selected in groups.items():
        summary: dict[str, Any] = {"group_by": key, "group": value, "count": len(selected)}
        for metric in metrics:
            values = [to_float(row.get(metric)) for row in selected]
            summary[f"{metric}_mean"] = mean(values)
        summary["pass_localization_fraction"] = mean([1.0 if to_float(row.get("localization_ratio")) > 1.0 else 0.0 for row in selected])
        summary["pass_interior_localization_fraction"] = mean(
            [1.0 if to_float(row.get("interior_localization_ratio")) > 1.0 else 0.0 for row in selected]
        )
        summary_rows.append(summary)
    return summary_rows


def find_failures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures = []
    for row in rows:
        localization = to_float(row.get("localization_ratio"))
        interior = to_float(row.get("interior_localization_ratio"))
        focus = to_float(row.get("lesion_focus_fraction"))
        volume = to_float(row.get("lesion_union_fraction_of_foreground"))
        failed_reasons = []
        if not math.isfinite(localization) or localization <= 1.0:
            failed_reasons.append("localization_ratio<=1")
        if not math.isfinite(interior) or interior <= 1.0:
            failed_reasons.append("interior_localization_ratio<=1")
        if math.isfinite(focus) and math.isfinite(volume) and focus <= volume:
            failed_reasons.append("lesion_focus_fraction<=lesion_volume_fraction")
        if failed_reasons:
            item = {
                "pair_id": row.get("pair_id"),
                "variant_a": row.get("variant_a"),
                "variant_b": row.get("variant_b"),
                "primary_condition_index": row.get("primary_condition_index"),
                "primary_subject_id": row.get("primary_subject_id"),
                "volume_group": row.get("volume_group"),
                "pattern": row.get("pattern"),
                "hemisphere": row.get("hemisphere"),
                "localization_ratio": row.get("localization_ratio"),
                "interior_localization_ratio": row.get("interior_localization_ratio"),
                "lesion_focus_fraction": row.get("lesion_focus_fraction"),
                "lesion_union_fraction_of_foreground": row.get("lesion_union_fraction_of_foreground"),
                "failed_reasons": ";".join(failed_reasons),
            }
            failures.append(item)
    return failures


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Ultra Step 13b Stress-Test Report",
        "",
        f"- created_at: {payload['created_at']}",
        f"- selected_cases: {payload['num_selected_cases']}",
        f"- primary_comparisons: {payload['num_primary_comparisons']}",
        f"- failure_count: {payload['failure_count']}",
        "",
        "## Overall",
        "",
        f"- localization_ratio_mean: {payload['overall']['localization_ratio_mean']:.6f}",
        f"- interior_localization_ratio_mean: {payload['overall']['interior_localization_ratio_mean']:.6f}",
        f"- pass_localization_fraction: {payload['overall']['pass_localization_fraction']:.6f}",
        f"- pass_interior_localization_fraction: {payload['overall']['pass_interior_localization_fraction']:.6f}",
        "",
        "## Interpretation",
        "",
        "A stable controllability result should pass localization and interior-localization checks across lesion sizes and patterns.",
        "If failures concentrate in small/focal lesions, the next model improvement should target small-lesion attention or lesion-local losses.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def summarize(args: argparse.Namespace) -> None:
    metric_rows = read_csv(args.metrics_csv)
    selected_by_index = load_selected_cases(args.selected_cases)
    enriched = enrich_rows(metric_rows, selected_by_index)
    failures = find_failures(enriched)
    group_rows = []
    for key in ["volume_group", "pattern", "hemisphere", "injury_severity"]:
        group_rows.extend(summarize_group(enriched, key))
    overall = {
        "localization_ratio_mean": mean([to_float(row.get("localization_ratio")) for row in enriched]),
        "interior_localization_ratio_mean": mean([to_float(row.get("interior_localization_ratio")) for row in enriched]),
        "pass_localization_fraction": mean([1.0 if to_float(row.get("localization_ratio")) > 1.0 else 0.0 for row in enriched]),
        "pass_interior_localization_fraction": mean(
            [1.0 if to_float(row.get("interior_localization_ratio")) > 1.0 else 0.0 for row in enriched]
        ),
    }
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "ultra_primary_metrics_enriched.csv", enriched)
    write_csv(output_dir / "ultra_group_summary.csv", group_rows)
    write_csv(output_dir / "ultra_failure_cases.csv", failures)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "num_selected_cases": len(selected_by_index),
        "num_primary_comparisons": len(enriched),
        "failure_count": len(failures),
        "overall": overall,
    }
    write_json(output_dir / "ultra_stress_summary.json", payload)
    write_report(output_dir / "ultra_stress_report.md", payload)
    print(f"[done] Ultra stress summary: {output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize Ultra Step 13b stress-test metrics.")
    parser.add_argument("--metrics-csv", type=Path, required=True)
    parser.add_argument("--selected-cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    summarize(args)


if __name__ == "__main__":
    main()
