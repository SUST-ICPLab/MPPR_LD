#!/usr/bin/env python
"""Aggregate Step18 runs and perform subject-level paired comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


METRICS = ("dice", "recall", "precision", "hd95", "small_lesion_recall", "large_lesion_dice")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_mean_ci(values: list[float], rng: random.Random, iterations: int) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(iterations)]
    return percentile(samples, 0.025), percentile(samples, 0.975)


def paired_sign_flip_pvalue(differences: list[float], rng: random.Random, iterations: int) -> float:
    if not differences:
        return math.nan
    observed = abs(mean(differences))
    if len(differences) <= 18:
        exceed = 0
        total = 1 << len(differences)
        for mask in range(total):
            value = mean([difference if mask & (1 << index) else -difference for index, difference in enumerate(differences)])
            exceed += int(abs(value) >= observed - 1e-12)
        return exceed / total
    exceed = 0
    for _ in range(iterations):
        value = mean([difference if rng.random() < 0.5 else -difference for difference in differences])
        exceed += int(abs(value) >= observed - 1e-12)
    return (exceed + 1) / (iterations + 1)


def discover_rows(run_root: Path) -> list[dict[str, str]]:
    rows = []
    for path in sorted(run_root.rglob("segmentation_metrics.csv")):
        rows.extend(read_csv(path))
    if not rows:
        raise RuntimeError(f"No segmentation_metrics.csv files found below {run_root}")
    return rows


def summarize(args: argparse.Namespace) -> None:
    rows = discover_rows(args.run_root)
    rng = random.Random(args.seed)
    groups = sorted({row["group"] for row in rows}, key=lambda value: (value != args.reference_group, value))
    # Average repeated seeds within each subject before inference. Patients, not seeds, are the sampling unit.
    subject_values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        for metric in METRICS:
            value = finite(row.get(metric))
            if value is not None:
                subject_values[(row["group"], row["subject_id"], metric)].append(value)
    averaged = {key: mean(values) for key, values in subject_values.items()}

    group_summary = []
    for group in groups:
        selected = [row for row in rows if row["group"] == group]
        seeds = sorted({row["seed"] for row in selected})
        subjects = sorted({row["subject_id"] for row in selected})
        item: dict[str, Any] = {"group": group, "seeds": len(seeds), "subjects": len(subjects), "case_rows": len(selected)}
        for metric in METRICS:
            values = [averaged[(group, subject_id, metric)] for subject_id in subjects if (group, subject_id, metric) in averaged]
            low, high = bootstrap_mean_ci(values, rng, args.bootstrap_iterations)
            item[f"{metric}_mean"] = mean(values) if values else math.nan
            item[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0 if values else math.nan
            item[f"{metric}_ci95_low"] = low
            item[f"{metric}_ci95_high"] = high
        group_summary.append(item)

    tests: dict[str, Any] = {}
    for group in groups:
        if group == args.reference_group:
            continue
        tests[group] = {}
        for metric in METRICS:
            subjects = sorted(
                subject_id
                for candidate_group, subject_id, candidate_metric in averaged
                if candidate_group == group
                and candidate_metric == metric
                and (args.reference_group, subject_id, metric) in averaged
            )
            differences = [averaged[(group, subject_id, metric)] - averaged[(args.reference_group, subject_id, metric)] for subject_id in subjects]
            low, high = bootstrap_mean_ci(differences, rng, args.bootstrap_iterations)
            tests[group][metric] = {
                "reference": args.reference_group,
                "paired_subjects": len(differences),
                "mean_difference": mean(differences) if differences else math.nan,
                "ci95_low": low,
                "ci95_high": high,
                "sign_flip_p_two_sided": paired_sign_flip_pvalue(differences, rng, args.permutation_iterations),
                "direction": "lower_is_better" if metric == "hd95" else "higher_is_better",
            }

    # Holm correction controls family-wise error across all reported group/metric comparisons.
    pvalues = []
    for group, metric_tests in tests.items():
        for metric, result in metric_tests.items():
            pvalue = finite(result.get("sign_flip_p_two_sided"))
            if pvalue is not None:
                pvalues.append((pvalue, group, metric))
    running_max = 0.0
    total_tests = len(pvalues)
    for rank, (pvalue, group, metric) in enumerate(sorted(pvalues), start=1):
        adjusted = min(1.0, (total_tests - rank + 1) * pvalue)
        running_max = max(running_max, adjusted)
        tests[group][metric]["holm_adjusted_p"] = running_max

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "group_summary.csv", group_summary)
    provenance_summary = []
    provenances = sorted({row.get("generator_provenance", "unknown") for row in rows})
    for group in groups:
        for provenance in provenances:
            selected_subjects = sorted(
                {
                    row["subject_id"]
                    for row in rows
                    if row["group"] == group and row.get("generator_provenance", "unknown") == provenance
                }
            )
            if not selected_subjects:
                continue
            item: dict[str, Any] = {"group": group, "generator_provenance": provenance, "subjects": len(selected_subjects)}
            for metric in METRICS:
                values = [averaged[(group, subject_id, metric)] for subject_id in selected_subjects if (group, subject_id, metric) in averaged]
                item[f"{metric}_mean"] = mean(values) if values else math.nan
            provenance_summary.append(item)
    write_csv(args.output_dir / "provenance_summary.csv", provenance_summary)
    (args.output_dir / "statistical_tests.json").write_text(json.dumps(tests, indent=2, ensure_ascii=False), encoding="utf-8")
    report = [
        "# Step18 Downstream Validation Summary",
        "",
        f"Reference group: `{args.reference_group}`",
        "",
        "Seed repetitions are averaged within subject before paired sign-flip tests.",
        "",
        "| Group | Dice | Recall | Precision | HD95 | Small-lesion recall | Large-lesion Dice |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in group_summary:
        report.append(
            f"| {row['group']} | {row['dice_mean']:.4f} | {row['recall_mean']:.4f} | "
            f"{row['precision_mean']:.4f} | {row['hd95_mean']:.4f} | "
            f"{row['small_lesion_recall_mean']:.4f} | {row['large_lesion_dice_mean']:.4f} |"
        )
    report.extend(["", "## Paired Comparisons", ""])
    for group, metric_tests in tests.items():
        dice_test = metric_tests["dice"]
        report.append(
            f"- `{group}` vs `{args.reference_group}` Dice: mean difference "
            f"{dice_test['mean_difference']:.4f}, 95% CI [{dice_test['ci95_low']:.4f}, "
            f"{dice_test['ci95_high']:.4f}], p={dice_test['sign_flip_p_two_sided']:.4g}, "
            f"Holm-adjusted p={dice_test.get('holm_adjusted_p', math.nan):.4g}."
        )
    report.extend(
        [
            "",
            "## Generator-exposure Subgroups",
            "",
            "`generator_val` cases were excluded from generator gradients but used for generator checkpoint selection. "
            "`generator_unseen` cases were absent from the 78-case generator dataset.",
            "",
        ]
    )
    for row in provenance_summary:
        report.append(
            f"- `{row['group']}` / `{row['generator_provenance']}` (n={row['subjects']}): "
            f"Dice={row['dice_mean']:.4f}, recall={row['recall_mean']:.4f}, HD95={row['hd95_mean']:.4f}."
        )
    (args.output_dir / "step18_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        metric_names = ("dice", "recall", "small_lesion_recall")
        figure, axes = plt.subplots(1, len(metric_names), figsize=(12, 4))
        for axis, metric in zip(axes, metric_names):
            values = [next(row[f"{metric}_mean"] for row in group_summary if row["group"] == group) for group in groups]
            axis.bar(range(len(groups)), values, color=["#356859" if group == args.reference_group else "#507DBC" for group in groups])
            axis.set_xticks(range(len(groups)), groups, rotation=30, ha="right")
            axis.set_ylim(0, 1)
            axis.set_title(metric.replace("_", " "))
            axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(args.output_dir / "downstream_comparison.png", dpi=180)
        plt.close(figure)
    except ImportError:
        pass
    print(f"[done] Step18 summary: {args.output_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Summarize Step18 segmentation experiments.")
    result.add_argument("--run-root", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--reference-group", type=str, default="real_only")
    result.add_argument("--bootstrap-iterations", type=int, default=5000)
    result.add_argument("--permutation-iterations", type=int, default=20000)
    result.add_argument("--seed", type=int, default=20260718)
    return result


if __name__ == "__main__":
    summarize(parser().parse_args())
