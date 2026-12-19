#!/usr/bin/env python
"""Paired, fixed-test comparison for the Step 14C autoencoder ablation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


LOWER_BETTER = {
    "mae", "rmse", "gradient_mae", "high_frequency_mae", "lesion_mae",
    "lesion_boundary_mae", "nonlesion_foreground_mae", "gradient_energy_ratio_error",
    "lesion_contrast_ratio_error",
}
HIGHER_BETTER = {"ssim3d_local"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("No rows to write.")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def bootstrap_ci(values: np.ndarray, seed: int, repeats: int) -> tuple[float, float]:
    if values.size == 0:
        return math.nan, math.nan
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, values.size, size=(repeats, values.size))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def compare(control_rows: list[dict[str, str]], candidate_rows: list[dict[str, str]], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    control = {row["subject_id"]: row for row in control_rows}
    candidate = {row["subject_id"]: row for row in candidate_rows}
    if set(control) != set(candidate):
        raise RuntimeError(f"Paired subjects differ. control_only={sorted(set(control)-set(candidate))}, candidate_only={sorted(set(candidate)-set(control))}")
    subjects = sorted(control)
    rows: list[dict[str, Any]] = []
    metrics = sorted(LOWER_BETTER | HIGHER_BETTER)
    for subject in subjects:
        row: dict[str, Any] = {"subject_id": subject}
        for metric in metrics:
            control_value = finite(control[subject].get(metric))
            candidate_value = finite(candidate[subject].get(metric))
            row[f"control_{metric}"] = control_value
            row[f"candidate_{metric}"] = candidate_value
            row[f"delta_{metric}"] = candidate_value - control_value if control_value is not None and candidate_value is not None else math.nan
        rows.append(row)

    metric_summary: dict[str, Any] = {}
    for index, metric in enumerate(metrics):
        deltas = np.asarray([row[f"delta_{metric}"] for row in rows], dtype=np.float64)
        deltas = deltas[np.isfinite(deltas)]
        control_values = np.asarray([row[f"control_{metric}"] for row in rows], dtype=np.float64)
        candidate_values = np.asarray([row[f"candidate_{metric}"] for row in rows], dtype=np.float64)
        control_values = control_values[np.isfinite(control_values)]
        candidate_values = candidate_values[np.isfinite(candidate_values)]
        if deltas.size == 0 or control_values.size == 0 or candidate_values.size == 0:
            metric_summary[metric] = {"available": False}
            continue
        delta_mean = float(deltas.mean())
        control_mean = float(control_values.mean())
        candidate_mean = float(candidate_values.mean())
        improvement = ((control_mean - candidate_mean) / abs(control_mean) * 100.0) if metric in LOWER_BETTER else ((candidate_mean - control_mean) / abs(control_mean) * 100.0 if abs(control_mean) > 1e-12 else math.nan)
        ci_low, ci_high = bootstrap_ci(deltas, args.seed + index, args.bootstrap_repeats)
        metric_summary[metric] = {
            "available": True,
            "n": int(deltas.size),
            "control_mean": control_mean,
            "candidate_mean": candidate_mean,
            "delta_candidate_minus_control": delta_mean,
            "delta_95ci": [ci_low, ci_high],
            "improvement_percent": improvement,
            "candidate_better_mean": bool(candidate_mean < control_mean if metric in LOWER_BETTER else candidate_mean > control_mean),
        }

    def mean(metric: str) -> float | None:
        item = metric_summary.get(metric, {})
        return finite(item.get("candidate_mean")) if item.get("available") else None

    def control_mean(metric: str) -> float | None:
        item = metric_summary.get(metric, {})
        return finite(item.get("control_mean")) if item.get("available") else None

    checks: dict[str, bool] = {}
    c_mae, h_mae = control_mean("mae"), mean("mae")
    checks["global_mae_noninferior_5_percent"] = c_mae is not None and h_mae is not None and h_mae <= c_mae * (1.0 + args.global_mae_tolerance)
    for metric, name in (
        ("gradient_energy_ratio_error", "gradient_energy_closer_to_one"),
        ("lesion_boundary_mae", "lesion_boundary_error_not_worse"),
        ("lesion_contrast_ratio_error", "lesion_contrast_closer_to_one"),
    ):
        candidate_value, control_value = mean(metric), control_mean(metric)
        checks[name] = candidate_value is not None and control_value is not None and candidate_value <= control_value + args.metric_tolerance
    edge_checks = [checks["gradient_energy_closer_to_one"], checks["lesion_boundary_error_not_worse"], checks["lesion_contrast_closer_to_one"]]
    checks["at_least_one_edge_metric_strictly_better"] = sum(edge_checks) >= 1 and any(
        (mean(metric) is not None and control_mean(metric) is not None and mean(metric) < control_mean(metric) - args.metric_tolerance)
        for metric in ("gradient_energy_ratio_error", "lesion_boundary_mae", "lesion_contrast_ratio_error")
    )
    checks["all_required_metrics_available"] = all(metric_summary.get(metric, {}).get("available", False) for metric in ("mae", "gradient_energy_ratio_error", "lesion_boundary_mae", "lesion_contrast_ratio_error"))
    checks["overall_pass"] = bool(all(checks.values()))
    summary = {
        "control_csv": str(args.control_csv).replace("\\", "/"),
        "candidate_csv": str(args.candidate_csv).replace("\\", "/"),
        "control_label": args.control_label,
        "candidate_label": args.candidate_label,
        "split_label": args.split_label,
        "case_count": len(subjects),
        "metrics": metric_summary,
        "gate": checks,
        "gate_definition": {
            "global_mae_tolerance": args.global_mae_tolerance,
            "metric_tolerance": args.metric_tolerance,
            "note": "Ratios are judged by distance to 1.0; no test metric is used for training or checkpoint selection.",
        },
    }
    return rows, summary


def write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Autoencoder Paired Ablation Summary", "",
        f"- Control: `{summary['control_label']}`", f"- Candidate: `{summary['candidate_label']}`",
        f"- Paired {summary.get('split_label', 'test')} cases: {summary['case_count']}",
        f"- Overall gate: **{'PASS' if summary['gate']['overall_pass'] else 'FAIL'}**", "",
        "## Metric comparison", "", "| metric | control mean | candidate mean | delta | 95% CI of delta | improvement |", "|---|---:|---:|---:|---:|---:|",
    ]
    for metric, item in summary["metrics"].items():
        if not item.get("available"):
            lines.append(f"| {metric} | NA | NA | NA | NA | NA |")
            continue
        ci = item["delta_95ci"]
        lines.append(f"| {metric} | {item['control_mean']:.6f} | {item['candidate_mean']:.6f} | {item['delta_candidate_minus_control']:.6f} | [{ci[0]:.6f}, {ci[1]:.6f}] | {item['improvement_percent']:.2f}% |")
    lines.extend(["", "## Gate checks", ""])
    for key, value in summary["gate"].items():
        lines.append(f"- `{key}`: {'PASS' if value else 'FAIL'}")
    lines.extend([
        "", "## Decision rule", "",
        "Promote only when global MAE is non-inferior within 5%, all three edge-preservation checks are non-worse, at least one is strictly better, and all required metrics are available. A failed gate means the new latent contract should not be used to retrain diffusion yet.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize paired Step14C lowres/highres test metrics.")
    parser.add_argument("--control-csv", type=Path, required=True)
    parser.add_argument("--candidate-csv", type=Path, required=True)
    parser.add_argument("--control-label", default="lowres_control")
    parser.add_argument("--candidate-label", default="highres_c4_s32")
    parser.add_argument("--split-label", default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--global-mae-tolerance", type=float, default=0.05)
    parser.add_argument("--metric-tolerance", type=float, default=1e-8)
    parser.add_argument("--bootstrap-repeats", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()
    control_rows, candidate_rows = read_csv(args.control_csv), read_csv(args.candidate_csv)
    paired_rows, summary = compare(control_rows, candidate_rows, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "paired_case_differences.csv", paired_rows)
    write_json(args.output_dir / "ablation_summary.json", summary)
    write_report(args.output_dir / "ablation_report.md", summary)
    (args.output_dir / "GATE_PASS.txt").write_text("PASS\n" if summary["gate"]["overall_pass"] else "FAIL\n", encoding="utf-8")
    print(json.dumps(summary["gate"], indent=2), flush=True)
    if not summary["gate"]["overall_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
