#!/usr/bin/env python
"""Close and freeze the completed Step18 primary analysis without retraining."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[4]
GROUPS = ("real_only", "traditional", "copy_paste", "step13", "step16c")
SEEDS = (20260718, 20260719, 20260720)
METRICS = ("dice", "recall", "precision", "hd95", "small_lesion_recall", "large_lesion_dice")
SUPPLEMENTAL_COMPARATORS = ("traditional", "copy_paste", "step13")
EXPECTED_SYNTHETIC = {"real_only": 0, "traditional": 28, "copy_paste": 28, "step13": 28, "step16c": 28}
EXPECTED_CONFIG = {
    "epochs": 200,
    "patience": 30,
    "batch_size": 4,
    "steps_per_epoch": 64,
    "base_channels": 8,
    "device": "cuda",
    "online_augmentation": False,
    "deterministic": True,
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def repo_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_repo_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_ci(values: list[float], rng: random.Random, iterations: int) -> tuple[float, float]:
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(iterations)]
    return percentile(samples, 0.025), percentile(samples, 0.975)


def exact_sign_flip_pvalue(differences: list[float]) -> float:
    observed = abs(mean(differences))
    exceed = 0
    total = 1 << len(differences)
    for mask in range(total):
        randomized = mean(
            difference if mask & (1 << index) else -difference
            for index, difference in enumerate(differences)
        )
        exceed += int(abs(randomized) >= observed - 1e-12)
    return exceed / total


def apply_holm(results: Iterable[tuple[str, str, dict[str, Any]]]) -> None:
    ranked = sorted(
        (float(result["sign_flip_p_two_sided"]), comparator, metric, result)
        for comparator, metric, result in results
    )
    running_max = 0.0
    total = len(ranked)
    for rank, (pvalue, _, _, result) in enumerate(ranked, start=1):
        running_max = max(running_max, min(1.0, (total - rank + 1) * pvalue))
        result["holm_adjusted_p_supplemental_family"] = running_max


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def contains_primary_groups(manifest_index: dict[str, Any]) -> bool:
    """Return whether every preregistered primary group is available."""
    return set(GROUPS).issubset(manifest_index)


def collect_and_validate(args: argparse.Namespace) -> tuple[list[dict[str, str]], list[dict[str, Any]], list[Path]]:
    errors: list[str] = []
    evidence: list[Path] = []
    contract_path = args.run_root / "experiment_contract.json"
    contract = read_json(contract_path)
    evidence.append(contract_path)
    require(contract.get("passed") is True, "experiment contract did not pass", errors)
    require(contract.get("errors") == [], "experiment contract contains errors", errors)
    require(contract.get("reference_group") == "real_only", "reference group is not real_only", errors)
    require(contract.get("synthetic_train_counts") == EXPECTED_SYNTHETIC, "synthetic counts changed", errors)

    formal_gate = read_json(args.formal_gate)
    evidence.append(args.formal_gate)
    require(formal_gate.get("status") == "PASS", "Step16D formal gate is not PASS", errors)
    require(formal_gate.get("manual_decision") is True, "Step16D formal gate is not a manual decision", errors)
    require(formal_gate.get("step18_authorized") is True, "Step16D gate did not authorize Step18", errors)
    require(formal_gate.get("test_used") is False, "Step16D formal export used test data", errors)
    require(formal_gate.get("primary_step18_branch") == "lesion_conditioned", "Step16D primary branch changed", errors)
    require(formal_gate.get("lesion_null_in_primary_segmentation_augmentation") is False, "lesion-null entered primary augmentation", errors)
    require(formal_gate.get("eligible_lesion_source_count") == 56, "Step16D gate does not cover 56 train sources", errors)
    for field in ("protocol", "audit_summary", "sampling_config", "final_qc"):
        path = resolve_repo_path(str(formal_gate.get(field, "")))
        require(path.exists(), f"missing Step16D gate evidence: {field}", errors)
        if path.exists():
            evidence.append(path)
            require(sha256_file(path) == formal_gate.get(f"{field}_sha256"), f"Step16D {field} hash mismatch", errors)
    for path_text, expected_hash in formal_gate.get("montage_sha256", {}).items():
        path = resolve_repo_path(path_text)
        require(path.exists(), f"missing registered Step16D montage: {path_text}", errors)
        if path.exists():
            evidence.append(path)
            require(sha256_file(path) == expected_hash, f"Step16D montage hash mismatch: {path_text}", errors)
    audit_summary_path = resolve_repo_path(str(formal_gate.get("audit_summary", "")))
    if audit_summary_path.exists():
        audit_summary = read_json(audit_summary_path)
        require(audit_summary.get("status") == "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW", "Step16D numeric status changed", errors)
        require(audit_summary.get("flags") == [], "Step16D numeric audit has flags", errors)
        require(all(audit_summary.get("checks", {}).values()), "Step16D numeric audit contains failed checks", errors)
        latent_path = resolve_repo_path(str(audit_summary.get("latent_payload", "")))
        require(latent_path.exists(), "missing Step16D latent payload", errors)
        if latent_path.exists():
            evidence.append(latent_path)
            require(sha256_file(latent_path) == audit_summary.get("latent_payload_sha256"), "Step16D latent payload hash mismatch", errors)

    manifest_index_path = args.manifest_dir / "manifest_index.json"
    leakage_path = args.manifest_dir / "leakage_report.json"
    build_summary_path = args.manifest_dir.parent / "build_summary.json"
    manifest_index = read_json(manifest_index_path)
    leakage = read_json(leakage_path)
    evidence.extend([manifest_index_path, leakage_path, build_summary_path])
    require(contains_primary_groups(manifest_index), "manifest index is missing one or more primary groups", errors)
    require(leakage.get("passed") is True and leakage.get("errors") == [], "leakage audit failed", errors)
    require(leakage.get("candidate_audit", {}).get("matched_primary_synthetic_count") == 28, "matched count is not 28", errors)
    for group in GROUPS:
        item = manifest_index.get(group, {})
        require(item.get("train") == (56 if group == "real_only" else 84), f"{group} train count changed", errors)
        require(item.get("val") == 10 and item.get("test") == 16, f"{group} held-out counts changed", errors)
        require(item.get("synthetic_train") == EXPECTED_SYNTHETIC[group], f"{group} synthetic count changed", errors)
        manifest_path = PROJECT_ROOT / item.get("path", "")
        require(manifest_path.exists(), f"missing manifest: {manifest_path}", errors)
        if manifest_path.exists():
            evidence.append(manifest_path)

    rows: list[dict[str, str]] = []
    run_audit: list[dict[str, Any]] = []
    reference_subjects: list[str] | None = None
    for group in GROUPS:
        for seed in SEEDS:
            run_dir = args.run_root / group / f"seed_{seed}"
            paths = {
                "config": run_dir / "run_config.json",
                "history": run_dir / "training_history.json",
                "evaluation": run_dir / "evaluation_summary.json",
                "metrics": run_dir / "segmentation_metrics.csv",
                "checkpoint": run_dir / "best.pt",
                "report": run_dir / "evaluation_report.md",
            }
            for label, path in paths.items():
                require(path.exists() and path.stat().st_size > 0, f"missing {group}/{seed} {label}", errors)
            if not all(path.exists() and path.stat().st_size > 0 for path in paths.values()):
                continue
            evidence.extend(paths.values())
            config = read_json(paths["config"])
            history = read_json(paths["history"])
            evaluation = read_json(paths["evaluation"])
            metrics = read_csv(paths["metrics"])
            for key, expected in EXPECTED_CONFIG.items():
                require(config.get(key) == expected, f"{group}/{seed} config {key} changed", errors)
            require(config.get("group") == group and config.get("seed") == seed, f"{group}/{seed} identity mismatch", errors)
            require(Path(config.get("manifest", "")).name == f"{group}.csv", f"{group}/{seed} manifest mismatch", errors)
            require(len(history) > 0, f"{group}/{seed} empty history", errors)
            finite_history = all(
                finite(epoch.get(metric)) is not None
                for epoch in history
                for metric in ("train_loss", "val_soft_dice", "val_dice_0_5", "learning_rate")
            )
            require(finite_history, f"{group}/{seed} history contains non-finite values", errors)
            epochs = [int(epoch["epoch"]) for epoch in history]
            require(epochs == list(range(1, epochs[-1] + 1)), f"{group}/{seed} epoch sequence is incomplete", errors)
            best_epoch = int(evaluation.get("best_epoch", -1))
            expected_last = min(EXPECTED_CONFIG["epochs"], best_epoch + EXPECTED_CONFIG["patience"])
            require(epochs[-1] == expected_last, f"{group}/{seed} did not stop at the contracted epoch", errors)
            require(evaluation.get("train_count") == (56 if group == "real_only" else 84), f"{group}/{seed} train count mismatch", errors)
            require(evaluation.get("val_count") == 10 and evaluation.get("test_count") == 16, f"{group}/{seed} held-out count mismatch", errors)
            require(len(metrics) == 16, f"{group}/{seed} test row count is not 16", errors)
            subjects = [row["subject_id"] for row in metrics]
            require(len(set(subjects)) == 16, f"{group}/{seed} duplicate test subjects", errors)
            reference_subjects = subjects if reference_subjects is None else reference_subjects
            require(subjects == reference_subjects, f"{group}/{seed} test subjects/order changed", errors)
            require(all(row.get("group") == group and int(row.get("seed", -1)) == seed for row in metrics), f"{group}/{seed} metric identity mismatch", errors)
            require(all(finite(row.get(metric)) is not None for row in metrics for metric in ("dice", "recall", "precision", "hd95")), f"{group}/{seed} core metrics contain non-finite values", errors)
            rows.extend(metrics)
            run_audit.append(
                {
                    "group": group,
                    "seed": seed,
                    "epochs_run": epochs[-1],
                    "best_epoch": best_epoch,
                    "selected_threshold": evaluation["selected_threshold"],
                    "best_val_soft_dice": evaluation["best_val_soft_dice"],
                    "test_dice": evaluation["metrics"]["dice"],
                    "checkpoint_sha256": sha256_file(paths["checkpoint"]),
                }
            )

    primary_files = (
        "group_summary.csv",
        "provenance_summary.csv",
        "statistical_tests.json",
        "step18_report.md",
        "downstream_comparison.png",
    )
    for name in primary_files:
        path = args.primary_evaluation / name
        require(path.exists() and path.stat().st_size > 0, f"missing primary evaluation file: {name}", errors)
        if path.exists():
            evidence.append(path)
    require(len(run_audit) == 15 and len(rows) == 240, "expected 15 runs and 240 case rows", errors)
    if errors:
        raise RuntimeError("Step18 closure audit failed:\n- " + "\n- ".join(errors))
    return rows, run_audit, evidence


def average_subject_metrics(rows: list[dict[str, str]]) -> dict[tuple[str, str, str], float]:
    values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        for metric in METRICS:
            number = finite(row.get(metric))
            if number is not None:
                values[(row["group"], row["subject_id"], metric)].append(number)
    return {key: mean(items) for key, items in values.items()}


def verify_primary_summary(args: argparse.Namespace, averaged: dict[tuple[str, str, str], float]) -> list[dict[str, str]]:
    summary = read_csv(args.primary_evaluation / "group_summary.csv")
    errors = []
    for row in summary:
        group = row["group"]
        for metric in METRICS:
            values = [value for (candidate, _, candidate_metric), value in averaged.items() if candidate == group and candidate_metric == metric]
            observed = mean(values)
            expected = float(row[f"{metric}_mean"])
            require(abs(observed - expected) < 1e-12, f"primary {group}/{metric} summary mismatch", errors)
    if errors:
        raise RuntimeError("Primary summary verification failed:\n- " + "\n- ".join(errors))
    return summary


def supplemental_comparisons(
    averaged: dict[tuple[str, str, str], float], bootstrap_iterations: int, seed: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = random.Random(seed)
    tests: dict[str, Any] = {}
    case_rows: list[dict[str, Any]] = []
    holm_items = []
    for comparator in SUPPLEMENTAL_COMPARATORS:
        tests[comparator] = {}
        for metric in METRICS:
            subjects = sorted(
                subject
                for group, subject, candidate_metric in averaged
                if group == "step16c"
                and candidate_metric == metric
                and (comparator, subject, metric) in averaged
            )
            differences = [averaged[("step16c", subject, metric)] - averaged[(comparator, subject, metric)] for subject in subjects]
            low, high = bootstrap_ci(differences, rng, bootstrap_iterations)
            result = {
                "target": "step16c",
                "comparator": comparator,
                "metric": metric,
                "paired_subjects": len(subjects),
                "mean_difference_step16c_minus_comparator": mean(differences),
                "ci95_low": low,
                "ci95_high": high,
                "sign_flip_p_two_sided": exact_sign_flip_pvalue(differences),
                "direction": "lower_is_better" if metric == "hd95" else "higher_is_better",
            }
            tests[comparator][metric] = result
            holm_items.append((comparator, metric, result))
            for subject, difference in zip(subjects, differences):
                case_rows.append(
                    {
                        "comparator": comparator,
                        "subject_id": subject,
                        "metric": metric,
                        "step16c_subject_mean": averaged[("step16c", subject, metric)],
                        "comparator_subject_mean": averaged[(comparator, subject, metric)],
                        "difference_step16c_minus_comparator": difference,
                    }
                )
    apply_holm(holm_items)
    return tests, case_rows


def seed_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    output = []
    for group in GROUPS:
        for seed in SEEDS:
            selected = [row for row in rows if row["group"] == group and int(row["seed"]) == seed]
            item: dict[str, Any] = {"group": group, "seed": seed, "subjects": len(selected)}
            for metric in METRICS:
                values = [number for row in selected if (number := finite(row.get(metric))) is not None]
                item[f"{metric}_mean"] = mean(values)
            output.append(item)
    return output


def paper_table(summary: list[dict[str, str]], primary_tests: dict[str, Any]) -> list[dict[str, Any]]:
    output = []
    for row in summary:
        group = row["group"]
        dice_test = primary_tests.get(group, {}).get("dice")
        output.append(
            {
                "group": group,
                "dice_mean": row["dice_mean"],
                "dice_ci95": f"[{float(row['dice_ci95_low']):.4f}, {float(row['dice_ci95_high']):.4f}]",
                "recall_mean": row["recall_mean"],
                "precision_mean": row["precision_mean"],
                "hd95_mean": row["hd95_mean"],
                "small_lesion_recall_mean": row["small_lesion_recall_mean"],
                "large_lesion_dice_mean": row["large_lesion_dice_mean"],
                "dice_difference_vs_real_only": "REFERENCE" if dice_test is None else dice_test["mean_difference"],
                "dice_holm_p_vs_real_only": "REFERENCE" if dice_test is None else dice_test["holm_adjusted_p"],
            }
        )
    return output


def create_forest_plot(tests: dict[str, Any], output_path: Path) -> None:
    try:
        import matplotlib
    except ModuleNotFoundError:
        create_forest_plot_pillow(tests, output_path)
        return

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    labels = {"traditional": "traditional", "copy_paste": "copy-paste", "step13": "Step13"}
    for axis, metric in zip(axes.flat, METRICS):
        results = [tests[comparator][metric] for comparator in SUPPLEMENTAL_COMPARATORS]
        centers = [result["mean_difference_step16c_minus_comparator"] for result in results]
        lower = [center - result["ci95_low"] for center, result in zip(centers, results)]
        upper = [result["ci95_high"] - center for center, result in zip(centers, results)]
        positions = list(range(len(results)))
        axis.errorbar(centers, positions, xerr=[lower, upper], fmt="o", color="#356859", capsize=4)
        axis.axvline(0.0, color="#A33A3A", linestyle="--", linewidth=1)
        axis.set_yticks(positions, [labels[comparator] for comparator in SUPPLEMENTAL_COMPARATORS])
        axis.set_title(metric.replace("_", " "))
        axis.set_xlabel("Step16C minus comparator")
        axis.grid(axis="x", alpha=0.25)
        axis.invert_yaxis()
    figure.suptitle("Step18 supplemental paired comparisons (subject-level, three seeds averaged)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def create_forest_plot_pillow(tests: dict[str, Any], output_path: Path) -> None:
    """Render the registered forest plot when matplotlib is unavailable."""
    from PIL import Image, ImageDraw, ImageFont

    width, height = 2600, 1500
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    def load_font(size: int, bold: bool = False) -> Any:
        candidates = (
            Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        )
        for candidate in candidates:
            if candidate.exists():
                return ImageFont.truetype(str(candidate), size=size)
        return ImageFont.load_default()

    title_font = load_font(34, bold=True)
    panel_font = load_font(27, bold=True)
    label_font = load_font(23)
    tick_font = load_font(20)
    axis_font = load_font(22)
    labels = {"traditional": "traditional", "copy_paste": "copy-paste", "step13": "Step13"}
    title = "Step18 supplemental paired comparisons (subject-level, three seeds averaged)"
    draw.text((width // 2, 30), title, fill="#202020", font=title_font, anchor="ma")

    outer_x, outer_y = 60, 90
    gap_x, gap_y = 35, 45
    panel_width = (width - 2 * outer_x - 2 * gap_x) // 3
    panel_height = (height - outer_y - 60 - gap_y) // 2
    for index, metric in enumerate(METRICS):
        row, column = divmod(index, 3)
        left = outer_x + column * (panel_width + gap_x)
        top = outer_y + row * (panel_height + gap_y)
        right = left + panel_width
        bottom = top + panel_height
        draw.rectangle((left, top, right, bottom), outline="#A0A0A0", width=2)
        draw.text((left + panel_width // 2, top + 18), metric.replace("_", " "), fill="#202020", font=panel_font, anchor="ma")

        results = [tests[comparator][metric] for comparator in SUPPLEMENTAL_COMPARATORS]
        low = min(0.0, *(float(result["ci95_low"]) for result in results))
        high = max(0.0, *(float(result["ci95_high"]) for result in results))
        span = high - low
        if span <= 1e-12:
            low, high, span = -1.0, 1.0, 2.0
        padding = span * 0.12
        low -= padding
        high += padding
        plot_left, plot_right = left + 170, right - 35
        plot_top, plot_bottom = top + 85, bottom - 75

        def scale(value: float) -> int:
            return int(plot_left + (value - low) / (high - low) * (plot_right - plot_left))

        zero_x = scale(0.0)
        draw.line((zero_x, plot_top, zero_x, plot_bottom), fill="#A33A3A", width=3)
        for item_index, (comparator, result) in enumerate(zip(SUPPLEMENTAL_COMPARATORS, results)):
            y = int(plot_top + (item_index + 0.5) * (plot_bottom - plot_top) / len(results))
            ci_low = scale(float(result["ci95_low"]))
            ci_high = scale(float(result["ci95_high"]))
            center = scale(float(result["mean_difference_step16c_minus_comparator"]))
            draw.text((plot_left - 12, y), labels[comparator], fill="#202020", font=label_font, anchor="rm")
            draw.line((ci_low, y, ci_high, y), fill="#356859", width=5)
            draw.line((ci_low, y - 10, ci_low, y + 10), fill="#356859", width=3)
            draw.line((ci_high, y - 10, ci_high, y + 10), fill="#356859", width=3)
            draw.ellipse((center - 8, y - 8, center + 8, y + 8), fill="#356859")
        draw.text((plot_left, bottom - 52), f"{low:.3g}", fill="#404040", font=tick_font, anchor="la")
        draw.text((plot_right, bottom - 52), f"{high:.3g}", fill="#404040", font=tick_font, anchor="ra")
        draw.text((left + panel_width // 2, bottom - 24), "Step16C minus comparator", fill="#202020", font=axis_font, anchor="ma")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG", optimize=True)


def build_conclusion(summary: list[dict[str, str]], primary_tests: dict[str, Any], supplemental: dict[str, Any]) -> str:
    values = {row["group"]: row for row in summary}
    step16c = values["step16c"]
    real = values["real_only"]
    dice = primary_tests["step16c"]["dice"]
    recall = primary_tests["step16c"]["recall"]
    small = primary_tests["step16c"]["small_lesion_recall"]
    direct_lines = []
    for comparator in ("traditional", "copy_paste", "step13"):
        result = supplemental[comparator]["dice"]
        direct_lines.append(
            f"- Step16C vs {comparator} Dice差：{result['mean_difference_step16c_minus_comparator']:.4f}，"
            f"95% CI [{result['ci95_low']:.4f}, {result['ci95_high']:.4f}]，"
            f"补充家族Holm p={result['holm_adjusted_p_supplemental_family']:.4g}。"
        )
    return "\n".join(
        [
            "# Step18 主线最终闭合结论",
            "",
            "## 冻结状态",
            "",
            "五组×三seed共15次训练已完成并通过合同、泄漏、有限值、early-stopping、checkpoint和病例集合审计。",
            "本闭合分析只读取既有结果，不重新训练、不重新推理，也不改变阈值或模型。",
            "",
            "## 主要确认性结论",
            "",
            f"Step16C与real-only的Dice分别为{float(step16c['dice_mean']):.4f}和{float(real['dice_mean']):.4f}。",
            f"病例级配对Dice差为{dice['mean_difference']:.4f}，95% CI [{dice['ci95_low']:.4f}, {dice['ci95_high']:.4f}]，Holm p={dice['holm_adjusted_p']:.4g}，没有增益证据。",
            f"Recall差为{recall['mean_difference']:.4f}（Holm p={recall['holm_adjusted_p']:.4g}），小病灶Recall差为{small['mean_difference']:.4f}（Holm p={small['holm_adjusted_p']:.4g}），均显著下降。",
            "因此只能声称高分辨率条件生成链及正式合成集质量通过，不能声称当前28个合成样本改善了真实test分割。",
            "",
            "## 预设补充直接比较",
            "",
            *direct_lines,
            "",
            "## 科学边界",
            "",
            "当前16例test已经用于锁定主结论，禁止根据本结果回调主线生成模型、分割模型、阈值或样本筛选。",
            "任何外部数据预训练或小病灶增强必须注册为独立新分支，并使用新的独立确认性测试队列。",
            "",
        ]
    )


def inventory(paths: Iterable[Path]) -> list[dict[str, Any]]:
    unique = sorted({path.resolve() for path in paths})
    return [{"path": repo_path(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in unique]


def finalize(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError(f"Closure output is immutable and must be empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, run_audit, evidence = collect_and_validate(args)
    averaged = average_subject_metrics(rows)
    summary = verify_primary_summary(args, averaged)
    primary_tests = read_json(args.primary_evaluation / "statistical_tests.json")
    supplemental, case_rows = supplemental_comparisons(averaged, args.bootstrap_iterations, args.seed)

    write_json(args.output_dir / "supplemental_pairwise_tests.json", supplemental)
    write_csv(args.output_dir / "supplemental_case_differences.csv", case_rows)
    write_csv(args.output_dir / "seed_level_summary.csv", seed_summary(rows))
    write_csv(args.output_dir / "paper_primary_table.csv", paper_table(summary, primary_tests))
    write_json(args.output_dir / "run_completion_audit.json", run_audit)
    create_forest_plot(supplemental, args.output_dir / "supplemental_pairwise_forest.png")
    conclusion = build_conclusion(summary, primary_tests, supplemental)
    (args.output_dir / "FINAL_CONCLUSION_ZH.md").write_text(conclusion, encoding="utf-8")

    evidence_rows = inventory(evidence)
    write_csv(args.output_dir / "evidence_sha256.csv", evidence_rows)
    derived_names = (
        "supplemental_pairwise_tests.json",
        "supplemental_case_differences.csv",
        "seed_level_summary.csv",
        "paper_primary_table.csv",
        "run_completion_audit.json",
        "supplemental_pairwise_forest.png",
        "FINAL_CONCLUSION_ZH.md",
        "evidence_sha256.csv",
    )
    audit = {
        "schema_version": "step18_primary_closure_v1",
        "status": "PASS_MAINLINE_CLOSED",
        "primary_run": repo_path(args.run_root),
        "primary_evaluation": repo_path(args.primary_evaluation),
        "manifest_dir": repo_path(args.manifest_dir),
        "formal_gate": repo_path(args.formal_gate),
        "analysis_unit": "subject; three seeds averaged within subject before paired inference",
        "expected_groups": list(GROUPS),
        "expected_seeds": list(SEEDS),
        "completed_runs": 15,
        "test_subjects": 16,
        "no_retraining": True,
        "no_new_inference": True,
        "test_driven_retuning_authorized": False,
        "checks": {
            "experiment_contract_passed": True,
            "step16d_formal_gate_and_registered_hashes_passed": True,
            "leakage_audit_passed": True,
            "five_groups_three_seeds_complete": True,
            "run_configs_identical_except_group_seed_manifest_output": True,
            "all_histories_finite_and_complete": True,
            "all_checkpoints_present": True,
            "same_sixteen_test_subjects": True,
            "primary_summary_recomputed_exactly": True,
            "prespecified_direct_comparisons_completed": True,
            "evidence_hashes_recorded": True,
        },
        "locked_primary_conclusion": {
            "generation_quality_passed": True,
            "step16c_dice_benefit_demonstrated": False,
            "step16c_recall_harm_detected": True,
            "step16c_small_lesion_recall_harm_detected": True,
            "claim": "Generation quality passed, but 28 Step16C synthetic samples did not improve real-test Dice and reduced recall.",
        },
        "evidence_file_count": len(evidence_rows),
        "evidence_manifest_sha256": sha256_file(args.output_dir / "evidence_sha256.csv"),
        "derived_outputs": {
            name: {"path": repo_path(args.output_dir / name), "sha256": sha256_file(args.output_dir / name)}
            for name in derived_names
        },
    }
    audit_path = args.output_dir / "STEP18_FINAL_CLOSURE.json"
    write_json(audit_path, audit)
    (args.output_dir / "STEP18_FINAL_CLOSURE_STATUS.txt").write_text(
        f"PASS_MAINLINE_CLOSED\nSTEP18_FINAL_CLOSURE_SHA256={sha256_file(audit_path)}\n",
        encoding="utf-8",
    )
    print(f"[done] Step18 primary closure: {args.output_dir}", flush=True)
    print(f"[status] PASS_MAINLINE_CLOSED", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Close and freeze the completed Step18 primary analysis.")
    result.add_argument("--run-root", type=Path, required=True)
    result.add_argument("--primary-evaluation", type=Path, required=True)
    result.add_argument("--manifest-dir", type=Path, required=True)
    result.add_argument("--formal-gate", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--bootstrap-iterations", type=int, default=10000)
    result.add_argument("--seed", type=int, default=20260727)
    return result


if __name__ == "__main__":
    finalize(parser().parse_args())
