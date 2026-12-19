#!/usr/bin/env python3
"""Compare the archived base24 and frozen base40 Stage 2 validation runs."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw


EXPECTED_SEED = 20260726
EXPECTED_BASE_CHANNELS = (24, 40)
EXPECTED_DDIM_STEPS = 100
EXPECTED_GUIDANCE_SCALE = 1.0
EXPECTED_PRECISION = "fp32"
EXPECTED_ORACLE_SAMPLE_SEEDS = [20260901, 20260902]
EXPECTED_E2E_SAMPLE_SEEDS = [20260901, 20260902, 20260903, 20260904]
EXPECTED_AUDIT_STATUS = "NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW"
VIEWS = ("sagittal", "coronal", "axial")


def read_json_value(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_json(path: Path) -> Dict[str, Any]:
    value = read_json_value(path)
    if not isinstance(value, dict):
        raise RuntimeError("Expected a JSON object: %s" % path)
    return value


def write_json(path: Path, value: Dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def nested(value: Dict[str, Any], keys: Sequence[str]) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            raise RuntimeError("Missing required field: %s" % ".".join(keys))
        current = current[key]
    return current


def finite_number(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError("Non-finite metric: %s" % label)
    return number


def without_allowed_capacity_differences(contract: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(contract)
    result.pop("implementation_hashes", None)
    model = result.get("model_config")
    if not isinstance(model, dict):
        raise RuntimeError("Run contract has no model_config object.")
    model.pop("base_channels", None)
    return result


def validate_run(
    label: str,
    expected_channels: int,
    run_dir: Path,
    sample_dir: Path,
    audit_dir: Path,
) -> Dict[str, Any]:
    contract = read_json(run_dir / "run_contract.json")
    training = read_json(run_dir / "training_summary.json")
    history = read_json_value(run_dir / "training_history.json")
    sampling = read_json(sample_dir / "sampling_summary.json")
    audit = read_json(audit_dir / "stage2_audit_summary.json")

    model = nested(contract, ("model_config",))
    train_config = nested(contract, ("training",))
    if contract.get("formal") is not True:
        raise RuntimeError("%s is not a formal Stage 2 run." % label)
    if int(model.get("base_channels", -1)) != expected_channels:
        raise RuntimeError("%s must use base_channels=%d." % (label, expected_channels))
    if int(train_config.get("seed", -1)) != EXPECTED_SEED:
        raise RuntimeError("%s must use training seed %d." % (label, EXPECTED_SEED))
    if int(train_config.get("epochs", -1)) != 400:
        raise RuntimeError("%s must use 400 training epochs." % label)
    if int(train_config.get("batch_size", -1)) != 1:
        raise RuntimeError("%s must use physical batch size 1." % label)
    if int(train_config.get("gradient_accumulation_steps", -1)) != 4:
        raise RuntimeError("%s must use gradient accumulation 4." % label)
    if training.get("status") != "TRAINING_COMPLETE_REQUIRES_ORACLE_AND_END_TO_END_GATES":
        raise RuntimeError("%s training is not complete." % label)
    epochs_completed = int(training.get("epochs_completed", -1))
    if not 1 <= epochs_completed <= 400:
        raise RuntimeError("%s has an invalid completed-epoch count." % label)

    rows = history.get("history") if isinstance(history, dict) else None
    if rows is None and isinstance(history, list):
        rows = history
    if not isinstance(rows, list) or len(rows) != epochs_completed:
        raise RuntimeError("%s training history length differs from epochs_completed." % label)
    epochs = [int(row.get("epoch", -1)) for row in rows]
    if epochs != list(range(1, epochs_completed + 1)):
        raise RuntimeError("%s training history epochs are incomplete or unordered." % label)
    validation_epochs = [
        int(row["epoch"]) for row in rows if isinstance(row.get("validation"), dict)
    ]
    expected_validation_epochs = [1] + list(range(10, epochs_completed + 1, 10))
    if epochs_completed == 400:
        expected_validation_epochs = [1] + list(range(10, 401, 10))
    elif epochs_completed % 10 != 0:
        raise RuntimeError("%s stopped outside a registered validation epoch." % label)
    if validation_epochs != expected_validation_epochs:
        raise RuntimeError("%s fixed-validation schedule differs from the registered contract." % label)

    sample_subjects = sampling.get("subjects")
    audit_subjects = audit.get("subjects")
    if not isinstance(sample_subjects, list) or len(sample_subjects) != 10:
        raise RuntimeError("%s sampling must cover all ten validation subjects." % label)
    if sample_subjects != audit_subjects:
        raise RuntimeError("%s sampling/audit subject order differs." % label)
    if int(sampling.get("ddim_steps", -1)) != EXPECTED_DDIM_STEPS:
        raise RuntimeError("%s sampling is not DDIM100." % label)
    if float(sampling.get("guidance_scale", -1)) != EXPECTED_GUIDANCE_SCALE:
        raise RuntimeError("%s sampling is not CFG1.0." % label)
    if sampling.get("precision") != EXPECTED_PRECISION:
        raise RuntimeError("%s sampling is not FP32." % label)
    if sampling.get("oracle_sample_seeds") != EXPECTED_ORACLE_SAMPLE_SEEDS:
        raise RuntimeError("%s oracle sampling seeds differ from the frozen contract." % label)
    if sampling.get("e2e_sample_seeds") != EXPECTED_E2E_SAMPLE_SEEDS:
        raise RuntimeError("%s end-to-end sampling seeds differ from the frozen contract." % label)
    if audit.get("status") != EXPECTED_AUDIT_STATUS:
        raise RuntimeError("%s numeric audit did not pass: %s" % (label, audit.get("status")))
    if audit.get("flags") != [] or not all(bool(value) for value in nested(audit, ("checks",)).values()):
        raise RuntimeError("%s numeric audit contains a failed check." % label)
    if audit.get("random_generated_to_real_paired_error_computed") is not False:
        raise RuntimeError("%s incorrectly reports paired random-to-real error." % label)

    evidence = nested(contract, ("input_hashes",))
    if sampling.get("test_used") is not False or audit.get("test_used") is not False:
        raise RuntimeError("%s does not prove test isolation." % label)
    if contract.get("test_used") is not False or train_config.get("test_used", False) is not False:
        raise RuntimeError("%s training contract does not prove test isolation." % label)
    if training.get("test_used") is not False:
        raise RuntimeError("%s training summary does not prove test isolation." % label)
    if sampling.get("subjects") != nested(contract, ("split_subjects", "val")):
        raise RuntimeError("%s samples do not match the frozen validation split." % label)
    if audit.get("input_hashes") != evidence:
        raise RuntimeError("%s audit input evidence differs from its training contract." % label)

    return {
        "label": label,
        "base_channels": expected_channels,
        "run_dir": run_dir,
        "sample_dir": sample_dir,
        "audit_dir": audit_dir,
        "contract": contract,
        "training": training,
        "history": rows,
        "epochs_completed": epochs_completed,
        "sampling": sampling,
        "audit": audit,
    }


def validate_pair(base24: Dict[str, Any], base40: Dict[str, Any]) -> None:
    if without_allowed_capacity_differences(base24["contract"]) != without_allowed_capacity_differences(base40["contract"]):
        raise RuntimeError(
            "The two run contracts differ outside base_channels and implementation hashes; "
            "this is not a controlled capacity ablation."
        )
    if base24["sampling"]["subjects"] != base40["sampling"]["subjects"]:
        raise RuntimeError("The two runs use different validation subjects or order.")
    for field in ("oracle_sample_seeds", "e2e_sample_seeds", "ddim_steps", "guidance_scale", "precision"):
        if base24["sampling"].get(field) != base40["sampling"].get(field):
            raise RuntimeError("Sampling field differs between capacities: %s" % field)
    if base24["audit"].get("input_hashes") != base40["audit"].get("input_hashes"):
        raise RuntimeError("The two audits are not bound to the same frozen input evidence.")


def metric_rows(run: Dict[str, Any]) -> Dict[str, float]:
    audit = run["audit"]
    training = run["training"]
    gradient = nested(audit, ("gradient_recovery",))
    support = nested(audit, ("decoded_support",))
    manifold = nested(audit, ("manifold",))
    diversity = nested(audit, ("diversity",))
    response = nested(audit, ("condition_response",))
    q_contract = nested(audit, ("q_contract",))
    return {
        "best_fixed_mixed_selection_score": finite_number(
            training["best_fixed_mixed_selection_score"], "best_fixed_mixed_selection_score"
        ),
        "best_epoch": finite_number(training["best_epoch"], "best_epoch"),
        "q_max_abs": finite_number(q_contract["sampled_residual_D_max_abs"], "q_max_abs"),
        "oracle_manifold_fraction": finite_number(manifold["oracle_manifold_fraction"], "oracle_manifold_fraction"),
        "end_to_end_manifold_fraction": finite_number(manifold["end_to_end_manifold_fraction"], "end_to_end_manifold_fraction"),
        "minimum_generated_nn_train": finite_number(manifold["minimum_generated_nn_train"], "minimum_generated_nn_train"),
        "within_condition_diversity_median": finite_number(
            diversity["within_condition_end_to_end_median"], "within_condition_diversity_median"
        ),
        "lesion_response_ratio_median": finite_number(response["ratio_median"], "lesion_response_ratio_median"),
        "lesion_response_fraction_gt_1": finite_number(response["fraction_gt_1"], "lesion_response_fraction_gt_1"),
        "oracle_gradient_median": finite_number(gradient["oracle_median"], "oracle_gradient_median"),
        "end_to_end_gradient_median": finite_number(gradient["end_to_end_median"], "end_to_end_gradient_median"),
        "oracle_gradient_gap_to_true_full": abs(
            finite_number(gradient["oracle_median"], "oracle_gradient_median")
            - finite_number(gradient["true_full_median"], "true_full_median")
        ),
        "end_to_end_gradient_gap_to_true_full": abs(
            finite_number(gradient["end_to_end_median"], "end_to_end_gradient_median")
            - finite_number(gradient["true_full_median"], "true_full_median")
        ),
        "oracle_support_mae_median": finite_number(support["oracle_support_mae_median"], "oracle_support_mae_median"),
        "end_to_end_support_mae_median": finite_number(support["end_to_end_support_mae_median"], "end_to_end_support_mae_median"),
        "end_to_end_support_dice_median": finite_number(
            support["end_to_end_support_soft_dice_median"], "end_to_end_support_dice_median"
        ),
        "end_to_end_support_own_vs_shifted_mae_margin": finite_number(
            support["end_to_end_shifted_mae_mean"], "end_to_end_shifted_mae_mean"
        ) - finite_number(support["end_to_end_own_mae_mean"], "end_to_end_own_mae_mean"),
    }


def write_metric_csv(path: Path, left: Dict[str, float], right: Dict[str, float]) -> None:
    directions = {
        "best_fixed_mixed_selection_score": "lower_is_better_for_checkpoint_selection_only",
        "best_epoch": "descriptive",
        "q_max_abs": "lower_within_registered_limit",
        "oracle_manifold_fraction": "higher_within_registered_gate",
        "end_to_end_manifold_fraction": "higher_within_registered_gate",
        "minimum_generated_nn_train": "must_remain_above_memorization_floor",
        "within_condition_diversity_median": "must_remain_within_registered_interval",
        "lesion_response_ratio_median": "higher_above_registered_floor",
        "lesion_response_fraction_gt_1": "higher_above_registered_floor",
        "oracle_gradient_median": "must_remain_within_registered_interval",
        "end_to_end_gradient_median": "must_remain_within_registered_interval",
        "oracle_gradient_gap_to_true_full": "lower_is_closer_not_a_standalone_winner",
        "end_to_end_gradient_gap_to_true_full": "lower_is_closer_not_a_standalone_winner",
        "oracle_support_mae_median": "lower_within_registered_gate",
        "end_to_end_support_mae_median": "lower_within_registered_gate",
        "end_to_end_support_dice_median": "higher_within_registered_gate",
        "end_to_end_support_own_vs_shifted_mae_margin": "higher_positive_is_better_condition_alignment",
    }
    lines = ["metric,direction,base24,base40,base40_minus_base24"]
    for name in left:
        lines.append(
            "%s,%s,%.10g,%.10g,%.10g"
            % (name, directions[name], left[name], right[name], right[name] - left[name])
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def history_value(row: Dict[str, Any]) -> Optional[float]:
    validation = row.get("validation")
    sources = [validation] if isinstance(validation, dict) else []
    sources.append(row)
    for source in sources:
        value = source.get("fixed_mixed_selection_score")
        if value is not None:
            number = float(value)
            if math.isfinite(number):
                return number
    return None


def draw_training_curve(path: Path, runs: Iterable[Dict[str, Any]]) -> None:
    width, height = 1100, 620
    margin_left, margin_right, margin_top, margin_bottom = 90, 30, 60, 70
    series: List[Tuple[str, str, List[Tuple[int, float]]]] = []
    colors = ("#2374AB", "#D1495B")
    for run, color in zip(runs, colors):
        points = [
            (int(row["epoch"]), value)
            for row in run["history"]
            for value in [history_value(row)]
            if value is not None
        ]
        expected_points = 1 + run["epochs_completed"] // 10
        if len(points) != expected_points:
            raise RuntimeError(
                "%s history must contain %d fixed validation scores, observed %d."
                % (run["label"], expected_points, len(points))
            )
        series.append((run["label"], color, points))
    all_values = [value for _, _, points in series for _, value in points]
    low, high = min(all_values), max(all_values)
    padding = max((high - low) * 0.08, 1e-6)
    low -= padding
    high += padding

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    x0, x1 = margin_left, width - margin_right
    y0, y1 = margin_top, height - margin_bottom
    draw.rectangle((x0, y0, x1, y1), outline="#333333", width=2)
    for index in range(6):
        y = y0 + (y1 - y0) * index / 5
        value = high - (high - low) * index / 5
        draw.line((x0, y, x1, y), fill="#DDDDDD", width=1)
        draw.text((8, y - 7), "%.4f" % value, fill="#222222")
    for epoch in (1, 100, 200, 300, 400):
        x = x0 + (epoch - 1) / 399 * (x1 - x0)
        draw.line((x, y0, x, y1), fill="#EEEEEE", width=1)
        draw.text((x - 12, y1 + 12), str(epoch), fill="#222222")
    for label, color, points in series:
        pixels = [
            (
                x0 + (epoch - 1) / 399 * (x1 - x0),
                y1 - (value - low) / (high - low) * (y1 - y0),
            )
            for epoch, value in points
        ]
        if len(pixels) > 1:
            draw.line(pixels, fill=color, width=4)
        for x, y in pixels:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    draw.text((margin_left, 20), "Stage2 capacity ablation: fixed validation mixed score", fill="#111111")
    draw.text((width // 2 - 35, height - 30), "epoch", fill="#111111")
    draw.text((margin_left + 10, margin_top + 8), "lower is better; same fixed validation noise", fill="#555555")
    legend_x = width - 260
    for index, (label, color, _) in enumerate(series):
        y = 24 + index * 22
        draw.line((legend_x, y + 6, legend_x + 24, y + 6), fill=color, width=4)
        draw.text((legend_x + 32, y), label, fill="#111111")
    image.save(path)


def relabel_panel(panel: Image.Image, label: str) -> Image.Image:
    result = panel.copy().convert("RGB")
    draw = ImageDraw.Draw(result)
    draw.rectangle((0, 0, result.width, 23), fill="black")
    draw.text((4, 5), label, fill="white")
    return result


def compose_capacity_montage(
    path: Path,
    base24_path: Path,
    base40_path: Path,
    subjects: Sequence[str],
) -> None:
    left = Image.open(base24_path).convert("RGB")
    right = Image.open(base40_path).convert("RGB")
    if left.size != right.size:
        raise RuntimeError("Capacity montage dimensions differ for %s." % path.stem)
    columns, rows = 6, len(subjects)
    if left.width % columns or left.height % rows:
        raise RuntimeError("Unexpected Stage 2 montage grid dimensions: %s" % (left.size,))
    cell_width, cell_height = left.width // columns, left.height // rows
    output_columns = 8
    output = Image.new("RGB", (output_columns * cell_width, rows * cell_height), "black")
    labels = (
        "condition",
        "true-full",
        "true-low-only",
        "base24 oracle+Qres",
        "base40 oracle+Qres",
        "generated-low-only",
        "base24 end-to-end",
        "base40 end-to-end",
    )
    source_columns = (
        (right, 0),
        (right, 1),
        (right, 2),
        (left, 3),
        (right, 3),
        (right, 4),
        (left, 5),
        (right, 5),
    )
    for row, subject in enumerate(subjects):
        for column, ((source, source_column), label) in enumerate(zip(source_columns, labels)):
            box = (
                source_column * cell_width,
                row * cell_height,
                (source_column + 1) * cell_width,
                (row + 1) * cell_height,
            )
            title = "%s %s" % (subject, label) if column == 0 else label
            output.paste(relabel_panel(source.crop(box), title), (column * cell_width, row * cell_height))
    output.save(path)


def comparison_markdown(
    base24: Dict[str, Any],
    base40: Dict[str, Any],
    left: Dict[str, float],
    right: Dict[str, float],
) -> str:
    lines = [
        "# Step16C Stage2 base24 vs base40 单种子容量消融",
        "",
        "## 合同判定",
        "",
        "- 状态：`CONTROLLED_SINGLE_SEED_CAPACITY_ABLATION_REQUIRES_HUMAN_VISUAL_REVIEW`",
        "- 唯一改变的模型参数：`base_channels=24 -> 40`。",
        "- 两边训练 seed 均为 `20260726`，最大400 epochs并使用同一早停合同，physical/effective batch均为1/4。",
        "- 两边使用完全相同的10例validation、DDIM100、CFG1.0、FP32及oracle/end-to-end采样seed。",
        "- 16例test未访问；本消融不用于事后重新选择已预注册的base40主线。",
        "- 随机生成图像不是对应真实病例的配对预测，因此没有计算paired MAE/PSNR/SSIM。",
        "",
        "## 数值摘要",
        "",
        "| metric | base24 | base40 | base40-base24 |",
        "|---|---:|---:|---:|",
    ]
    for name in left:
        lines.append("| `%s` | %.6g | %.6g | %+.6g |" % (name, left[name], right[name], right[name] - left[name]))
    lines.extend([
        "",
        "## 解释边界",
        "",
        "训练selection score只说明固定validation去噪目标上的拟合；numeric audit说明样本是否满足预注册分布、Q约束、结构和条件响应门槛；最终图像质量仍必须逐病例检查三视图。不得只凭单一数值或单张最好看的图宣布胜者。",
        "",
        "本比较是同seed容量消融，不是两个独立重复。base40是否可进入正式双seed promotion，仍取决于base40 seed20260726自己的numeric/visual gate，以及之后完全相同配置的seed20260727。",
        "",
        "## 输出图",
        "",
        "- `training_curve_comparison.png`：相同固定validation噪声下的mixed selection score。",
        "- `capacity_sagittal.png`、`capacity_coronal.png`、`capacity_axial.png`：每个validation病例的base24/base40 oracle和end-to-end并排图。",
        "",
        "base24 checkpoint: `%s`" % base24["training"].get("best_checkpoint_sha256", "unknown"),
        "",
        "base40 checkpoint: `%s`" % base40["training"].get("best_checkpoint_sha256", "unknown"),
    ])
    return "\n".join(lines) + "\n"


def compare(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Comparison output directory is non-empty: %s" % args.output_dir)
    base24 = validate_run("base24", 24, args.base24_run, args.base24_samples, args.base24_audit)
    base40 = validate_run("base40", 40, args.base40_run, args.base40_samples, args.base40_audit)
    validate_pair(base24, base40)
    left, right = metric_rows(base24), metric_rows(base40)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_metric_csv(args.output_dir / "capacity_ablation_metrics.csv", left, right)
    draw_training_curve(args.output_dir / "training_curve_comparison.png", (base24, base40))
    subjects = base24["sampling"]["subjects"]
    for view in VIEWS:
        compose_capacity_montage(
            args.output_dir / ("capacity_%s.png" % view),
            args.base24_audit / ("stage2_%s.png" % view),
            args.base40_audit / ("stage2_%s.png" % view),
            subjects,
        )

    result = {
        "status": "CONTROLLED_SINGLE_SEED_CAPACITY_ABLATION_REQUIRES_HUMAN_VISUAL_REVIEW",
        "scientific_role": "exploratory_single_seed_capacity_ablation_not_model_reselection",
        "only_intended_model_difference": {"base_channels": [24, 40]},
        "training_seed": EXPECTED_SEED,
        "subjects": subjects,
        "sampling_contract": {
            "ddim_steps": EXPECTED_DDIM_STEPS,
            "guidance_scale": EXPECTED_GUIDANCE_SCALE,
            "precision": EXPECTED_PRECISION,
            "oracle_sample_seeds": base24["sampling"]["oracle_sample_seeds"],
            "e2e_sample_seeds": base24["sampling"]["e2e_sample_seeds"],
        },
        "base24": {
            "run": str(args.base24_run).replace("\\", "/"),
            "audit": str(args.base24_audit).replace("\\", "/"),
            "checkpoint_sha256": base24["training"].get("best_checkpoint_sha256"),
            "metrics": left,
        },
        "base40": {
            "run": str(args.base40_run).replace("\\", "/"),
            "audit": str(args.base40_audit).replace("\\", "/"),
            "checkpoint_sha256": base40["training"].get("best_checkpoint_sha256"),
            "metrics": right,
        },
        "base40_minus_base24": {name: right[name] - left[name] for name in left},
        "random_generated_to_real_paired_error_computed": False,
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "automatic_winner_declared": False,
        "next_gate": "Human paired review of all ten subjects in sagittal/coronal/axial montages.",
    }
    write_json(args.output_dir / "STAGE2_CAPACITY_ABLATION.json", result)
    (args.output_dir / "STAGE2_CAPACITY_ABLATION.md").write_text(
        comparison_markdown(base24, base40, left, right), encoding="utf-8"
    )
    print("[done] controlled Stage 2 capacity comparison -> %s" % args.output_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    result = argparse.ArgumentParser(description="Compare controlled Stage 2 base24/base40 validation results.")
    result.add_argument("--base24-run", type=Path, default=root / "outputs/step16c_stage2_qres64_seed20260726")
    result.add_argument(
        "--base24-samples", type=Path,
        default=root / "samples/step16c_stage2_qres64_bc24_seed20260726_val_ddim100_g1p0_ablation",
    )
    result.add_argument(
        "--base24-audit", type=Path,
        default=root / "evaluation/step16c_stage2_qres64_bc24_seed20260726_val_gate_ablation",
    )
    result.add_argument("--base40-run", type=Path, default=root / "outputs/step16c_stage2_qres64_bc40_seed20260726")
    result.add_argument(
        "--base40-samples", type=Path,
        default=root / "samples/step16c_stage2_qres64_bc40_seed20260726_val_ddim100_g1p0",
    )
    result.add_argument(
        "--base40-audit", type=Path,
        default=root / "evaluation/step16c_stage2_qres64_bc40_seed20260726_val_gate",
    )
    result.add_argument(
        "--output-dir", type=Path,
        default=root / "evaluation/step16c_stage2_capacity_bc24_vs_bc40_seed20260726",
    )
    return result


if __name__ == "__main__":
    compare(parser().parse_args())
