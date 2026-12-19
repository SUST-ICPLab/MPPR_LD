#!/usr/bin/env python3
"""Run the registered train-only inference-parameter sensitivity panel."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from step20_common import (
    BRANCH_LESION,
    BRANCH_NULL,
    EXPECTED_INPUT_SHAPE,
    STEP_ROOT,
    build_anatomical_support,
    decode_parent_normalized,
    downsample_blocks,
    ensure_empty_directory,
    file_record,
    gradient_energy,
    load_autoencoder,
    load_stage1,
    load_stage2,
    load_study_protocol,
    load_train_payload,
    low_normalization,
    make_anatomy_conditions,
    normalize_low,
    normalize_residual,
    null_conditions,
    parent_from_parts,
    repo_path,
    residual_scale,
    resolve_path,
    rms_distance_matrix,
    sample_stage1,
    sample_stage2,
    sha256_file,
    soft_dice,
    write_csv,
    write_json,
)


def gray_panel(array: np.ndarray, axis: int, index: int, label: str, size: int = 144) -> Image.Image:
    section = np.rot90(np.take(array, index, axis=axis))
    gray = np.clip((section + 1.0) * 127.5, 0, 255).astype(np.uint8)
    image = Image.fromarray(gray, mode="L").convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    panel = Image.new("RGB", (size, size + 22), "black")
    panel.paste(image, (0, 22))
    ImageDraw.Draw(panel).text((3, 4), label, fill="white")
    return panel


def condition_panel(condition: torch.Tensor, axis: int, index128: int, subject: str, size: int = 144) -> Image.Image:
    index64 = min(63, max(0, int(round((index128 + 0.5) / 2.0 - 0.5))))
    support = np.rot90(np.take(condition[2].numpy(), index64, axis=axis))
    lesion = np.rot90(np.take(condition[1].numpy(), index64, axis=axis))
    base = np.clip(support * 180.0, 0, 180).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    rgb[..., 0] = np.maximum(rgb[..., 0], (lesion > 0.5).astype(np.uint8) * 255)
    image = Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)
    panel = Image.new("RGB", (size, size + 22), "black")
    panel.paste(image, (0, 22))
    ImageDraw.Draw(panel).text((3, 4), "%s condition" % subject, fill="white")
    return panel


def center_from_condition(condition: torch.Tensor) -> Tuple[int, int, int]:
    weight = condition[1].float()
    coordinates = torch.nonzero(weight > 0, as_tuple=False)
    if coordinates.numel() == 0:
        coordinates = torch.nonzero(condition[2] > 0.25, as_tuple=False)
        weight = condition[2]
    if coordinates.numel() == 0:
        return 64, 64, 64
    values = weight[tuple(coordinates.t())]
    center64 = (coordinates.float() * values[:, None]).sum(0) / values.sum().clamp_min(1e-8)
    center128 = ((center64 + 0.5) * 2.0 - 0.5).round().long().clamp(0, 127)
    return tuple(int(value) for value in center128.tolist())


def compose(path: Path, rows: List[List[Image.Image]]) -> None:
    width = sum(panel.width for panel in rows[0])
    height = sum(row[0].height for row in rows)
    canvas = Image.new("RGB", (width, height), "black")
    y = 0
    for row in rows:
        x = 0
        for panel in row:
            canvas.paste(panel, (x, y))
            x += panel.width
        y += row[0].height
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def finite_median(values: List[float]) -> float:
    selected = [float(value) for value in values if math.isfinite(float(value))]
    return float(median(selected)) if selected else math.nan


def run(args: argparse.Namespace) -> None:
    protocol, parent = load_study_protocol(args.protocol)
    registered = resolve_path(protocol["registered_outputs"]["study_dir"])
    if args.output_dir.resolve() != registered:
        raise RuntimeError("Study output differs from the registered path.")
    if args.sample_batch_size != int(protocol["screen"]["sample_batch_size"]):
        raise RuntimeError("sample_batch_size differs from the registered runtime contract.")
    ensure_empty_directory(args.output_dir)
    write_json(args.output_dir / "EXECUTION_STARTED.json", {
        "status": "PARAMETER_STUDY_STARTED",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": file_record(args.protocol),
        "test_used": False,
    }, exclusive=True)

    device = torch.device(args.device)
    payload, train_indices = load_train_payload(parent)
    val_indices = [int(value) for value in payload["split_indices"]["val"]]
    metadata = payload["metadata"]
    subject_to_source = {str(metadata[index]["subject_id"]): int(index) for index in train_indices}
    subjects = [str(value) for value in protocol["screen"]["subject_ids"]]
    source_indices = [subject_to_source[subject] for subject in subjects]
    conditions16 = payload["conditions_16"][source_indices].float()
    conditions64 = payload["conditions_64"][source_indices].float()
    null16 = null_conditions(conditions16)
    null64 = null_conditions(conditions64)
    low_mean, low_std = low_normalization(payload, device)
    residual_rms = residual_scale(payload, device)

    real_low = normalize_low(payload["low_targets"].float(), low_mean.cpu(), low_std.cpu())
    train_low = real_low[train_indices]
    val_low = real_low[val_indices]
    validation_low_nn = rms_distance_matrix(val_low, train_low, device, args.distance_batch_size).min(dim=1).values
    low_manifold_limit = 1.5 * float(validation_low_nn.max())
    low_memorization_floor = 0.02 * float(validation_low_nn.median())
    train_residual = normalize_residual(payload["residual_targets"][train_indices].float(), residual_rms.cpu())
    thresholds = protocol["numeric_thresholds"]

    stage2_info = parent["stage2_model"]
    stage2_model, stage2_schedule, _ = load_stage2(resolve_path(stage2_info["path"]), stage2_info["sha256"], device)
    autoencoder_info = parent["autoencoder"]
    autoencoder = load_autoencoder(resolve_path(autoencoder_info["path"]), device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)

    sample_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    montage_records: List[Dict[str, Any]] = []
    for candidate in protocol["parameter_candidates"]:
        candidate_id = str(candidate["candidate_id"])
        print("[candidate] %s" % candidate_id, flush=True)
        candidate_images: Dict[Tuple[int, int, str], np.ndarray] = {}
        lows_by_branch: Dict[str, List[torch.Tensor]] = {BRANCH_LESION: [], BRANCH_NULL: []}
        residuals_by_branch: Dict[str, List[torch.Tensor]] = {BRANCH_LESION: [], BRANCH_NULL: []}
        q_values: List[float] = []
        low_errors: List[float] = []
        response_ratios: List[float] = []
        gradients: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
        support_maes: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
        shifted_maes: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
        support_dices: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}

        for model_variant in protocol["screen"]["stage1_model_variants"]:
            model_variant = int(model_variant)
            model_info = parent["stage1_models"][model_variant]
            stage1_model, stage1_schedule, _ = load_stage1(resolve_path(model_info["path"]), model_info["sha256"], device)
            stage1_seed = int(protocol["screen"]["stage1_sample_seeds"][model_variant])
            stage2_seed = int(protocol["screen"]["stage2_sample_seeds"][model_variant])
            lesion_low = sample_stage1(
                stage1_model, stage1_schedule, conditions16, stage1_seed, low_mean, low_std,
                device, args.sample_batch_size, int(candidate["stage1_ddim_steps"]), float(candidate["stage1_guidance_scale"]),
            )
            null_low = sample_stage1(
                stage1_model, stage1_schedule, null16, stage1_seed, low_mean, low_std,
                device, args.sample_batch_size, int(candidate["stage1_ddim_steps"]), float(candidate["stage1_guidance_scale"]),
            )
            del stage1_model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            lesion_residual = sample_stage2(
                stage2_model, stage2_schedule, lesion_low, conditions64, stage2_seed,
                low_mean, low_std, residual_rms, device, args.sample_batch_size,
                int(candidate["stage2_ddim_steps"]), float(candidate["stage2_guidance_scale"]),
            )
            null_residual = sample_stage2(
                stage2_model, stage2_schedule, null_low, null64, stage2_seed,
                low_mean, low_std, residual_rms, device, args.sample_batch_size,
                int(candidate["stage2_ddim_steps"]), float(candidate["stage2_guidance_scale"]),
            )
            lesion_parent = parent_from_parts(lesion_low, lesion_residual)
            null_parent = parent_from_parts(null_low, null_residual)
            q_values.extend([
                float(downsample_blocks(lesion_residual).abs().max()),
                float(downsample_blocks(null_residual).abs().max()),
            ])
            low_errors.extend([
                float((downsample_blocks(lesion_parent) - lesion_low).abs().max()),
                float((downsample_blocks(null_parent) - null_low).abs().max()),
            ])
            lows_by_branch[BRANCH_LESION].append(lesion_low)
            lows_by_branch[BRANCH_NULL].append(null_low)
            residuals_by_branch[BRANCH_LESION].append(lesion_residual)
            residuals_by_branch[BRANCH_NULL].append(null_residual)

            delta = (lesion_parent - null_parent).abs().mean(dim=1)
            for subject_position in range(len(subjects)):
                lesion_region = conditions64[subject_position, 1] > 0.5
                outside_region = (conditions64[subject_position, 2] > 0.25) & ~lesion_region
                inside = float(delta[subject_position][lesion_region].mean())
                outside = float(delta[subject_position][outside_region].mean())
                response_ratios.append(inside / max(outside, 1e-8))

            for branch, parent_tensor in ((BRANCH_LESION, lesion_parent), (BRANCH_NULL, null_parent)):
                for subject_position, subject in enumerate(subjects):
                    image = decode_parent_normalized(
                        autoencoder, parent_tensor[subject_position:subject_position + 1],
                        parent_mean, parent_std, device,
                    )
                    candidate_images[(subject_position, model_variant, branch)] = image
                    derived, stats = build_anatomical_support(image, np.zeros_like(image))
                    derived64 = make_anatomy_conditions(np.zeros_like(derived), derived, 64)[2]
                    own_mae = float((derived64 - conditions64[subject_position, 2]).abs().mean())
                    shifted = conditions64[(subject_position + 1) % len(subjects), 2]
                    shifted_mae = float((derived64 - shifted).abs().mean())
                    dice = soft_dice(derived64, conditions64[subject_position, 2])
                    gradient = gradient_energy(image)
                    finite = bool(np.isfinite(image).all())
                    intensity_ok = finite and float(image.min()) >= -1.001 and float(image.max()) <= 1.001 and float(image.std()) > 1e-5
                    support_ok = 0.05 <= float(stats["support_fraction"]) <= 0.65 and own_mae <= 2.0 * float(thresholds["decoded_support_mae_max"])
                    numeric_pass = finite and intensity_ok and support_ok
                    gradients[branch].append(gradient)
                    support_maes[branch].append(own_mae)
                    shifted_maes[branch].append(shifted_mae)
                    support_dices[branch].append(dice)
                    sample_rows.append({
                        "candidate_id": candidate_id,
                        "subject_id": subject,
                        "model_variant": model_variant,
                        "branch": branch,
                        "stage1_training_seed": int(model_info["training_seed"]),
                        "stage1_sample_seed": stage1_seed,
                        "stage2_sample_seed": stage2_seed,
                        **{field: candidate[field] for field in ("stage1_ddim_steps", "stage1_guidance_scale", "stage2_ddim_steps", "stage2_guidance_scale")},
                        "decoded_min": float(image.min()),
                        "decoded_max": float(image.max()),
                        "decoded_std": float(image.std()),
                        "gradient_energy": gradient,
                        "support_fraction": float(stats["support_fraction"]),
                        "support_mae": own_mae,
                        "support_shifted_mae": shifted_mae,
                        "support_soft_dice": dice,
                        "sample_numeric_pass": int(numeric_pass),
                    })

        low_nn: Dict[str, torch.Tensor] = {}
        residual_nn: Dict[str, torch.Tensor] = {}
        normalized_residuals: Dict[str, torch.Tensor] = {}
        for branch in (BRANCH_LESION, BRANCH_NULL):
            low_values = normalize_low(torch.cat(lows_by_branch[branch]), low_mean.cpu(), low_std.cpu())
            residual_values = normalize_residual(torch.cat(residuals_by_branch[branch]), residual_rms.cpu())
            normalized_residuals[branch] = residual_values
            low_nn[branch] = rms_distance_matrix(low_values, train_low, device, args.distance_batch_size).min(dim=1).values
            residual_nn[branch] = rms_distance_matrix(residual_values, train_residual, device, args.distance_batch_size).min(dim=1).values

        lesion_by_variant = torch.stack([
            normalize_residual(value, residual_rms.cpu()) for value in residuals_by_branch[BRANCH_LESION]
        ], dim=1)
        variant_distance = torch.sqrt(torch.mean(
            (lesion_by_variant[:, 0] - lesion_by_variant[:, 1]).square(), dim=(1, 2, 3, 4)
        ))
        variant_diversity_median = finite_median(variant_distance.tolist())
        channel_mean = normalized_residuals[BRANCH_LESION].mean(dim=(0, 2, 3, 4))
        channel_std = normalized_residuals[BRANCH_LESION].std(dim=(0, 2, 3, 4), unbiased=False)

        response_median = finite_median(response_ratios)
        response_fraction = float(np.mean(np.asarray(response_ratios) > 1.0))
        gradient_low, gradient_high = (float(value) for value in thresholds["decoded_gradient_interval_inclusive"])
        lesion_gradient = finite_median(gradients[BRANCH_LESION])
        null_gradient = finite_median(gradients[BRANCH_NULL])
        lesion_support = finite_median(support_maes[BRANCH_LESION])
        null_support = finite_median(support_maes[BRANCH_NULL])
        sample_pass = all(row["sample_numeric_pass"] == 1 for row in sample_rows if row["candidate_id"] == candidate_id)
        checks = {
            "all_samples_numeric_pass": sample_pass,
            "q_subspace": max(q_values) < float(thresholds["q_residual_D_max_abs_exclusive"]),
            "low_preservation": max(low_errors) < float(thresholds["parent_low_preservation_max_abs_exclusive"]),
            "lesion_low_manifold": float((low_nn[BRANCH_LESION] <= low_manifold_limit).float().mean()) >= 0.9,
            "null_low_manifold": float((low_nn[BRANCH_NULL] <= low_manifold_limit).float().mean()) >= 0.9,
            "low_not_memorized": min(float(low_nn[BRANCH_LESION].min()), float(low_nn[BRANCH_NULL].min())) >= low_memorization_floor,
            "lesion_residual_manifold": float((residual_nn[BRANCH_LESION] <= float(thresholds["manifold_rms_nn_train_max"])).float().mean()) >= float(thresholds["manifold_fraction_min"]),
            "null_residual_manifold": float((residual_nn[BRANCH_NULL] <= float(thresholds["manifold_rms_nn_train_max"])).float().mean()) >= float(thresholds["manifold_fraction_min"]),
            "residual_not_memorized": min(float(residual_nn[BRANCH_LESION].min()), float(residual_nn[BRANCH_NULL].min())) >= float(thresholds["memorization_rms_nn_train_min"]),
            "variant_diversity": float(thresholds["diversity_rms_interval_inclusive"][0]) <= variant_diversity_median <= float(thresholds["diversity_rms_interval_inclusive"][1]),
            "normalized_channel_means": bool((channel_mean.abs() <= float(thresholds["normalized_channel_abs_mean_max"])).all()),
            "normalized_channel_stds": bool(((channel_std >= float(thresholds["normalized_channel_std_interval_inclusive"][0])) & (channel_std <= float(thresholds["normalized_channel_std_interval_inclusive"][1]))).all()),
            "condition_response_median": response_median >= float(thresholds["condition_response_ratio_median_min"]),
            "condition_response_majority": response_fraction >= float(thresholds["condition_response_fraction_gt_1_min"]),
            "lesion_gradient": gradient_low <= lesion_gradient <= gradient_high,
            "null_gradient": gradient_low <= null_gradient <= gradient_high,
            "lesion_support": lesion_support <= float(thresholds["decoded_support_mae_max"]),
            "null_support": null_support <= float(thresholds["decoded_support_mae_max"]),
            "lesion_support_specific": lesion_support < finite_median(shifted_maes[BRANCH_LESION]),
            "null_support_specific": null_support < finite_median(shifted_maes[BRANCH_NULL]),
        }
        summary_rows.append({
            "candidate_id": candidate_id,
            **{field: candidate[field] for field in ("stage1_ddim_steps", "stage1_guidance_scale", "stage2_ddim_steps", "stage2_guidance_scale")},
            "numeric_pass": int(all(checks.values())),
            "failed_checks": ";".join(name for name, passed in checks.items() if not passed),
            "q_max_abs": max(q_values),
            "low_preservation_max_abs": max(low_errors),
            "lesion_low_nn_median": finite_median(low_nn[BRANCH_LESION].tolist()),
            "null_low_nn_median": finite_median(low_nn[BRANCH_NULL].tolist()),
            "lesion_residual_nn_median": finite_median(residual_nn[BRANCH_LESION].tolist()),
            "null_residual_nn_median": finite_median(residual_nn[BRANCH_NULL].tolist()),
            "variant_diversity_median": variant_diversity_median,
            "normalized_channel_mean": json.dumps([float(value) for value in channel_mean]),
            "normalized_channel_std": json.dumps([float(value) for value in channel_std]),
            "condition_response_ratio_median": response_median,
            "condition_response_fraction_gt_1": response_fraction,
            "lesion_gradient_median": lesion_gradient,
            "null_gradient_median": null_gradient,
            "lesion_support_mae_median": lesion_support,
            "null_support_mae_median": null_support,
            "lesion_support_dice_median": finite_median(support_dices[BRANCH_LESION]),
            "null_support_dice_median": finite_median(support_dices[BRANCH_NULL]),
            "checks_json": json.dumps(checks, sort_keys=True),
        })

        for axis, plane in enumerate(("sagittal", "coronal", "axial")):
            rows: List[List[Image.Image]] = []
            for subject_position, subject in enumerate(subjects):
                center = center_from_condition(conditions64[subject_position])
                panels = [condition_panel(conditions64[subject_position], axis, center[axis], subject)]
                for model_variant in protocol["screen"]["stage1_model_variants"]:
                    panels.append(gray_panel(candidate_images[(subject_position, int(model_variant), BRANCH_LESION)], axis, center[axis], "lesion v%d" % int(model_variant)))
                    panels.append(gray_panel(candidate_images[(subject_position, int(model_variant), BRANCH_NULL)], axis, center[axis], "null v%d" % int(model_variant)))
                rows.append(panels)
            path = args.output_dir / "montages" / candidate_id / ("%s.png" % plane)
            compose(path, rows)
            montage_records.append(file_record(path))
        del candidate_images
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del stage2_model, autoencoder
    write_csv(args.output_dir / "parameter_sample_metrics.csv", sample_rows)
    write_csv(args.output_dir / "parameter_candidate_summary.csv", summary_rows)
    eligible = [row["candidate_id"] for row in summary_rows if row["numeric_pass"] == 1]
    summary_path = args.output_dir / "PARAMETER_STUDY_SUMMARY.json"
    write_json(summary_path, {
        "schema_version": protocol["schema_version"],
        "status": "NUMERIC_COMPLETE_REQUIRES_MANUAL_PARAMETER_SELECTION",
        "protocol": file_record(args.protocol),
        "candidate_count": len(summary_rows),
        "sample_metric_rows": len(sample_rows),
        "screen_subjects": subjects,
        "numeric_eligible_candidates": eligible,
        "automatic_best_candidate": None,
        "automatic_best_claim_forbidden": True,
        "required_visual_review": "Review all three planes for every candidate before recording the parameter gate.",
        "montages": montage_records,
        "test_used": False,
    }, exclusive=True)
    write_json(args.output_dir / "RUN_RECEIPT.json", {
        "status": "PARAMETER_STUDY_COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256_file(args.protocol),
        "summary": file_record(summary_path),
        "sample_metrics": file_record(args.output_dir / "parameter_sample_metrics.csv"),
        "candidate_summary": file_record(args.output_dir / "parameter_candidate_summary.csv"),
        "test_used": False,
    }, exclusive=True)
    print("[done] Step20 parameter study: %s" % args.output_dir, flush=True)
    print("[eligible] %s" % ",".join(eligible), flush=True)
    print("[next] review every candidate montage and record one parameter-selection gate", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run the registered Step20 parameter study.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/STEP20_PARAMETER_STUDY.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "evaluation/step20_parameter_study_v1")
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--distance-batch-size", type=int, default=4)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
