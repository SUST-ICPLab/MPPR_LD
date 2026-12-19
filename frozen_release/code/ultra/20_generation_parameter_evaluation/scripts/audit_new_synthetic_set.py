#!/usr/bin/env python3
"""Independent numeric and exhaustive visual audit for the new Step20 dataset."""

from __future__ import annotations

import argparse
import math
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
    downsample_blocks,
    ensure_empty_directory,
    file_record,
    gradient_energy,
    load_study_protocol,
    load_train_payload,
    low_normalization,
    make_anatomy_conditions,
    normalize_low,
    normalize_residual,
    read_csv,
    read_json,
    read_nifti,
    require_hash,
    residual_scale,
    resolve_path,
    rms_distance_matrix,
    sha256_file,
    soft_dice,
    torch_load_compatible,
    upsample_blocks,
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
    if not bool((weight > 0).any()):
        weight = condition[2].float()
    coordinates = torch.nonzero(weight > 0, as_tuple=False)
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


def med(values: List[float]) -> float:
    values = [float(value) for value in values if math.isfinite(float(value))]
    return float(median(values)) if values else math.nan


def audit(args: argparse.Namespace) -> None:
    protocol, parent = load_study_protocol(args.protocol)
    registered_samples = resolve_path(protocol["registered_outputs"]["new_dataset_dir"])
    registered_audit = resolve_path(protocol["registered_outputs"]["new_dataset_audit_dir"])
    if args.sample_dir.resolve() != registered_samples or args.output_dir.resolve() != registered_audit:
        raise RuntimeError("Sample or audit path differs from the registered protocol.")
    ensure_empty_directory(args.output_dir)
    config_path = args.sample_dir / "sampling_config.json"
    receipt_path = args.sample_dir / "RUN_RECEIPT.json"
    manifest_path = args.sample_dir / "dataset_manifest.csv"
    latent_path = args.sample_dir / "new_synthetic_latents.pt"
    config = read_json(config_path)
    receipt = read_json(receipt_path)
    require_hash(config_path, receipt["sampling_config"]["sha256"], "Step20 sampling config")
    require_hash(manifest_path, receipt["dataset_manifest"]["sha256"], "Step20 dataset manifest")
    require_hash(latent_path, receipt["latent_payload"]["sha256"], "Step20 latent payload")
    if config.get("test_used") is not False or receipt.get("test_used") is not False:
        raise RuntimeError("Step20 export did not preserve test isolation.")

    samples = torch_load_compatible(latent_path, "cpu")
    expected_shapes = {
        "lesion_generated_low": (56, 2, 2, 16, 16, 16),
        "null_generated_low": (56, 2, 2, 16, 16, 16),
        "lesion_generated_residual": (56, 2, 2, 64, 64, 64),
        "null_generated_residual": (56, 2, 2, 64, 64, 64),
        "conditions_64": (56, 3, 64, 64, 64),
    }
    tensors: Dict[str, torch.Tensor] = {}
    for name, shape in expected_shapes.items():
        value = samples.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise RuntimeError("%s shape mismatch: %r" % (name, getattr(value, "shape", None)))
        tensors[name] = value.float()
    if not all(bool(torch.isfinite(value).all()) for value in tensors.values()):
        raise RuntimeError("Step20 latent payload contains NaN/Inf.")

    lesion_low = tensors["lesion_generated_low"]
    null_low = tensors["null_generated_low"]
    lesion_residual = tensors["lesion_generated_residual"]
    null_residual = tensors["null_generated_residual"]
    condition64 = tensors["conditions_64"]
    lesion_parent = upsample_blocks(lesion_low.flatten(0, 1)).reshape(56, 2, 2, 64, 64, 64) + lesion_residual
    null_parent = upsample_blocks(null_low.flatten(0, 1)).reshape(56, 2, 2, 64, 64, 64) + null_residual
    q_max = max(
        float(downsample_blocks(lesion_residual.flatten(0, 1)).abs().max()),
        float(downsample_blocks(null_residual.flatten(0, 1)).abs().max()),
    )
    low_error = max(
        float((downsample_blocks(lesion_parent.flatten(0, 1)) - lesion_low.flatten(0, 1)).abs().max()),
        float((downsample_blocks(null_parent.flatten(0, 1)) - null_low.flatten(0, 1)).abs().max()),
    )

    payload, train_indices = load_train_payload(parent)
    val_indices = [int(value) for value in payload["split_indices"]["val"]]
    device = torch.device(args.device)
    low_mean, low_std = low_normalization(payload, "cpu")
    scale = residual_scale(payload, "cpu")
    real_low = normalize_low(payload["low_targets"].float(), low_mean, low_std)
    train_low = real_low[train_indices]
    val_low = real_low[val_indices]
    validation_low_nn = rms_distance_matrix(val_low, train_low, device, args.distance_batch_size).min(dim=1).values
    low_limit = 1.5 * float(validation_low_nn.max())
    low_floor = 0.02 * float(validation_low_nn.median())
    train_residual = normalize_residual(payload["residual_targets"][train_indices].float(), scale)
    lesion_residual_normalized = normalize_residual(lesion_residual.flatten(0, 1), scale)
    null_residual_normalized = normalize_residual(null_residual.flatten(0, 1), scale)
    low_nn = {
        BRANCH_LESION: rms_distance_matrix(normalize_low(lesion_low.flatten(0, 1), low_mean, low_std), train_low, device, args.distance_batch_size).min(dim=1).values,
        BRANCH_NULL: rms_distance_matrix(normalize_low(null_low.flatten(0, 1), low_mean, low_std), train_low, device, args.distance_batch_size).min(dim=1).values,
    }
    residual_nn = {
        BRANCH_LESION: rms_distance_matrix(lesion_residual_normalized, train_residual, device, args.distance_batch_size).min(dim=1).values,
        BRANCH_NULL: rms_distance_matrix(null_residual_normalized, train_residual, device, args.distance_batch_size).min(dim=1).values,
    }
    lesion_by_variant = lesion_residual_normalized.reshape(56, 2, 2, 64, 64, 64)
    variant_distance = torch.sqrt(torch.mean(
        (lesion_by_variant[:, 0] - lesion_by_variant[:, 1]).square(), dim=(1, 2, 3, 4)
    ))
    variant_diversity_median = med(variant_distance.tolist())
    channel_mean = lesion_residual_normalized.mean(dim=(0, 2, 3, 4))
    channel_std = lesion_residual_normalized.std(dim=(0, 2, 3, 4), unbiased=False)

    subjects = [str(row["subject_id"]) for row in samples["metadata"]]
    response_rows: List[Dict[str, Any]] = []
    response_ratios: List[float] = []
    delta = (lesion_parent - null_parent).abs().mean(dim=2)
    for subject_index, subject in enumerate(subjects):
        lesion_region = condition64[subject_index, 1] > 0.5
        outside_region = (condition64[subject_index, 2] > 0.25) & ~lesion_region
        for variant in range(2):
            inside = float(delta[subject_index, variant][lesion_region].mean())
            outside = float(delta[subject_index, variant][outside_region].mean())
            ratio = inside / max(outside, 1e-8)
            response_ratios.append(ratio)
            response_rows.append({
                "subject_id": subject,
                "variant": variant,
                "lesion_region_paired_delta": inside,
                "nonlesion_support_paired_delta": outside,
                "lesion_to_nonlesion_response_ratio": ratio,
            })

    manifest = read_csv(manifest_path)
    if len(manifest) != 224 or len({row["sample_id"] for row in manifest}) != 224:
        raise RuntimeError("Step20 manifest must contain 224 unique samples.")
    by_key = {(row["subject_id"], int(row["variant"]), row["branch"]): row for row in manifest}
    if len(by_key) != 224:
        raise RuntimeError("Step20 manifest has duplicate subject/variant/branch keys.")
    source_position = {subject: index for index, subject in enumerate(subjects)}
    decoded_paths: Dict[Tuple[str, int, str], Path] = {}
    numeric_rows: List[Dict[str, Any]] = []
    gradients: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
    support_maes: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
    shifted_maes: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
    support_dices: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
    for row in manifest:
        subject = row["subject_id"]
        variant = int(row["variant"])
        branch = row["branch"]
        index = source_position[subject]
        image_path = resolve_path(row["image_path"])
        mask_path = resolve_path(row["annotation_path"])
        require_hash(image_path, row["image_sha256"], "Step20 generated image")
        require_hash(mask_path, row["annotation_sha256"], "Step20 annotation")
        image, spacing = read_nifti(image_path)
        mask, mask_spacing = read_nifti(mask_path)
        finite = bool(np.isfinite(image).all())
        shape_ok = image.shape == EXPECTED_INPUT_SHAPE and mask.shape == EXPECTED_INPUT_SHAPE
        geometry_ok = tuple(round(value, 6) for value in spacing) == tuple(round(value, 6) for value in mask_spacing)
        mask_binary = set(np.unique(mask).tolist()) <= {0.0, 1.0}
        label_ok = mask_binary and (bool((mask > 0.5).any()) == (branch == BRANCH_LESION))
        semantics_ok = row["annotation_semantics"] == (
            "conditioning_lesion_mask_not_model_prediction" if branch == BRANCH_LESION else "verified_all_zero_no_lesion_mask"
        )
        intensity_ok = finite and float(image.min()) >= -1.001 and float(image.max()) <= 1.001 and float(image.std()) > 1e-5
        derived, stats = build_anatomical_support(image, np.zeros_like(image))
        derived64 = make_anatomy_conditions(np.zeros_like(derived), derived, 64)[2]
        own_mae = float((derived64 - condition64[index, 2]).abs().mean())
        shifted_mae = float((derived64 - condition64[(index + 1) % 56, 2]).abs().mean())
        dice = soft_dice(derived64, condition64[index, 2])
        gradient = gradient_energy(image)
        support_ok = 0.05 <= float(stats["support_fraction"]) <= 0.65 and own_mae <= 2.0 * float(protocol["numeric_thresholds"]["decoded_support_mae_max"])
        numeric_pass = finite and shape_ok and geometry_ok and label_ok and semantics_ok and intensity_ok and support_ok
        decoded_paths[(subject, variant, branch)] = image_path
        gradients[branch].append(gradient)
        support_maes[branch].append(own_mae)
        shifted_maes[branch].append(shifted_mae)
        support_dices[branch].append(dice)
        numeric_rows.append({
            "sample_index": int(row["sample_index"]),
            "sample_id": row["sample_id"],
            "subject_id": subject,
            "branch": branch,
            "variant": variant,
            "finite": int(finite),
            "shape_ok": int(shape_ok),
            "geometry_ok": int(geometry_ok),
            "label_semantics_ok": int(label_ok and semantics_ok),
            "intensity_ok": int(intensity_ok),
            "support_hard_qc_ok": int(support_ok),
            "gradient_energy": gradient,
            "support_mae": own_mae,
            "support_shifted_mae": shifted_mae,
            "support_soft_dice": dice,
            "numeric_qc_pass": int(numeric_pass),
            "manual_gate_pass": 0,
            "qc_pass": 0,
            "status": "NUMERIC_PASS_PENDING_MANUAL_GATE" if numeric_pass else "NUMERIC_FAIL",
        })

    montage_records: List[Dict[str, Any]] = []
    page_size = 8
    for axis, plane in enumerate(("sagittal", "coronal", "axial")):
        for page_start in range(0, len(subjects), page_size):
            rows: List[List[Image.Image]] = []
            for subject in subjects[page_start:page_start + page_size]:
                index = source_position[subject]
                center = center_from_condition(condition64[index])
                panels = [condition_panel(condition64[index], axis, center[axis], subject)]
                for variant in range(2):
                    lesion_image, _ = read_nifti(decoded_paths[(subject, variant, BRANCH_LESION)])
                    null_image, _ = read_nifti(decoded_paths[(subject, variant, BRANCH_NULL)])
                    panels.append(gray_panel(lesion_image, axis, center[axis], "lesion v%d" % variant))
                    panels.append(gray_panel(null_image, axis, center[axis], "null v%d" % variant))
                rows.append(panels)
            path = args.output_dir / "montages" / ("step20_%s_page_%02d.png" % (plane, page_start // page_size + 1))
            compose(path, rows)
            montage_records.append(file_record(path))

    thresholds = protocol["numeric_thresholds"]
    gradient_low, gradient_high = [float(value) for value in thresholds["decoded_gradient_interval_inclusive"]]
    response_median = med(response_ratios)
    response_fraction = float(np.mean(np.asarray(response_ratios) > 1.0))
    checks = {
        "all_latents_finite": True,
        "q_subspace": q_max < float(thresholds["q_residual_D_max_abs_exclusive"]),
        "low_preservation": low_error < float(thresholds["parent_low_preservation_max_abs_exclusive"]),
        "lesion_low_manifold": float((low_nn[BRANCH_LESION] <= low_limit).float().mean()) >= 0.9,
        "null_low_manifold": float((low_nn[BRANCH_NULL] <= low_limit).float().mean()) >= 0.9,
        "low_not_memorized": min(float(low_nn[BRANCH_LESION].min()), float(low_nn[BRANCH_NULL].min())) >= low_floor,
        "lesion_residual_manifold": float((residual_nn[BRANCH_LESION] <= float(thresholds["manifold_rms_nn_train_max"])).float().mean()) >= float(thresholds["manifold_fraction_min"]),
        "null_residual_manifold": float((residual_nn[BRANCH_NULL] <= float(thresholds["manifold_rms_nn_train_max"])).float().mean()) >= float(thresholds["manifold_fraction_min"]),
        "residual_not_memorized": min(float(residual_nn[BRANCH_LESION].min()), float(residual_nn[BRANCH_NULL].min())) >= float(thresholds["memorization_rms_nn_train_min"]),
        "variant_diversity": float(thresholds["diversity_rms_interval_inclusive"][0]) <= variant_diversity_median <= float(thresholds["diversity_rms_interval_inclusive"][1]),
        "normalized_channel_means": bool((channel_mean.abs() <= float(thresholds["normalized_channel_abs_mean_max"])).all()),
        "normalized_channel_stds": bool(((channel_std >= float(thresholds["normalized_channel_std_interval_inclusive"][0])) & (channel_std <= float(thresholds["normalized_channel_std_interval_inclusive"][1]))).all()),
        "condition_response_median": response_median >= float(thresholds["condition_response_ratio_median_min"]),
        "condition_response_majority": response_fraction >= float(thresholds["condition_response_fraction_gt_1_min"]),
        "lesion_gradient": gradient_low <= med(gradients[BRANCH_LESION]) <= gradient_high,
        "null_gradient": gradient_low <= med(gradients[BRANCH_NULL]) <= gradient_high,
        "lesion_support": med(support_maes[BRANCH_LESION]) <= float(thresholds["decoded_support_mae_max"]),
        "null_support": med(support_maes[BRANCH_NULL]) <= float(thresholds["decoded_support_mae_max"]),
        "lesion_support_specific": med(support_maes[BRANCH_LESION]) < med(shifted_maes[BRANCH_LESION]),
        "null_support_specific": med(support_maes[BRANCH_NULL]) < med(shifted_maes[BRANCH_NULL]),
        "all_224_samples_numeric_pass": all(row["numeric_qc_pass"] == 1 for row in numeric_rows),
        "all_56_sources_present": len(set(row["subject_id"] for row in manifest)) == 56,
        "test_not_used": all(row.get("test_used") == "False" for row in manifest),
    }
    flags = [name for name, passed in checks.items() if not passed]
    write_csv(args.output_dir / "numeric_sample_qc.csv", numeric_rows)
    write_csv(args.output_dir / "condition_response.csv", response_rows)
    summary_path = args.output_dir / "NEW_SYNTHETIC_AUDIT_SUMMARY.json"
    write_json(summary_path, {
        "schema_version": protocol["schema_version"],
        "status": "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL",
        "flags": flags,
        "checks": checks,
        "protocol": file_record(args.protocol),
        "sampling_config": file_record(config_path),
        "latent_payload": file_record(latent_path),
        "dataset_manifest": file_record(manifest_path),
        "counts": {"source_subjects": 56, BRANCH_LESION: 112, BRANCH_NULL: 112, "total": 224},
        "q_max_abs": q_max,
        "low_preservation_max_abs": low_error,
        "manifold": {
            "lesion_low_fraction": float((low_nn[BRANCH_LESION] <= low_limit).float().mean()),
            "null_low_fraction": float((low_nn[BRANCH_NULL] <= low_limit).float().mean()),
            "lesion_residual_fraction": float((residual_nn[BRANCH_LESION] <= float(thresholds["manifold_rms_nn_train_max"])).float().mean()),
            "null_residual_fraction": float((residual_nn[BRANCH_NULL] <= float(thresholds["manifold_rms_nn_train_max"])).float().mean()),
        },
        "diversity": {
            "lesion_variant_median": variant_diversity_median,
            "normalized_channel_mean": [float(value) for value in channel_mean],
            "normalized_channel_std": [float(value) for value in channel_std],
        },
        "condition_response": {"ratio_median": response_median, "fraction_gt_1": response_fraction},
        "decoded": {
            "lesion_gradient_median": med(gradients[BRANCH_LESION]),
            "null_gradient_median": med(gradients[BRANCH_NULL]),
            "lesion_support_mae_median": med(support_maes[BRANCH_LESION]),
            "null_support_mae_median": med(support_maes[BRANCH_NULL]),
            "lesion_support_dice_median": med(support_dices[BRANCH_LESION]),
            "null_support_dice_median": med(support_dices[BRANCH_NULL]),
        },
        "annotation_semantics": "lesion annotation is the exported conditioning mask, not a model prediction",
        "montages": montage_records,
        "visual_review_scope": "Review all 21 pages covering 56 subjects, two variants and both branches in three planes.",
        "test_used": False,
    }, exclusive=True)
    (args.output_dir / "AUDIT_STATUS.txt").write_text(
        ("NUMERIC_PASS_REQUIRES_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL") + "\nSUMMARY_SHA256=%s\n" % sha256_file(summary_path),
        encoding="utf-8",
    )
    print("[done] Step20 dataset audit: %s" % args.output_dir, flush=True)
    print("[status] %s" % ("NUMERIC_PASS_REQUIRES_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL"), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit the new Step20 paired synthetic dataset.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/STEP20_PARAMETER_STUDY.json")
    result.add_argument("--sample-dir", type=Path, default=STEP_ROOT / "outputs/step20_new_synthetic_v1")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "evaluation/step20_new_synthetic_v1_audit")
    result.add_argument("--distance-batch-size", type=int, default=4)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
