#!/usr/bin/env python3
"""Independent numeric and exhaustive visual QC for Step16D formal samples."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from formal_synthesis_common import (
    BRANCH_LESION,
    BRANCH_NULL,
    EXPECTED_INPUT_SHAPE,
    EXPECTED_TRAIN_COUNT,
    EXPECTED_VARIANTS,
    STEP_ROOT,
    build_anatomical_support,
    downsample_blocks,
    ensure_empty_directory,
    gradient_energy,
    load_and_verify_protocol,
    load_train_payload,
    low_normalization,
    make_anatomy_conditions,
    normalize_low,
    normalize_residual,
    read_json,
    read_nifti,
    repo_path,
    require_hash,
    residual_scale,
    resolve_registered_path,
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


def condition_panel(condition: torch.Tensor, axis: int, index128: int, label: str, size: int = 144) -> Image.Image:
    index64 = min(63, max(0, int(round((index128 + 0.5) / 2.0 - 0.5))))
    support = np.rot90(np.take(condition[2].numpy(), index64, axis=axis))
    lesion = np.rot90(np.take(condition[1].numpy(), index64, axis=axis))
    base = np.clip(support * 180.0, 0, 180).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    rgb[..., 0] = np.maximum(rgb[..., 0], (lesion > 0.5).astype(np.uint8) * 255)
    image = Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)
    panel = Image.new("RGB", (size, size + 22), "black")
    panel.paste(image, (0, 22))
    ImageDraw.Draw(panel).text((3, 4), label, fill="white")
    return panel


def center_from_condition(condition: torch.Tensor) -> Tuple[int, int, int]:
    weight = condition[1].float()
    if not bool((weight > 0).any()):
        weight = condition[2].float()
    coordinates = torch.nonzero(weight > 0, as_tuple=False)
    if coordinates.numel() == 0:
        return 64, 64, 64
    values = weight[weight > 0]
    center64 = (coordinates.float() * values[:, None]).sum(0) / values.sum().clamp_min(1e-8)
    center128 = ((center64 + 0.5) * 2.0 - 0.5).round().long().clamp(0, 127)
    center_values = center128.tolist()
    return int(center_values[0]), int(center_values[1]), int(center_values[2])


def compose_page(path: Path, rows: List[List[Image.Image]]) -> None:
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


def quantile_median(values: List[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64))) if values else math.nan


def audit(args: argparse.Namespace) -> None:
    protocol = load_and_verify_protocol(args.protocol)
    if args.distance_batch_size != int(protocol["formal_qc"]["distance_batch_size"]):
        raise ValueError("Formal audit is frozen to distance_batch_size=%d." % int(protocol["formal_qc"]["distance_batch_size"]))
    registered_audit = resolve_registered_path(protocol["registered_outputs"]["audit_dir"])
    if args.output_dir.resolve() != registered_audit:
        raise RuntimeError("Audit directory differs from the preregistered path.")
    ensure_empty_directory(args.output_dir)
    registered_sample_dir = resolve_registered_path(protocol["registered_outputs"]["output_dir"])
    if args.sample_dir.resolve() != registered_sample_dir:
        raise RuntimeError("Sample directory differs from the preregistered path.")

    config_path = args.sample_dir / "sampling_config.json"
    latent_path = args.sample_dir / "formal_synthetic_latents.pt"
    receipt_path = args.sample_dir / "RUN_RECEIPT.json"
    qc_path = args.sample_dir / "generated_qc.csv"
    config = read_json(config_path)
    receipt = read_json(receipt_path)
    require_hash(latent_path, config["latent_payload_sha256"], "formal latent payload")
    require_hash(config_path, receipt["sampling_config_sha256"], "sampling config")
    require_hash(latent_path, receipt["latent_payload_sha256"], "receipt latent payload")
    require_hash(qc_path, receipt["generated_qc_sha256"], "initial QC table")
    if config.get("protocol_sha256") != sha256_file(args.protocol) or receipt.get("protocol_sha256") != sha256_file(args.protocol):
        raise RuntimeError("Generated artifacts were bound to another protocol.")
    if config.get("test_used") is not False or receipt.get("test_used") is not False:
        raise RuntimeError("Formal sample receipt does not prove test isolation.")

    samples = torch_load_compatible(latent_path, "cpu")
    expected_shapes = {
        "lesion_generated_low": (56, 2, 2, 16, 16, 16),
        "null_generated_low": (56, 2, 2, 16, 16, 16),
        "lesion_generated_residual": (56, 2, 2, 64, 64, 64),
        "null_generated_residual": (56, 2, 2, 64, 64, 64),
        "conditions_64": (56, 3, 64, 64, 64),
    }
    observed: Dict[str, torch.Tensor] = {}
    for name, shape in expected_shapes.items():
        value = samples.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise RuntimeError("%s shape mismatch: expected=%r observed=%r" % (name, shape, getattr(value, "shape", None)))
        observed[name] = value.float()
    if not all(bool(torch.isfinite(value).all()) for value in observed.values()):
        raise RuntimeError("Formal latent payload contains NaN/Inf.")
    payload, train_indices = load_train_payload(protocol)
    val_indices = [int(value) for value in payload["split_indices"]["val"]]
    train_residual = payload["residual_targets"][train_indices].float()
    scale = residual_scale(payload, "cpu")
    lesion_residual = observed["lesion_generated_residual"]
    null_residual = observed["null_generated_residual"]
    lesion_low = observed["lesion_generated_low"]
    null_low = observed["null_generated_low"]
    condition64 = observed["conditions_64"]
    lesion_parent = upsample_blocks(lesion_low.flatten(0, 1)).reshape(56, EXPECTED_VARIANTS, 2, 64, 64, 64) + lesion_residual
    null_parent = upsample_blocks(null_low.flatten(0, 1)).reshape(56, EXPECTED_VARIANTS, 2, 64, 64, 64) + null_residual

    q_max = max(
        float(downsample_blocks(lesion_residual.flatten(0, 1)).abs().max()),
        float(downsample_blocks(null_residual.flatten(0, 1)).abs().max()),
    )
    lesion_low_error = float((downsample_blocks(lesion_parent.flatten(0, 1)) - lesion_low.flatten(0, 1)).abs().max())
    null_low_error = float((downsample_blocks(null_parent.flatten(0, 1)) - null_low.flatten(0, 1)).abs().max())
    train_normalized = normalize_residual(train_residual, scale)
    lesion_normalized = normalize_residual(lesion_residual.flatten(0, 1), scale)
    null_normalized = normalize_residual(null_residual.flatten(0, 1), scale)
    device = torch.device(args.device)
    lesion_nn = rms_distance_matrix(lesion_normalized, train_normalized, device, args.distance_batch_size).min(dim=1).values
    null_nn = rms_distance_matrix(null_normalized, train_normalized, device, args.distance_batch_size).min(dim=1).values
    variant_distances = torch.sqrt(torch.mean((lesion_normalized.reshape(56, 2, -1)[:, 0] - lesion_normalized.reshape(56, 2, -1)[:, 1]).square(), dim=1))
    channel_mean = lesion_normalized.mean(dim=(0, 2, 3, 4))
    channel_std = lesion_normalized.std(dim=(0, 2, 3, 4), unbiased=False)
    low_mean, low_std = low_normalization(payload, "cpu")
    real_low_normalized = normalize_low(payload["low_targets"].float(), low_mean, low_std)
    train_low_normalized = real_low_normalized[train_indices]
    val_low_normalized = real_low_normalized[val_indices]
    lesion_low_normalized = normalize_low(lesion_low.flatten(0, 1), low_mean, low_std)
    null_low_normalized = normalize_low(null_low.flatten(0, 1), low_mean, low_std)
    validation_low_nn = rms_distance_matrix(val_low_normalized, train_low_normalized, device, args.distance_batch_size).min(dim=1).values
    lesion_low_nn = rms_distance_matrix(lesion_low_normalized, train_low_normalized, device, args.distance_batch_size).min(dim=1).values
    null_low_nn = rms_distance_matrix(null_low_normalized, train_low_normalized, device, args.distance_batch_size).min(dim=1).values
    low_manifold_limit = 1.5 * float(validation_low_nn.max())
    low_memorization_floor = 0.02 * float(validation_low_nn.median())
    lesion_low_manifold_fraction = float((lesion_low_nn <= low_manifold_limit).float().mean())
    null_low_manifold_fraction = float((null_low_nn <= low_manifold_limit).float().mean())

    full_delta = (lesion_parent - null_parent).abs().mean(dim=2)
    response_ratios: List[float] = []
    response_rows: List[Dict[str, Any]] = []
    subjects = [str(row["subject_id"]) for row in samples["metadata"]]
    for subject_index, subject in enumerate(subjects):
        lesion_region = condition64[subject_index, 1] > 0.5
        support_region = (condition64[subject_index, 2] > 0.25) & ~lesion_region
        for variant in range(EXPECTED_VARIANTS):
            inside = float(full_delta[subject_index, variant][lesion_region].mean()) if bool(lesion_region.any()) else math.nan
            outside = float(full_delta[subject_index, variant][support_region].mean()) if bool(support_region.any()) else math.nan
            ratio = inside / max(outside, 1e-8) if math.isfinite(inside) and math.isfinite(outside) else math.nan
            if math.isfinite(ratio):
                response_ratios.append(ratio)
            response_rows.append({
                "subject_id": subject,
                "variant": variant,
                "lesion_region_paired_delta": inside,
                "nonlesion_support_paired_delta": outside,
                "lesion_to_nonlesion_response_ratio": ratio,
            })

    metadata_rows = config.get("condition_metadata") or []
    if len(metadata_rows) != 224:
        raise RuntimeError("Sampling config must describe all 224 formal images.")
    by_key = {(str(row["subject_id"]), int(row["variant"]), str(row["branch"])): row for row in metadata_rows}
    if len(by_key) != 224:
        raise RuntimeError("Sampling config contains duplicate subject/variant/branch records.")
    decoded_paths: Dict[Tuple[str, int, str], Path] = {}
    decoded_rows: List[Dict[str, Any]] = []
    numeric_qc_rows: List[Dict[str, Any]] = []
    gradients: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
    support_mae: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
    shifted_mae: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
    support_dice: Dict[str, List[float]] = {BRANCH_LESION: [], BRANCH_NULL: []}
    subject_position = {subject: index for index, subject in enumerate(subjects)}
    support_limit = float(protocol["thresholds"]["decoded_support_mae_max"])
    for row in metadata_rows:
        subject = str(row["subject_id"])
        variant = int(row["variant"])
        branch = str(row["branch"])
        index = subject_position[subject]
        image_path = resolve_registered_path(row["image_path"])
        mask_path = resolve_registered_path(row["mask_path"])
        require_hash(image_path, row["image_sha256"], "generated image")
        require_hash(mask_path, row["mask_sha256"], "generated mask")
        image, spacing = read_nifti(image_path)
        mask, mask_spacing = read_nifti(mask_path)
        finite = bool(np.isfinite(image).all())
        shape_ok = image.shape == EXPECTED_INPUT_SHAPE and mask.shape == EXPECTED_INPUT_SHAPE
        geometry_ok = tuple(round(value, 6) for value in spacing) == tuple(round(value, 6) for value in mask_spacing)
        expected_positive = branch == BRANCH_LESION
        mask_positive = bool((mask > 0.5).any())
        label_ok = mask_positive == expected_positive
        intensity_ok = finite and float(image.min()) >= -1.001 and float(image.max()) <= 1.001 and float(image.std()) > 1e-5
        derived, stats = build_anatomical_support(image, np.zeros_like(image))
        derived64 = make_anatomy_conditions(np.zeros_like(derived), derived, 64)[2]
        own_mae = float((derived64 - condition64[index, 2]).abs().mean())
        shifted = condition64[(index + 1) % EXPECTED_TRAIN_COUNT, 2]
        other_mae = float((derived64 - shifted).abs().mean())
        dice = soft_dice(derived64, condition64[index, 2])
        gradient = gradient_energy(image)
        hard_support_ok = 0.05 <= float(stats["support_fraction"]) <= 0.65 and own_mae <= 2.0 * support_limit
        numeric_pass = finite and shape_ok and geometry_ok and label_ok and intensity_ok and hard_support_ok
        decoded_paths[(subject, variant, branch)] = image_path
        gradients[branch].append(gradient)
        support_mae[branch].append(own_mae)
        shifted_mae[branch].append(other_mae)
        support_dice[branch].append(dice)
        decoded_rows.append({
            "sample_index": int(row["sample_index"]), "sample_id": row["sample_id"],
            "subject_id": subject, "variant": variant, "branch": branch,
            "finite": int(finite), "shape_ok": int(shape_ok), "geometry_ok": int(geometry_ok),
            "label_semantics_ok": int(label_ok), "intensity_ok": int(intensity_ok),
            "decoded_min": float(image.min()), "decoded_max": float(image.max()), "decoded_std": float(image.std()),
            "gradient_energy": gradient, "derived_support_fraction": float(stats["support_fraction"]),
            "support_mae_to_condition": own_mae, "support_mae_to_shifted_condition": other_mae,
            "support_soft_dice_to_condition": dice, "numeric_qc_pass": int(numeric_pass),
        })
        numeric_qc_rows.append({
            "sample_index": int(row["sample_index"]), "sample_id": row["sample_id"],
            "subject_id": subject, "branch": branch, "variant": variant,
            "generation_finite": int(finite), "shape_ok": int(shape_ok), "geometry_ok": int(geometry_ok),
            "label_semantics_ok": int(label_ok), "intensity_ok": int(intensity_ok),
            "support_hard_qc_ok": int(hard_support_ok), "numeric_qc_pass": int(numeric_pass),
            "manual_gate_pass": 0, "qc_pass": 0,
            "status": "NUMERIC_PASS_PENDING_MANUAL_GATE" if numeric_pass else "NUMERIC_FAIL",
        })

    montage_hashes: Dict[str, str] = {}
    page_size = 8
    for axis, plane in enumerate(("sagittal", "coronal", "axial")):
        for page_start in range(0, len(subjects), page_size):
            page_rows: List[List[Image.Image]] = []
            for subject in subjects[page_start:page_start + page_size]:
                index = subject_position[subject]
                center = center_from_condition(condition64[index])
                panels = [condition_panel(condition64[index], axis, center[axis], "%s condition" % subject)]
                for variant in range(EXPECTED_VARIANTS):
                    lesion_image, _ = read_nifti(decoded_paths[(subject, variant, BRANCH_LESION)])
                    null_image, _ = read_nifti(decoded_paths[(subject, variant, BRANCH_NULL)])
                    panels.append(gray_panel(lesion_image, axis, center[axis], "lesion v%d" % variant))
                    panels.append(gray_panel(null_image, axis, center[axis], "null v%d" % variant))
                page_rows.append(panels)
            page_number = page_start // page_size + 1
            path = args.output_dir / "montages" / ("formal_%s_page_%02d.png" % (plane, page_number))
            compose_page(path, page_rows)
            montage_hashes[repo_path(path)] = sha256_file(path)

    thresholds = protocol["thresholds"]
    q_limit = float(thresholds["q_residual_D_max_abs_exclusive"])
    low_limit = float(thresholds["parent_low_preservation_max_abs_exclusive"])
    manifold_limit = float(thresholds["manifold_rms_nn_train_max"])
    manifold_fraction_min = float(thresholds["manifold_fraction_min"])
    memorization_floor = float(thresholds["memorization_rms_nn_train_min"])
    diversity_lower, diversity_upper = [float(value) for value in thresholds["diversity_rms_interval_inclusive"]]
    mean_limit = float(thresholds["normalized_channel_abs_mean_max"])
    std_lower, std_upper = [float(value) for value in thresholds["normalized_channel_std_interval_inclusive"]]
    response_median_min = float(thresholds["condition_response_ratio_median_min"])
    response_fraction_min = float(thresholds["condition_response_fraction_gt_1_min"])
    gradient_lower, gradient_upper = [float(value) for value in thresholds["decoded_gradient_interval_inclusive"]]
    response_tensor = torch.tensor(response_ratios, dtype=torch.float32)
    lesion_numeric_subjects = {
        str(row["subject_id"]) for row in numeric_qc_rows
        if row["branch"] == BRANCH_LESION and int(row["numeric_qc_pass"]) == 1
    }
    lesion_manifold_fraction = float((lesion_nn <= manifold_limit).float().mean())
    null_manifold_fraction = float((null_nn <= manifold_limit).float().mean())
    response_median = float(response_tensor.median()) if len(response_tensor) else math.nan
    response_fraction = float((response_tensor > 1).float().mean()) if len(response_tensor) else math.nan
    checks = {
        "all_latent_tensors_finite": all(bool(torch.isfinite(value).all()) for value in observed.values()),
        "all_residuals_in_Q_subspace": q_max < q_limit,
        "lesion_low_preserved": lesion_low_error < low_limit,
        "null_low_preserved": null_low_error < low_limit,
        "lesion_manifold_fraction": lesion_manifold_fraction >= manifold_fraction_min,
        "null_manifold_fraction": null_manifold_fraction >= manifold_fraction_min,
        "no_near_training_copy": min(float(lesion_nn.min()), float(null_nn.min())) >= memorization_floor,
        "lesion_low_manifold_fraction": lesion_low_manifold_fraction >= manifold_fraction_min,
        "null_low_manifold_fraction": null_low_manifold_fraction >= manifold_fraction_min,
        "no_near_training_low_copy": min(float(lesion_low_nn.min()), float(null_low_nn.min())) >= low_memorization_floor,
        "lesion_variant_diversity_in_interval": diversity_lower <= float(variant_distances.median()) <= diversity_upper,
        "normalized_channel_means_plausible": bool((channel_mean.abs() <= mean_limit).all()),
        "normalized_channel_stds_plausible": bool(((channel_std >= std_lower) & (channel_std <= std_upper)).all()),
        "condition_response_complete": len(response_tensor) == 112,
        "condition_response_median": len(response_tensor) > 0 and response_median >= response_median_min,
        "condition_response_majority": len(response_tensor) > 0 and response_fraction >= response_fraction_min,
        "lesion_gradient_median_in_interval": gradient_lower <= quantile_median(gradients[BRANCH_LESION]) <= gradient_upper,
        "null_gradient_median_in_interval": gradient_lower <= quantile_median(gradients[BRANCH_NULL]) <= gradient_upper,
        "lesion_support_mae_below_limit": quantile_median(support_mae[BRANCH_LESION]) <= support_limit,
        "null_support_mae_below_limit": quantile_median(support_mae[BRANCH_NULL]) <= support_limit,
        "lesion_support_matches_own_better_than_shifted": float(np.mean(support_mae[BRANCH_LESION])) < float(np.mean(shifted_mae[BRANCH_LESION])),
        "null_support_matches_own_better_than_shifted": float(np.mean(support_mae[BRANCH_NULL])) < float(np.mean(shifted_mae[BRANCH_NULL])),
        "all_56_train_sources_have_eligible_lesion_sample": len(lesion_numeric_subjects) == 56,
        "no_validation_or_test_source": all(str(row.get("source_split")) == "train" for row in metadata_rows),
        "all_224_images_audited": len(decoded_rows) == 224,
        "test_data_not_used": True,
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL_DO_NOT_USE"
    write_csv(args.output_dir / "formal_decoded_metrics.csv", decoded_rows)
    write_csv(args.output_dir / "formal_condition_response.csv", response_rows)
    write_csv(qc_path, numeric_qc_rows)
    summary_path = args.output_dir / "formal_synthetic_audit_summary.json"
    write_json(summary_path, {
        "schema_version": protocol["schema_version"], "status": status, "flags": flags, "checks": checks,
        "protocol": repo_path(args.protocol), "protocol_sha256": sha256_file(args.protocol),
        "sampling_config": repo_path(config_path), "sampling_config_sha256": sha256_file(config_path),
        "latent_payload": repo_path(latent_path), "latent_payload_sha256": sha256_file(latent_path),
        "numeric_qc": repo_path(qc_path), "numeric_qc_sha256": sha256_file(qc_path),
        "counts": {"source_subjects": 56, "lesion_samples": 112, "null_samples": 112, "total": 224},
        "q_contract": {"residual_D_max_abs": q_max, "lesion_low_preservation_max_abs": lesion_low_error, "null_low_preservation_max_abs": null_low_error},
        "manifold": {
            "residual_lesion_fraction": lesion_manifold_fraction, "residual_null_fraction": null_manifold_fraction,
            "residual_minimum_nn_train": min(float(lesion_nn.min()), float(null_nn.min())),
            "low_lesion_fraction": lesion_low_manifold_fraction, "low_null_fraction": null_low_manifold_fraction,
            "low_minimum_nn_train": min(float(lesion_low_nn.min()), float(null_low_nn.min())),
            "low_validation_derived_limit": low_manifold_limit,
            "low_validation_derived_memorization_floor": low_memorization_floor,
            "low_threshold_derivation": "frozen train/validation only",
        },
        "diversity": {"lesion_variant_median": float(variant_distances.median()), "channel_mean": channel_mean.tolist(), "channel_std": channel_std.tolist()},
        "condition_response": {"eligible_pairs": len(response_tensor), "ratio_median": response_median, "fraction_gt_1": response_fraction},
        "decoded": {
            "lesion_gradient_median": quantile_median(gradients[BRANCH_LESION]), "null_gradient_median": quantile_median(gradients[BRANCH_NULL]),
            "lesion_support_mae_median": quantile_median(support_mae[BRANCH_LESION]), "null_support_mae_median": quantile_median(support_mae[BRANCH_NULL]),
            "lesion_support_dice_median": quantile_median(support_dice[BRANCH_LESION]), "null_support_dice_median": quantile_median(support_dice[BRANCH_NULL]),
        },
        "montage_sha256": montage_hashes,
        "visual_review_scope": "Review every page in sagittal, coronal and axial folders; all 56 subjects and both variants/branches are shown.",
        "test_used": False,
        "next_gate": "Record one PASS/FAIL after reviewing all registered montage pages.",
    })
    (args.output_dir / "FORMAL_SYNTHETIC_AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s" % (status, flags), flush=True)
    print("[montages] %s" % (args.output_dir / "montages"), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit the formal Step16D synthetic set.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/FORMAL_SYNTHESIS_PROTOCOL.json")
    result.add_argument("--sample-dir", type=Path, default=STEP_ROOT / "outputs/step16d_formal_train56_v1")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "evaluation/step16d_formal_train56_v1_gate")
    result.add_argument("--distance-batch-size", type=int, default=4)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
