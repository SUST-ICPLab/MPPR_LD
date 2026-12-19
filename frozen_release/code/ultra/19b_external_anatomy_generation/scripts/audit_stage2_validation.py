#!/usr/bin/env python3
"""Independent numeric and visual-evidence audit for Stage 2 validation samples."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from audit_stage1_low16 import (
    decode_parent_normalized,
    gray_panel,
    load_autoencoder,
    soft_dice,
)
from common import (
    build_anatomical_support,
    downsample_blocks,
    make_anatomy_conditions,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
    write_csv,
    write_json,
)
from stage2_common import (
    STAGE2_DDIM_STEPS,
    STAGE2_E2E_SAMPLE_SEEDS,
    STAGE2_GUIDANCE_SCALE,
    STAGE2_NAME,
    STAGE2_ORACLE_SAMPLE_SEEDS,
    normalize_residual,
    residual_scale,
)
from train_stage2_residual import add_input_arguments, verify_stage2_inputs_from_args
from sample_stage2_validation import expected_training_implementation


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent


def quantile(value: torch.Tensor, probability: float) -> float:
    return float(torch.quantile(value.float(), probability))


def rms_distance_matrix(
    left: torch.Tensor,
    right: torch.Tensor,
    device: torch.device,
    left_chunk: int = 2,
    right_chunk: int = 8,
) -> torch.Tensor:
    left_flat = left.float().reshape(len(left), -1)
    right_flat = right.float().reshape(len(right), -1)
    features = left_flat.shape[1]
    output = torch.empty((len(left), len(right)), dtype=torch.float32)
    for left_start in range(0, len(left), left_chunk):
        left_stop = min(left_start + left_chunk, len(left))
        l = left_flat[left_start:left_stop].to(device)
        l2 = l.square().mean(dim=1, keepdim=True)
        for right_start in range(0, len(right), right_chunk):
            right_stop = min(right_start + right_chunk, len(right))
            r = right_flat[right_start:right_stop].to(device)
            r2 = r.square().mean(dim=1).unsqueeze(0)
            distance2 = (l2 + r2 - 2.0 * (l @ r.T) / features).clamp_min(0)
            output[left_start:left_stop, right_start:right_stop] = distance2.sqrt().cpu()
    return output


def gradient_energy(array: np.ndarray) -> float:
    values = [np.abs(np.diff(array.astype(np.float32), axis=axis)).mean() for axis in range(3)]
    return float(np.mean(values))


def compose_montage(path: Path, rows: List[List[Image.Image]]) -> None:
    width = sum(panel.width for panel in rows[0])
    height = sum(row[0].height for row in rows)
    montage = Image.new("RGB", (width, height), "black")
    y = 0
    for row in rows:
        x = 0
        for panel in row:
            montage.paste(panel, (x, y))
            x += panel.width
        y += row[0].height
    path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(path)


def stage2_spatial_center(condition64: torch.Tensor) -> Tuple[int, int, int]:
    """Map the support-weighted 64^3 condition center into decoded 128^3 coordinates."""
    if tuple(condition64.shape) != (3, 64, 64, 64):
        raise RuntimeError("Stage 2 montage condition must be 3x64x64x64.")
    weight = condition64[2].float().clamp_min(0)
    coordinates = torch.nonzero(weight > 0, as_tuple=False)
    if coordinates.numel() == 0:
        return 64, 64, 64
    selected = weight[weight > 0]
    center64 = (coordinates.float() * selected[:, None]).sum(dim=0) / selected.sum().clamp_min(1e-8)
    center128 = ((center64 + 0.5) * 2.0 - 0.5).round().long().clamp(0, 127)
    return tuple(int(value) for value in center128.tolist())


def stage2_condition_panel(
    condition64: torch.Tensor,
    axis: int,
    index128: int,
    label: str,
    size: int = 192,
) -> Image.Image:
    """Render the 64^3 Stage 2 condition at the matching decoded 128^3 slice."""
    if tuple(condition64.shape) != (3, 64, 64, 64):
        raise RuntimeError("Stage 2 montage condition must be 3x64x64x64.")
    index64 = min(63, max(0, int(round((index128 + 0.5) / 2.0 - 0.5))))
    support = np.rot90(np.take(condition64[2].cpu().numpy(), index64, axis=axis))
    lesion = np.rot90(np.take(condition64[1].cpu().numpy(), index64, axis=axis))
    rgb = np.zeros((*support.shape, 3), dtype=np.uint8)
    intensity = np.clip(support * 180.0, 0, 180).astype(np.uint8)
    rgb[..., 0] = np.maximum(intensity, (lesion > 0.5).astype(np.uint8) * 255)
    rgb[..., 1] = intensity
    rgb[..., 2] = intensity
    image = Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)
    panel = Image.new("RGB", (size, size + 24), "black")
    panel.paste(image, (0, 24))
    ImageDraw.Draw(panel).text((4, 5), label, fill="white")
    return panel


def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Audit output directory is non-empty; choose a new directory: %s" % args.output_dir)
    device = torch.device(args.device)
    verified = verify_stage2_inputs_from_args(args)
    checkpoint = torch_load_compatible(args.checkpoint, "cpu")
    if checkpoint.get("stage") != STAGE2_NAME or checkpoint.get("test_used") is not False:
        raise RuntimeError("Audit checkpoint is not a test-isolated Stage 2 model.")
    contract = checkpoint.get("run_contract") or {}
    expected_training_code = expected_training_implementation(
        contract, args.allow_archived_base24
    )
    if contract.get("formal") is not True or contract.get("input_hashes") != verified["stage2_input_hashes"]:
        raise RuntimeError("Checkpoint is non-formal or bound to another Stage 2 evidence chain.")
    samples = torch_load_compatible(args.sample_payload, "cpu")
    if samples.get("stage") != STAGE2_NAME or samples.get("test_used") is not False:
        raise RuntimeError("Sample payload is not a test-isolated Stage 2 validation panel.")
    if samples.get("status") != "VALIDATION_SAMPLES_REQUIRE_ORACLE_AND_END_TO_END_AUDIT":
        raise RuntimeError("Stage 2 validation sample status changed.")
    if samples.get("checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError("Stage 2 samples came from another checkpoint.")
    if samples.get("input_hashes") != verified["stage2_input_hashes"]:
        raise RuntimeError("Stage 2 sample evidence chain changed.")
    expected_sampling_code = {
        **expected_training_code,
        "sample_stage2_validation_sha256": sha256_file(HERE / "sample_stage2_validation.py"),
    }
    if samples.get("implementation_hashes") != expected_sampling_code:
        raise RuntimeError("Stage 2 sampling implementation changed.")
    if tuple(samples.get("oracle_sample_seeds", ())) != STAGE2_ORACLE_SAMPLE_SEEDS:
        raise RuntimeError("Oracle sampling seeds changed.")
    if tuple(samples.get("e2e_sample_seeds", ())) != STAGE2_E2E_SAMPLE_SEEDS:
        raise RuntimeError("End-to-end sampling seeds changed.")
    if int(samples.get("ddim_steps", -1)) != STAGE2_DDIM_STEPS:
        raise RuntimeError("Stage 2 gate requires DDIM100.")
    if float(samples.get("guidance_scale", -1)) != STAGE2_GUIDANCE_SCALE or samples.get("precision") != "fp32":
        raise RuntimeError("Stage 2 gate requires CFG1.0 and FP32.")
    if samples.get("random_generated_to_real_paired_error_is_valid") is not False:
        raise RuntimeError("Random Stage 2 samples must not be interpreted as paired predictions.")

    oracle_low = samples.get("oracle_true_low")
    oracle_residual = samples.get("oracle_generated_residual")
    e2e_low = samples.get("e2e_generated_low")
    e2e_residual = samples.get("e2e_generated_residual")
    lesion_null = samples.get("e2e_lesion_null_residual")
    condition64 = samples.get("conditions_64")
    expected_shapes = {
        "oracle_low": (10, 2, 16, 16, 16),
        "oracle_residual": (10, 2, 2, 64, 64, 64),
        "e2e_low": (10, 4, 2, 16, 16, 16),
        "e2e_residual": (10, 4, 2, 64, 64, 64),
        "lesion_null": (10, 2, 64, 64, 64),
        "condition64": (10, 3, 64, 64, 64),
    }
    observed = {
        "oracle_low": oracle_low, "oracle_residual": oracle_residual,
        "e2e_low": e2e_low, "e2e_residual": e2e_residual,
        "lesion_null": lesion_null, "condition64": condition64,
    }
    for name, value in observed.items():
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected_shapes[name]:
            raise RuntimeError("Stage 2 sample tensor %s shape mismatch." % name)
        if not torch.isfinite(value).all():
            raise RuntimeError("Stage 2 sample tensor %s contains NaN/Inf." % name)

    payload = verified["payload"]
    metadata = payload["metadata"]
    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    val_indices = [int(value) for value in payload["split_indices"]["val"]]
    expected_subjects = [str(metadata[index]["subject_id"]) for index in val_indices]
    sample_subjects = [str(row.get("subject_id")) for row in samples.get("metadata", [])]
    if sample_subjects != expected_subjects:
        raise RuntimeError("Stage 2 samples do not cover the complete validation split in order.")
    if not torch.equal(oracle_low, payload["low_targets"][val_indices].float()):
        raise RuntimeError("Oracle low differs from the frozen true validation low.")
    if not torch.equal(condition64, payload["conditions_64"][val_indices].float()):
        raise RuntimeError("Stage 2 sample conditions changed.")

    oracle_flat = oracle_residual.flatten(0, 1)
    e2e_flat = e2e_residual.flatten(0, 1)
    q_max = max(
        float(downsample_blocks(oracle_flat).abs().max()),
        float(downsample_blocks(e2e_flat).abs().max()),
        float(downsample_blocks(lesion_null).abs().max()),
    )
    oracle_parent = upsample_blocks(oracle_low).unsqueeze(1) + oracle_residual
    e2e_parent = upsample_blocks(e2e_low.flatten(0, 1)).reshape(10, 4, 2, 64, 64, 64) + e2e_residual
    oracle_low_error = float((downsample_blocks(oracle_parent.flatten(0, 1)) - oracle_low.unsqueeze(1).expand(-1, 2, -1, -1, -1, -1).flatten(0, 1)).abs().max())
    e2e_low_error = float((downsample_blocks(e2e_parent.flatten(0, 1)) - e2e_low.flatten(0, 1)).abs().max())

    scale = residual_scale(payload, "cpu")
    real_normalized = normalize_residual(payload["residual_targets"].float(), scale)
    train_real = real_normalized[train_indices]
    val_real = real_normalized[val_indices]
    oracle_normalized = normalize_residual(oracle_flat, scale)
    e2e_normalized = normalize_residual(e2e_flat, scale)
    oracle_nn = rms_distance_matrix(oracle_normalized, train_real, device).min(dim=1).values
    e2e_nn = rms_distance_matrix(e2e_normalized, train_real, device).min(dim=1).values
    validation_nn = rms_distance_matrix(val_real, train_real, device).min(dim=1).values
    manifold_limit = 1.5 * float(validation_nn.max())
    memorization_floor = 0.02 * float(validation_nn.median())
    oracle_manifold_fraction = float((oracle_nn <= manifold_limit).float().mean())
    e2e_manifold_fraction = float((e2e_nn <= manifold_limit).float().mean())

    train_pairwise_matrix = rms_distance_matrix(train_real, train_real, device)
    train_pairwise = train_pairwise_matrix[
        torch.triu(torch.ones_like(train_pairwise_matrix, dtype=torch.bool), diagonal=1)
    ]
    within_e2e: List[float] = []
    for subject_index in range(10):
        matrix = rms_distance_matrix(
            normalize_residual(e2e_residual[subject_index], scale),
            normalize_residual(e2e_residual[subject_index], scale), device,
        )
        values = matrix[torch.triu(torch.ones_like(matrix, dtype=torch.bool), diagonal=1)]
        within_e2e.extend(float(value) for value in values)
    within_e2e_tensor = torch.tensor(within_e2e)
    diversity_lower = 0.05 * float(train_pairwise.median())
    diversity_upper = 1.50 * quantile(train_pairwise, 0.95)
    channel_mean = e2e_normalized.mean(dim=(0, 2, 3, 4))
    channel_std = e2e_normalized.std(dim=(0, 2, 3, 4), unbiased=False)

    delta = (e2e_residual[:, 0] - lesion_null).abs().mean(dim=1)
    lesion = condition64[:, 1] > 0.5
    support = condition64[:, 2] > 0.25
    response_rows: List[Dict[str, Any]] = []
    response_ratios: List[float] = []
    for subject_index, subject in enumerate(expected_subjects):
        inside = float(delta[subject_index][lesion[subject_index]].mean()) if lesion[subject_index].any() else math.nan
        outside_mask = support[subject_index] & ~lesion[subject_index]
        outside = float(delta[subject_index][outside_mask].mean()) if outside_mask.any() else math.nan
        ratio = inside / max(outside, 1e-8) if math.isfinite(inside) and math.isfinite(outside) else math.nan
        if math.isfinite(ratio):
            response_ratios.append(ratio)
        response_rows.append({
            "subject_id": subject, "sample_seed": STAGE2_E2E_SAMPLE_SEEDS[0],
            "lesion_region_counterfactual_delta": inside,
            "nonlesion_support_counterfactual_delta": outside,
            "lesion_to_nonlesion_response_ratio": ratio,
        })
    response_tensor = torch.tensor(response_ratios)

    autoencoder = load_autoencoder(args.autoencoder_checkpoint, device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    montage_rows = {name: [] for name in ("sagittal", "coronal", "axial")}
    decoded_rows: List[Dict[str, Any]] = []
    full_gradients: List[float] = []
    low_gradients: List[float] = []
    oracle_gradients: List[float] = []
    e2e_gradients: List[float] = []
    true_low_support_mae: List[float] = []
    oracle_support_mae: List[float] = []
    e2e_support_mae: List[float] = []
    e2e_shifted_support_mae: List[float] = []
    e2e_support_dice: List[float] = []

    for subject_index, source_index in enumerate(val_indices):
        subject = expected_subjects[subject_index]
        target_condition = condition64[subject_index]
        true_full_parent = upsample_blocks(payload["low_targets"][source_index:source_index + 1].float()) + payload["residual_targets"][source_index:source_index + 1].float()
        true_low_parent = upsample_blocks(payload["low_targets"][source_index:source_index + 1].float())
        full_decoded = decode_parent_normalized(autoencoder, true_full_parent, parent_mean, parent_std, device)
        low_decoded = decode_parent_normalized(autoencoder, true_low_parent, parent_mean, parent_std, device)
        full_gradients.append(gradient_energy(full_decoded))
        low_gradients.append(gradient_energy(low_decoded))
        low_support, _ = build_anatomical_support(low_decoded, np.zeros_like(low_decoded))
        low_support64 = make_anatomy_conditions(np.zeros_like(low_support), low_support, 64)[2]
        true_low_support_mae.append(float((low_support64 - target_condition[2]).abs().mean()))

        oracle_first: Optional[np.ndarray] = None
        for replicate in range(2):
            parent = oracle_parent[subject_index, replicate:replicate + 1]
            decoded = decode_parent_normalized(autoencoder, parent, parent_mean, parent_std, device)
            if replicate == 0:
                oracle_first = decoded
            derived, stats = build_anatomical_support(decoded, np.zeros_like(decoded))
            derived64 = make_anatomy_conditions(np.zeros_like(derived), derived, 64)[2]
            mae = float((derived64 - target_condition[2]).abs().mean())
            gradient = gradient_energy(decoded)
            oracle_support_mae.append(mae)
            oracle_gradients.append(gradient)
            decoded_rows.append({
                "subject_id": subject, "branch": "oracle", "replicate": replicate,
                "sample_seed": STAGE2_ORACLE_SAMPLE_SEEDS[replicate],
                "derived_support_fraction": stats["support_fraction"],
                "support_mae_to_own_condition": mae, "gradient_energy": gradient,
                "random_image_to_real_target_mae_computed": False,
            })

        e2e_first: Optional[np.ndarray] = None
        e2e_low_first = decode_parent_normalized(
            autoencoder, upsample_blocks(e2e_low[subject_index, 0:1]), parent_mean, parent_std, device
        )
        for replicate in range(4):
            parent = e2e_parent[subject_index, replicate:replicate + 1]
            decoded = decode_parent_normalized(autoencoder, parent, parent_mean, parent_std, device)
            if replicate == 0:
                e2e_first = decoded
            derived, stats = build_anatomical_support(decoded, np.zeros_like(decoded))
            derived64 = make_anatomy_conditions(np.zeros_like(derived), derived, 64)[2]
            own_mae = float((derived64 - target_condition[2]).abs().mean())
            shifted = condition64[(subject_index + 1) % 10, 2]
            shifted_mae = float((derived64 - shifted).abs().mean())
            dice = soft_dice(derived64, target_condition[2])
            gradient = gradient_energy(decoded)
            e2e_support_mae.append(own_mae)
            e2e_shifted_support_mae.append(shifted_mae)
            e2e_support_dice.append(dice)
            e2e_gradients.append(gradient)
            decoded_rows.append({
                "subject_id": subject, "branch": "end_to_end", "replicate": replicate,
                "sample_seed": STAGE2_E2E_SAMPLE_SEEDS[replicate],
                "derived_support_fraction": stats["support_fraction"],
                "support_mae_to_own_condition": own_mae,
                "support_mae_to_shifted_condition": shifted_mae,
                "support_soft_dice_to_own_condition": dice, "gradient_energy": gradient,
                "random_image_to_real_target_mae_computed": False,
            })
        assert oracle_first is not None and e2e_first is not None
        center128 = stage2_spatial_center(target_condition)
        arrays = [full_decoded, low_decoded, oracle_first, e2e_low_first, e2e_first]
        labels = ["true-full", "true-low-only", "oracle+Qres", "generated-low-only", "end-to-end+Qres"]
        for axis, name in enumerate(("sagittal", "coronal", "axial")):
            row = [stage2_condition_panel(target_condition, axis, center128[axis], "%s condition" % subject)]
            row.extend(gray_panel(array, axis, center128[axis], label) for array, label in zip(arrays, labels))
            montage_rows[name].append(row)

    full_gradient_tensor = torch.tensor(full_gradients)
    low_gradient_tensor = torch.tensor(low_gradients)
    oracle_gradient_tensor = torch.tensor(oracle_gradients)
    e2e_gradient_tensor = torch.tensor(e2e_gradients)
    gradient_lower = float(low_gradient_tensor.median()) + 0.10 * max(
        float(full_gradient_tensor.median() - low_gradient_tensor.median()), 0.0
    )
    gradient_upper = 1.5 * quantile(full_gradient_tensor, 0.95)
    true_low_support_tensor = torch.tensor(true_low_support_mae)
    oracle_support_tensor = torch.tensor(oracle_support_mae)
    e2e_support_tensor = torch.tensor(e2e_support_mae)
    e2e_shifted_tensor = torch.tensor(e2e_shifted_support_mae)
    support_limit = max(0.20, 1.5 * float(true_low_support_tensor.max()))

    checks = {
        "all_sample_tensors_finite": all(bool(torch.isfinite(value).all()) for value in observed.values()),
        "all_residuals_in_Q_subspace": q_max < 1e-5,
        "oracle_low_preserved_exactly": oracle_low_error < 1e-5,
        "end_to_end_low_preserved_exactly": e2e_low_error < 1e-5,
        "oracle_manifold_fraction_at_least_0p90": oracle_manifold_fraction >= 0.90,
        "end_to_end_manifold_fraction_at_least_0p90": e2e_manifold_fraction >= 0.90,
        "no_exact_or_near_training_copy": min(float(oracle_nn.min()), float(e2e_nn.min())) >= memorization_floor,
        "end_to_end_diversity_not_collapsed": float(within_e2e_tensor.median()) >= diversity_lower,
        "end_to_end_diversity_not_explosive": float(within_e2e_tensor.median()) <= diversity_upper,
        "normalized_channel_means_plausible": bool((channel_mean.abs() <= 1.0).all()),
        "normalized_channel_stds_plausible": bool(((channel_std >= 0.25) & (channel_std <= 2.0)).all()),
        "lesion_condition_response_localized": len(response_tensor) == 10 and float(response_tensor.median()) >= 1.05,
        "lesion_condition_response_majority": len(response_tensor) == 10 and float((response_tensor > 1.0).float().mean()) >= 0.60,
        "oracle_gradient_recovery": gradient_lower <= float(oracle_gradient_tensor.median()) <= gradient_upper,
        "end_to_end_gradient_recovery": gradient_lower <= float(e2e_gradient_tensor.median()) <= gradient_upper,
        "oracle_support_error_calibrated": float(oracle_support_tensor.median()) <= support_limit,
        "end_to_end_support_error_calibrated": float(e2e_support_tensor.median()) <= support_limit,
        "end_to_end_support_matches_own_better_than_shifted": float(e2e_support_tensor.mean()) < float(e2e_shifted_tensor.mean()),
        "official_validation_only": True, "test_unused": True,
        "random_paired_target_error_forbidden": True,
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = "NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    montage_paths = {
        name: args.output_dir / ("stage2_%s.png" % name) for name in ("sagittal", "coronal", "axial")
    }
    for name, path in montage_paths.items():
        compose_montage(path, montage_rows[name])
    write_csv(args.output_dir / "stage2_condition_response_metrics.csv", response_rows)
    write_csv(args.output_dir / "stage2_decoded_metrics.csv", decoded_rows)
    write_json(args.output_dir / "stage2_audit_summary.json", {
        "status": status, "flags": flags, "checks": checks, "stage": STAGE2_NAME,
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "sample_payload": str(args.sample_payload).replace("\\", "/"),
        "sample_payload_sha256": sha256_file(args.sample_payload),
        "input_hashes": verified["stage2_input_hashes"],
        "implementation_hashes": {
            **expected_sampling_code,
            "audit_stage2_validation_sha256": sha256_file(Path(__file__).resolve()),
        },
        "split": "validation_only", "subjects": expected_subjects,
        "oracle_samples_per_subject": 2, "end_to_end_samples_per_subject": 4,
        "q_contract": {
            "sampled_residual_D_max_abs": q_max,
            "oracle_parent_low_preservation_max_abs": oracle_low_error,
            "end_to_end_parent_low_preservation_max_abs": e2e_low_error,
        },
        "manifold": {
            "validation_nn_train_median": float(validation_nn.median()),
            "registered_limit": manifold_limit, "memorization_floor": memorization_floor,
            "oracle_nn_train_median": float(oracle_nn.median()),
            "oracle_manifold_fraction": oracle_manifold_fraction,
            "end_to_end_nn_train_median": float(e2e_nn.median()),
            "end_to_end_manifold_fraction": e2e_manifold_fraction,
            "minimum_generated_nn_train": min(float(oracle_nn.min()), float(e2e_nn.min())),
        },
        "diversity": {
            "within_condition_end_to_end_median": float(within_e2e_tensor.median()),
            "registered_lower": diversity_lower, "registered_upper": diversity_upper,
            "generated_channel_mean": channel_mean.tolist(), "generated_channel_std": channel_std.tolist(),
        },
        "condition_response": {
            "ratio_median": float(response_tensor.median()),
            "fraction_gt_1": float((response_tensor > 1.0).float().mean()), "valid_cases": len(response_tensor),
        },
        "gradient_recovery": {
            "true_full_median": float(full_gradient_tensor.median()),
            "true_low_only_median": float(low_gradient_tensor.median()),
            "oracle_median": float(oracle_gradient_tensor.median()),
            "end_to_end_median": float(e2e_gradient_tensor.median()),
            "registered_lower": gradient_lower, "registered_upper": gradient_upper,
        },
        "decoded_support": {
            "true_low_support_mae_max": float(true_low_support_tensor.max()),
            "registered_support_mae_limit": support_limit,
            "oracle_support_mae_median": float(oracle_support_tensor.median()),
            "end_to_end_support_mae_median": float(e2e_support_tensor.median()),
            "end_to_end_support_soft_dice_median": float(torch.tensor(e2e_support_dice).median()),
            "end_to_end_own_mae_mean": float(e2e_support_tensor.mean()),
            "end_to_end_shifted_mae_mean": float(e2e_shifted_tensor.mean()),
        },
        "montage_sha256": {name: sha256_file(path) for name, path in montage_paths.items()},
        "official_validation_used": True, "test_access_authorized": False, "test_used": False,
        "random_generated_to_real_paired_error_computed": False,
        "next_gate": "Human must review oracle and end-to-end images in all three views before recording Stage 2 PASS.",
    })
    (args.output_dir / "STAGE2_AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s -> %s" % (status, flags, args.output_dir), flush=True)


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/19b_external_anatomy_generation"
    result = argparse.ArgumentParser(description="Audit Stage 2 oracle and end-to-end validation samples.")
    add_input_arguments(result, root)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--sample-payload", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--allow-archived-base24", action="store_true", default=False)
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
