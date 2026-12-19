#!/usr/bin/env python3
"""Independent frozen-threshold audit of the one-time Step19B final test."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder, soft_dice
from audit_stage2_validation import compose_montage, gradient_energy, rms_distance_matrix, stage2_condition_panel, stage2_spatial_center
from common import build_anatomical_support, downsample_blocks, make_anatomy_conditions, sha256_file, torch_load_compatible, upsample_blocks, write_csv, write_json
from final_test_common import (
    FINAL_TEST_STAGE,
    FROZEN_THRESHOLDS,
    STAGE1_SAMPLE_SEEDS,
    STAGE2_E2E_SAMPLE_SEEDS,
    STAGE2_ORACLE_SAMPLE_SEEDS,
    STEP_ROOT,
    current_implementation_hashes,
    load_json,
    repo_path,
    require_hash,
    resolve_registered_path,
    validate_protocol,
)
from stage2_common import normalize_residual, residual_scale


def verify_samples(args: argparse.Namespace, protocol: Dict[str, Any]) -> Dict[str, Any]:
    outputs = protocol["registered_outputs"]
    if args.sample_payload.resolve() != resolve_registered_path(outputs["sample_payload"]).resolve():
        raise RuntimeError("Sample path differs from the preregistered path.")
    if args.receipt.resolve() != resolve_registered_path(outputs["run_receipt"]).resolve():
        raise RuntimeError("Receipt path differs from the preregistered path.")
    receipt = load_json(args.receipt)
    if receipt.get("status") != "ONE_TIME_FINAL_TEST_SAMPLING_COMPLETE" or receipt.get("test_used") is not True:
        raise RuntimeError("One-time final-test receipt is incomplete.")
    if receipt.get("protocol_sha256") != sha256_file(args.protocol):
        raise RuntimeError("Receipt protocol hash mismatch.")
    require_hash(args.sample_payload, receipt["sample_payload_sha256"], "one-time sample payload")
    samples = torch_load_compatible(args.sample_payload, "cpu")
    required = {
        "stage": FINAL_TEST_STAGE,
        "status": "FINAL_TEST_SAMPLES_COMPLETE_REQUIRES_INDEPENDENT_AUDIT",
        "precision": "fp32", "test_access_authorized": True, "test_used": True,
        "random_generated_to_real_paired_error_is_valid": False,
    }
    if any(samples.get(key) != value for key, value in required.items()):
        raise RuntimeError("Sample payload lacks the authorized final-test identity.")
    if samples.get("protocol_sha256") != sha256_file(args.protocol):
        raise RuntimeError("Sample protocol hash mismatch.")
    if samples.get("implementation_hashes") != current_implementation_hashes():
        raise RuntimeError("Implementation changed after final-test sampling.")
    if tuple(samples.get("stage1_sample_seeds", ())) != STAGE1_SAMPLE_SEEDS:
        raise RuntimeError("Stage1 final-test seeds changed.")
    if tuple(samples.get("stage2_oracle_sample_seeds", ())) != STAGE2_ORACLE_SAMPLE_SEEDS:
        raise RuntimeError("Stage2 oracle seeds changed.")
    if tuple(samples.get("stage2_e2e_sample_seeds", ())) != STAGE2_E2E_SAMPLE_SEEDS:
        raise RuntimeError("Stage2 end-to-end seeds changed.")
    return samples


def audit(args: argparse.Namespace) -> None:
    protocol = validate_protocol(args.protocol)
    registered_output = resolve_registered_path(protocol["registered_outputs"]["audit_output_dir"])
    if args.output_dir.resolve() != registered_output.resolve():
        raise RuntimeError("Audit output differs from the preregistered path.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Audit output is non-empty; rerun/overwrite is forbidden.")
    device = torch.device(args.device)
    samples = verify_samples(args, protocol)
    dataset_path = resolve_registered_path(protocol["train_validation_dataset"]["path"])
    require_hash(dataset_path, protocol["train_validation_dataset"]["sha256"], "train/validation dataset")
    dataset = torch_load_compatible(dataset_path, "cpu")
    if dataset.get("test_isolation", {}).get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("Audit reference payload no longer proves test exclusion.")

    observed = {
        "true_low": samples.get("true_low"), "true_residual": samples.get("true_residual"),
        "generated_low": samples.get("generated_low"),
        "oracle_residual": samples.get("oracle_generated_residual"),
        "e2e_residual": samples.get("e2e_generated_residual"),
        "lesion_null": samples.get("e2e_lesion_null_residual"),
        "condition64": samples.get("conditions_64"),
    }
    shapes = {
        "true_low": (16, 2, 16, 16, 16), "true_residual": (16, 2, 64, 64, 64),
        "generated_low": (16, 4, 2, 16, 16, 16),
        "oracle_residual": (16, 2, 2, 64, 64, 64),
        "e2e_residual": (16, 4, 2, 64, 64, 64),
        "lesion_null": (16, 2, 64, 64, 64), "condition64": (16, 3, 64, 64, 64),
    }
    for name, value in observed.items():
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shapes[name]:
            raise RuntimeError("Final-test tensor %s shape mismatch." % name)
        if not torch.isfinite(value).all():
            raise RuntimeError("Final-test tensor %s contains NaN/Inf." % name)
    true_low = observed["true_low"]
    true_residual = observed["true_residual"]
    generated_low = observed["generated_low"]
    oracle_residual = observed["oracle_residual"]
    e2e_residual = observed["e2e_residual"]
    lesion_null = observed["lesion_null"]
    condition64 = observed["condition64"]
    subjects = [str(row.get("subject_id")) for row in samples.get("metadata", [])]
    if len(subjects) != 16 or len(set(subjects)) != 16:
        raise RuntimeError("Final-test metadata must contain 16 unique subjects.")

    oracle_flat = oracle_residual.flatten(0, 1)
    e2e_flat = e2e_residual.flatten(0, 1)
    q_max = max(float(downsample_blocks(oracle_flat).abs().max()), float(downsample_blocks(e2e_flat).abs().max()), float(downsample_blocks(lesion_null).abs().max()))
    oracle_parent = upsample_blocks(true_low).unsqueeze(1) + oracle_residual
    e2e_parent = upsample_blocks(generated_low.flatten(0, 1)).reshape(16, 4, 2, 64, 64, 64) + e2e_residual
    oracle_low_error = float((downsample_blocks(oracle_parent.flatten(0, 1)) - true_low.unsqueeze(1).expand(-1, 2, -1, -1, -1, -1).flatten(0, 1)).abs().max())
    e2e_low_error = float((downsample_blocks(e2e_parent.flatten(0, 1)) - generated_low.flatten(0, 1)).abs().max())

    train_indices = [int(value) for value in dataset["split_indices"]["train"]]
    scale = residual_scale(dataset, "cpu")
    train_real = normalize_residual(dataset["residual_targets"][train_indices].float(), scale)
    oracle_normalized = normalize_residual(oracle_flat, scale)
    e2e_normalized = normalize_residual(e2e_flat, scale)
    oracle_nn = rms_distance_matrix(oracle_normalized, train_real, device).min(dim=1).values
    e2e_nn = rms_distance_matrix(e2e_normalized, train_real, device).min(dim=1).values
    within: List[float] = []
    for subject_index in range(16):
        normalized = normalize_residual(e2e_residual[subject_index], scale)
        matrix = rms_distance_matrix(normalized, normalized, device)
        values = matrix[torch.triu(torch.ones_like(matrix, dtype=torch.bool), diagonal=1)]
        within.extend(float(value) for value in values)
    within_tensor = torch.tensor(within)
    channel_mean = e2e_normalized.mean(dim=(0, 2, 3, 4))
    channel_std = e2e_normalized.std(dim=(0, 2, 3, 4), unbiased=False)

    delta = (e2e_residual[:, 0] - lesion_null).abs().mean(dim=1)
    lesion = condition64[:, 1] > 0.5
    support = condition64[:, 2] > 0.25
    response_rows: List[Dict[str, Any]] = []
    response_ratios: List[float] = []
    for index, subject in enumerate(subjects):
        inside = float(delta[index][lesion[index]].mean()) if lesion[index].any() else math.nan
        outside_mask = support[index] & ~lesion[index]
        outside = float(delta[index][outside_mask].mean()) if outside_mask.any() else math.nan
        ratio = inside / max(outside, 1e-8) if math.isfinite(inside) and math.isfinite(outside) else math.nan
        if math.isfinite(ratio):
            response_ratios.append(ratio)
        response_rows.append({"subject_id": subject, "lesion_positive": bool(lesion[index].any()), "sample_seed": STAGE2_E2E_SAMPLE_SEEDS[0], "lesion_region_counterfactual_delta": inside, "nonlesion_support_counterfactual_delta": outside, "lesion_to_nonlesion_response_ratio": ratio})
    response_tensor = torch.tensor(response_ratios, dtype=torch.float32)

    autoencoder_path = resolve_registered_path(protocol["autoencoder"]["path"])
    require_hash(autoencoder_path, protocol["autoencoder"]["sha256"], "frozen autoencoder")
    autoencoder = load_autoencoder(autoencoder_path, device)
    parent_norm = dataset["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    montage_rows: Dict[str, List[List[Image.Image]]] = {name: [] for name in ("sagittal", "coronal", "axial")}
    decoded_rows: List[Dict[str, Any]] = []
    oracle_gradients: List[float] = []
    e2e_gradients: List[float] = []
    oracle_support_mae: List[float] = []
    e2e_support_mae: List[float] = []
    shifted_support_mae: List[float] = []
    e2e_support_dice: List[float] = []
    for subject_index, subject in enumerate(subjects):
        target_condition = condition64[subject_index]
        true_parent = upsample_blocks(true_low[subject_index:subject_index + 1]) + true_residual[subject_index:subject_index + 1]
        low_parent = upsample_blocks(true_low[subject_index:subject_index + 1])
        true_decoded = decode_parent_normalized(autoencoder, true_parent, parent_mean, parent_std, device)
        low_decoded = decode_parent_normalized(autoencoder, low_parent, parent_mean, parent_std, device)
        oracle_first: Optional[np.ndarray] = None
        for replicate in range(2):
            decoded = decode_parent_normalized(autoencoder, oracle_parent[subject_index, replicate:replicate + 1], parent_mean, parent_std, device)
            if replicate == 0:
                oracle_first = decoded
            derived, stats = build_anatomical_support(decoded, np.zeros_like(decoded))
            derived64 = make_anatomy_conditions(np.zeros_like(derived), derived, 64)[2]
            mae, gradient = float((derived64 - target_condition[2]).abs().mean()), gradient_energy(decoded)
            oracle_support_mae.append(mae)
            oracle_gradients.append(gradient)
            decoded_rows.append({"subject_id": subject, "branch": "oracle", "replicate": replicate, "sample_seed": STAGE2_ORACLE_SAMPLE_SEEDS[replicate], "derived_support_fraction": stats["support_fraction"], "support_mae_to_condition": mae, "gradient_energy": gradient, "random_image_to_real_target_metric_computed": False})
        e2e_first: Optional[np.ndarray] = None
        generated_low_first = decode_parent_normalized(autoencoder, upsample_blocks(generated_low[subject_index, 0:1]), parent_mean, parent_std, device)
        for replicate in range(4):
            decoded = decode_parent_normalized(autoencoder, e2e_parent[subject_index, replicate:replicate + 1], parent_mean, parent_std, device)
            if replicate == 0:
                e2e_first = decoded
            derived, stats = build_anatomical_support(decoded, np.zeros_like(decoded))
            derived64 = make_anatomy_conditions(np.zeros_like(derived), derived, 64)[2]
            own_mae = float((derived64 - target_condition[2]).abs().mean())
            shifted_mae = float((derived64 - condition64[(subject_index + 1) % 16, 2]).abs().mean())
            dice, gradient = soft_dice(derived64, target_condition[2]), gradient_energy(decoded)
            e2e_support_mae.append(own_mae)
            shifted_support_mae.append(shifted_mae)
            e2e_support_dice.append(dice)
            e2e_gradients.append(gradient)
            decoded_rows.append({"subject_id": subject, "branch": "end_to_end", "replicate": replicate, "sample_seed": STAGE2_E2E_SAMPLE_SEEDS[replicate], "derived_support_fraction": stats["support_fraction"], "support_mae_to_condition": own_mae, "support_mae_to_shifted_condition": shifted_mae, "support_soft_dice_to_condition": dice, "gradient_energy": gradient, "random_image_to_real_target_metric_computed": False})
        assert oracle_first is not None and e2e_first is not None
        center = stage2_spatial_center(target_condition)
        arrays = [true_decoded, low_decoded, oracle_first, generated_low_first, e2e_first]
        labels = ["real reconstruction", "true low only", "oracle + Qres", "generated low only", "end-to-end + Qres"]
        for axis, name in enumerate(("sagittal", "coronal", "axial")):
            row = [stage2_condition_panel(target_condition, axis, center[axis], "%s condition" % subject)]
            row.extend(gray_panel(array, axis, center[axis], label) for array, label in zip(arrays, labels))
            montage_rows[name].append(row)

    thresholds = FROZEN_THRESHOLDS
    diversity_lower, diversity_upper = map(float, thresholds["diversity_rms_interval_inclusive"])
    std_lower, std_upper = map(float, thresholds["normalized_channel_std_interval_inclusive"])
    gradient_lower, gradient_upper = map(float, thresholds["decoded_gradient_interval_inclusive"])
    oracle_support_tensor, e2e_support_tensor = torch.tensor(oracle_support_mae), torch.tensor(e2e_support_mae)
    shifted_support_tensor = torch.tensor(shifted_support_mae)
    oracle_gradient_tensor, e2e_gradient_tensor = torch.tensor(oracle_gradients), torch.tensor(e2e_gradients)
    manifold_limit = float(thresholds["manifold_rms_nn_train_max"])
    oracle_fraction = float((oracle_nn <= manifold_limit).float().mean())
    e2e_fraction = float((e2e_nn <= manifold_limit).float().mean())
    response_median = float(response_tensor.median()) if len(response_tensor) else math.nan
    response_fraction = float((response_tensor > 1).float().mean()) if len(response_tensor) else math.nan
    checks = {
        "all_tensors_finite": all(bool(torch.isfinite(value).all()) for value in observed.values()),
        "all_residuals_in_Q_subspace": q_max < float(thresholds["q_residual_D_max_abs_exclusive"]),
        "oracle_low_preserved": oracle_low_error < float(thresholds["parent_low_preservation_max_abs_exclusive"]),
        "end_to_end_low_preserved": e2e_low_error < float(thresholds["parent_low_preservation_max_abs_exclusive"]),
        "oracle_manifold_fraction": oracle_fraction >= float(thresholds["manifold_fraction_min"]),
        "end_to_end_manifold_fraction": e2e_fraction >= float(thresholds["manifold_fraction_min"]),
        "no_near_training_copy": min(float(oracle_nn.min()), float(e2e_nn.min())) >= float(thresholds["memorization_rms_nn_train_min"]),
        "end_to_end_diversity_in_interval": diversity_lower <= float(within_tensor.median()) <= diversity_upper,
        "normalized_channel_means_plausible": bool((channel_mean.abs() <= float(thresholds["normalized_channel_abs_mean_max"])).all()),
        "normalized_channel_stds_plausible": bool(((channel_std >= std_lower) & (channel_std <= std_upper)).all()),
        "condition_response_has_eligible_cases": len(response_tensor) > 0,
        "condition_response_median": len(response_tensor) > 0 and response_median >= float(thresholds["condition_response_ratio_median_min"]),
        "condition_response_majority": len(response_tensor) > 0 and response_fraction >= float(thresholds["condition_response_fraction_gt_1_min"]),
        "oracle_gradient_in_validation_interval": gradient_lower <= float(oracle_gradient_tensor.median()) <= gradient_upper,
        "end_to_end_gradient_in_validation_interval": gradient_lower <= float(e2e_gradient_tensor.median()) <= gradient_upper,
        "oracle_support_mae_below_validation_limit": float(oracle_support_tensor.median()) <= float(thresholds["decoded_support_mae_max"]),
        "end_to_end_support_mae_below_validation_limit": float(e2e_support_tensor.median()) <= float(thresholds["decoded_support_mae_max"]),
        "end_to_end_support_matches_own_better_than_shifted": float(e2e_support_tensor.mean()) < float(shifted_support_tensor.mean()),
        "random_generated_to_real_paired_metrics_forbidden": True,
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = "NUMERIC_PASS_REQUIRES_FINAL_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL_FINAL_RESULT"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    montage_paths = {name: args.output_dir / ("stage2_final_test_%s.png" % name) for name in montage_rows}
    for name, path in montage_paths.items():
        compose_montage(path, montage_rows[name])
    write_csv(args.output_dir / "stage2_final_test_condition_response.csv", response_rows)
    write_csv(args.output_dir / "stage2_final_test_decoded_metrics.csv", decoded_rows)
    summary_path = args.output_dir / "stage2_final_test_audit_summary.json"
    write_json(summary_path, {
        "stage": FINAL_TEST_STAGE, "status": status, "flags": flags, "checks": checks,
        "protocol": repo_path(args.protocol), "protocol_sha256": sha256_file(args.protocol),
        "sample_payload": repo_path(args.sample_payload), "sample_payload_sha256": sha256_file(args.sample_payload),
        "run_receipt": repo_path(args.receipt), "run_receipt_sha256": sha256_file(args.receipt),
        "implementation_hashes": current_implementation_hashes(), "split": "one_time_final_test",
        "subjects": subjects, "subject_count": 16, "frozen_thresholds": thresholds,
        "q_contract": {"sampled_residual_D_max_abs": q_max, "oracle_low_preservation_max_abs": oracle_low_error, "end_to_end_low_preservation_max_abs": e2e_low_error},
        "manifold": {"oracle_fraction": oracle_fraction, "end_to_end_fraction": e2e_fraction, "minimum_generated_nn_train": min(float(oracle_nn.min()), float(e2e_nn.min()))},
        "diversity": {"within_condition_end_to_end_median": float(within_tensor.median()), "generated_channel_mean": channel_mean.tolist(), "generated_channel_std": channel_std.tolist()},
        "condition_response": {"eligible_lesion_positive_cases": len(response_tensor), "ratio_median": response_median, "fraction_gt_1": response_fraction},
        "gradient_recovery": {"oracle_median": float(oracle_gradient_tensor.median()), "end_to_end_median": float(e2e_gradient_tensor.median())},
        "decoded_support": {"oracle_mae_median": float(oracle_support_tensor.median()), "end_to_end_mae_median": float(e2e_support_tensor.median()), "end_to_end_soft_dice_median": float(torch.tensor(e2e_support_dice).median()), "end_to_end_own_mae_mean": float(e2e_support_tensor.mean()), "end_to_end_shifted_mae_mean": float(shifted_support_tensor.mean())},
        "montage_sha256": {name: sha256_file(path) for name, path in montage_paths.items()},
        "test_access_authorized": True, "test_used": True, "random_generated_to_real_paired_metrics_computed": False,
        "rerun_or_test_driven_retuning_authorized": False,
        "next_gate": "Record exactly one human PASS/FAIL after reviewing all three registered montages.",
    })
    (args.output_dir / "STAGE2_FINAL_TEST_AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s -> %s" % (status, flags, summary_path), flush=True)


def parser() -> argparse.ArgumentParser:
    root = STEP_ROOT / "final_test/evaluation/step19b_stage2_final_test_gate"
    result = argparse.ArgumentParser(description="Audit the one-time Step19B final test.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "final_test/STAGE2_FINAL_TEST_PROTOCOL.json")
    result.add_argument("--sample-payload", type=Path, default=STEP_ROOT / "final_test/samples/step19b_stage2_final_test/stage2_final_test_samples.pt")
    result.add_argument("--receipt", type=Path, default=STEP_ROOT / "final_test/samples/step19b_stage2_final_test/RUN_RECEIPT.json")
    result.add_argument("--output-dir", type=Path, default=root)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
