#!/usr/bin/env python3
"""Numeric and three-view decoded audit for full Step19C validation generation."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from audit_mid32_validation import compose_montage
from high64_common import HIGH64_STAGE, high_scale
from mid32_formal_inputs import step19b_paths
from sample_high64_full_validation import (
    DDIM_STEPS, GUIDANCE_SCALE, HIGH64_SAMPLE_SEEDS, HIGH64_SEEDS,
    MID32_REPLICATES, STATUS as SAMPLE_STATUS,
)
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder, soft_dice  # noqa: E402
from audit_stage2_validation import gradient_energy, rms_distance_matrix, stage2_condition_panel, stage2_spatial_center  # noqa: E402
from common import (  # noqa: E402
    build_anatomical_support, downsample_blocks, make_anatomy_conditions,
    sha256_file, torch_load_compatible, upsample_blocks, write_csv, write_json,
)


PASS_STATUS = "NUMERIC_PASS_REQUIRES_HIGH64_FULL_VISUAL_REVIEW"


def med(values: List[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def verify_samples(args, payload):
    summary = __import__("json").loads(args.sampling_summary.read_text(encoding="utf-8"))
    if summary.get("status") != SAMPLE_STATUS or summary.get("sample_payload_sha256") != sha256_file(args.sample_payload):
        raise RuntimeError("High64 sampling receipt is stale.")
    if summary.get("test_used") is not False or summary.get("mid32_intermediate_visual_gate_status") != "FAIL":
        raise RuntimeError("Sampling receipt hides the test boundary or Mid32 visual failure.")
    samples = torch_load_compatible(args.sample_payload, "cpu")
    required = {
        "stage": HIGH64_STAGE,
        "status": SAMPLE_STATUS,
        "high64_training_seeds": list(HIGH64_SEEDS),
        "selected_mid32_replicates": list(MID32_REPLICATES),
        "high64_sample_seeds": list(HIGH64_SAMPLE_SEEDS),
        "ddim_steps": DDIM_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "precision": "fp32",
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
        "mid32_intermediate_visual_gate_status": "FAIL",
    }
    if any(samples.get(key) != value for key, value in required.items()):
        raise RuntimeError("High64 validation sample contract changed.")
    if samples.get("implementation_sha256") != sha256_file(Path(__file__).with_name("sample_high64_full_validation.py")):
        raise RuntimeError("High64 sampling implementation changed after generation.")
    expected_shapes = {
        "generated_low32": (10, 2, 2, 32, 32, 32),
        "generated_high_residual64": (10, 2, 2, 2, 64, 64, 64),
        "lesion_null_high_residual64": (10, 2, 2, 64, 64, 64),
        "conditions_64": (10, 3, 64, 64, 64),
    }
    tensors = {}
    for name, shape in expected_shapes.items():
        value = samples.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise RuntimeError("Invalid full validation tensor: %s" % name)
        tensors[name] = value.float()
    val_indices = [int(x) for x in payload["split_indices"]["val"]]
    subjects = [str(payload["metadata"][index]["subject_id"]) for index in val_indices]
    if [str(row.get("subject_id")) for row in samples.get("metadata", [])] != subjects:
        raise RuntimeError("Full validation subjects differ from the frozen validation split.")
    return samples, tensors, val_indices, subjects


def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Audit output directory is non-empty: %s" % args.output_dir)
    device = torch.device(args.device)
    payload = torch_load_compatible(args.dataset, "cpu")
    samples, tensors, val_indices, subjects = verify_samples(args, payload)
    low32 = tensors["generated_low32"]
    high = tensors["generated_high_residual64"]
    lesion_null = tensors["lesion_null_high_residual64"]
    condition64 = tensors["conditions_64"]
    z64 = upsample_blocks(low32.flatten(0, 1), 2).reshape(10, 1, 2, 2, 64, 64, 64) + high

    q2_max = max(float(downsample_blocks(high.flatten(0, 2), 2).abs().max()), float(downsample_blocks(lesion_null.flatten(0, 1), 2).abs().max()))
    expanded_low = low32[:, None].expand(-1, 2, -1, -1, -1, -1, -1).reshape(40, 2, 32, 32, 32)
    preservation_max = float((downsample_blocks(z64.flatten(0, 2), 2) - expanded_low).abs().max())

    scale = high_scale(payload, "cpu")
    train_indices = [int(x) for x in payload["split_indices"]["train"]]
    train_real = payload["high_residual64_targets"][train_indices].float() / scale
    val_real = payload["high_residual64_targets"][val_indices].float() / scale
    generated_normalized = high.flatten(0, 2) / scale
    validation_nn = rms_distance_matrix(val_real, train_real, device).min(dim=1).values
    generated_nn = rms_distance_matrix(generated_normalized, train_real, device).min(dim=1).values
    manifold_limit = 1.5 * float(validation_nn.max())
    memorization_floor = 0.02 * float(validation_nn.median())
    reference_adjacent = (train_real - train_real.roll(1, dims=0)).square().mean(dim=(1, 2, 3, 4)).sqrt()
    within = (generated_normalized.reshape(10, 2, 2, -1)[:, :, 0] - generated_normalized.reshape(10, 2, 2, -1)[:, :, 1]).square().mean(dim=-1).sqrt().flatten()
    between_models = (generated_normalized.reshape(10, 2, 2, -1)[:, 0] - generated_normalized.reshape(10, 2, 2, -1)[:, 1]).square().mean(dim=-1).sqrt().flatten()
    diversity_lower = 0.05 * float(reference_adjacent.median())
    diversity_upper = 1.5 * float(torch.quantile(reference_adjacent, 0.95))

    delta = (high[:, :, 0] - lesion_null).abs().mean(dim=2)
    response_rows = []
    response_ratios = []
    for subject_index, subject in enumerate(subjects):
        lesion = condition64[subject_index, 1] > 0.5
        outside = (condition64[subject_index, 2] > 0.25) & ~lesion
        for model_index, seed in enumerate(HIGH64_SEEDS):
            inside_value = float(delta[subject_index, model_index][lesion].mean()) if lesion.any() else math.nan
            outside_value = float(delta[subject_index, model_index][outside].mean()) if outside.any() else math.nan
            ratio = inside_value / max(outside_value, 1e-8) if math.isfinite(inside_value) and math.isfinite(outside_value) else math.nan
            if math.isfinite(ratio): response_ratios.append(ratio)
            response_rows.append({"subject_id": subject, "high64_training_seed": seed, "lesion_delta": inside_value, "nonlesion_support_delta": outside_value, "lesion_to_nonlesion_ratio": ratio})
    response = torch.tensor(response_ratios)

    autoencoder_path = step19b_paths()["autoencoder_checkpoint"]
    autoencoder = load_autoencoder(autoencoder_path, device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    montage_rows = {name: [] for name in ("sagittal", "coronal", "axial")}
    decoded_rows: List[Dict[str, Any]] = []
    real_gradients: List[float] = []
    mid_gradients: List[float] = []
    final_gradients = {seed: [] for seed in HIGH64_SEEDS}
    mid_support_mae: List[float] = []
    final_support_mae: List[float] = []
    final_shifted_mae: List[float] = []
    final_dice: List[float] = []
    for subject_index, source_index in enumerate(val_indices):
        true_low32 = upsample_blocks(payload["low16_targets"][source_index:source_index + 1].float(), 2) + payload["mid_residual32_targets"][source_index:source_index + 1].float()
        true_parent = upsample_blocks(true_low32, 2) + payload["high_residual64_targets"][source_index:source_index + 1].float()
        real_decoded = decode_parent_normalized(autoencoder, true_parent, parent_mean, parent_std, device)
        real_gradients.append(gradient_energy(real_decoded))
        mid_decoded = []
        final_decoded: Dict[tuple[int, int], np.ndarray] = {}
        for replicate in range(2):
            decoded = decode_parent_normalized(autoencoder, upsample_blocks(low32[subject_index, replicate:replicate + 1], 2), parent_mean, parent_std, device)
            mid_decoded.append(decoded); mid_gradients.append(gradient_energy(decoded))
            support, _ = build_anatomical_support(decoded, np.zeros_like(decoded))
            derived = make_anatomy_conditions(np.zeros_like(support), support, 64)[2]
            mid_support_mae.append(float((derived - condition64[subject_index, 2]).abs().mean()))
            for model_index, seed in enumerate(HIGH64_SEEDS):
                decoded_final = decode_parent_normalized(autoencoder, z64[subject_index, model_index, replicate:replicate + 1], parent_mean, parent_std, device)
                final_decoded[(model_index, replicate)] = decoded_final
                gradient = gradient_energy(decoded_final); final_gradients[seed].append(gradient)
                support, stats = build_anatomical_support(decoded_final, np.zeros_like(decoded_final))
                derived = make_anatomy_conditions(np.zeros_like(support), support, 64)[2]
                own = float((derived - condition64[subject_index, 2]).abs().mean())
                shifted = float((derived - condition64[(subject_index + 1) % 10, 2]).abs().mean())
                dice = soft_dice(derived, condition64[subject_index, 2])
                final_support_mae.append(own); final_shifted_mae.append(shifted); final_dice.append(dice)
                decoded_rows.append({"subject_id": subjects[subject_index], "high64_training_seed": seed, "replicate": replicate, "support_fraction": stats["support_fraction"], "support_mae": own, "shifted_support_mae": shifted, "support_soft_dice": dice, "gradient_energy": gradient, "random_image_to_real_target_error_computed": False})
        center = stage2_spatial_center(condition64[subject_index])
        volumes = [real_decoded, mid_decoded[0], final_decoded[(0, 0)], final_decoded[(1, 0)], mid_decoded[1], final_decoded[(0, 1)], final_decoded[(1, 1)]]
        labels = ["real-AE", "mid-r0", "high36-r0", "high37-r0", "mid-r2", "high36-r2", "high37-r2"]
        for axis, name in enumerate(("sagittal", "coronal", "axial")):
            row = [stage2_condition_panel(condition64[subject_index], axis, center[axis], "%s condition" % subjects[subject_index])]
            row.extend(gray_panel(volume, axis, center[axis], label) for volume, label in zip(volumes, labels))
            montage_rows[name].append(row)

    mid_median = med(mid_gradients); real_median = med(real_gradients)
    gradient_lower = mid_median + 0.25 * max(0.0, real_median - mid_median)
    gradient_upper = 1.5 * max(real_median, mid_median)
    support_limit = 1.5 * max(mid_support_mae)
    channel_mean = generated_normalized.mean(dim=(0, 2, 3, 4))
    channel_std = generated_normalized.std(dim=(0, 2, 3, 4), unbiased=False)
    checks = {
        "all_full_validation_tensors_finite": True,
        "all_high_residuals_in_Q2": q2_max < 1e-5,
        "generated_low32_preserved": preservation_max < 2e-5,
        "generated_high_manifold_fraction_at_least_0p90": float((generated_nn <= manifold_limit).float().mean()) >= 0.90,
        "no_near_training_copy": float(generated_nn.min()) > memorization_floor,
        "within_condition_diversity_not_collapsed": float(within.median()) >= diversity_lower,
        "within_condition_diversity_not_explosive": float(within.median()) <= diversity_upper,
        "two_models_not_identical": float(between_models.median()) > 1e-4,
        "two_model_difference_not_explosive": float(between_models.median()) <= diversity_upper,
        "normalized_channel_means_plausible": bool((channel_mean.abs() <= 0.5).all()),
        "normalized_channel_stds_plausible": bool(((channel_std >= 0.25) & (channel_std <= 2.5)).all()),
        "lesion_condition_response_localized": len(response) > 0 and float(response.median()) > 1.0,
        "lesion_condition_response_majority": len(response) > 0 and float((response > 1.0).float().mean()) >= 0.60,
        "both_seeds_recover_registered_high_gradient": all(med(final_gradients[seed]) >= gradient_lower and med(final_gradients[seed]) <= gradient_upper for seed in HIGH64_SEEDS),
        "decoded_support_error_calibrated": med(final_support_mae) <= support_limit,
        "decoded_support_matches_own_better_than_shifted": float(np.mean(final_support_mae)) < float(np.mean(final_shifted_mae)),
        "mid32_visual_failure_disclosed": samples.get("mid32_intermediate_visual_gate_status") == "FAIL",
        "official_validation_only": True,
        "test_unused": True,
        "random_paired_target_error_forbidden": True,
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = PASS_STATUS if not flags else "NUMERIC_FAIL_REQUIRES_HIGH64_INVESTIGATION"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    montage_paths = {name: args.output_dir / ("high64_full_%s.png" % name) for name in montage_rows}
    for name, path in montage_paths.items(): compose_montage(path, montage_rows[name])
    write_csv(args.output_dir / "high64_full_decoded_metrics.csv", decoded_rows)
    write_csv(args.output_dir / "high64_full_condition_response.csv", response_rows)
    summary = {
        "status": status,
        "flags": flags,
        "checks": checks,
        "stage": HIGH64_STAGE,
        "split": "validation_only",
        "subjects": subjects,
        "sample_payload": repo_path(args.sample_payload),
        "sample_payload_sha256": sha256_file(args.sample_payload),
        "autoencoder_checkpoint": repo_path(autoencoder_path),
        "autoencoder_checkpoint_sha256": sha256_file(autoencoder_path),
        "q2_contract": {"high_residual_D2_max_abs": q2_max, "generated_low32_preservation_max_abs": preservation_max},
        "manifold": {"registered_limit": manifold_limit, "memorization_floor": memorization_floor, "generated_nn_train_median": float(generated_nn.median()), "generated_fraction": float((generated_nn <= manifold_limit).float().mean()), "minimum_generated_nn_train": float(generated_nn.min())},
        "diversity": {"registered_lower": diversity_lower, "registered_upper": diversity_upper, "within_condition_median": float(within.median()), "between_model_median": float(between_models.median()), "channel_mean": channel_mean.tolist(), "channel_std": channel_std.tolist()},
        "condition_response": {"ratio_median": float(response.median()) if len(response) else math.nan, "fraction_gt_1": float((response > 1).float().mean()) if len(response) else math.nan, "valid_rows": len(response)},
        "gradient_recovery": {"real_ae_median": real_median, "generated_mid32_median": mid_median, "registered_lower": gradient_lower, "registered_upper": gradient_upper, "by_high64_seed": {str(seed): med(final_gradients[seed]) for seed in HIGH64_SEEDS}},
        "decoded_support": {"registered_limit": support_limit, "final_mae_median": med(final_support_mae), "final_soft_dice_median": med(final_dice), "own_mae_mean": float(np.mean(final_support_mae)), "shifted_mae_mean": float(np.mean(final_shifted_mae))},
        "montage_sha256": {name: sha256_file(path) for name, path in montage_paths.items()},
        "mid32_intermediate_visual_gate_status": "FAIL",
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "random_generated_to_real_paired_error_computed": False,
        "quality_claim_authorized": False,
        "next_gate": "Human review of all ten subjects in all three views is required.",
        "implementation_hashes": {"sampler_sha256": sha256_file(Path(__file__).with_name("sample_high64_full_validation.py")), "auditor_sha256": sha256_file(Path(__file__).resolve())},
    }
    write_json(args.output_dir / "high64_full_audit_summary.json", summary)
    (args.output_dir / "HIGH64_FULL_AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s" % (status, flags), flush=True)
    if flags: raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit full generated-low32 plus generated-High64 validation MRI.")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--sample-payload", type=Path, default=STEP_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0/high64_full_validation_samples.pt")
    result.add_argument("--sampling-summary", type=Path, default=STEP_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0/sampling_summary.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "evaluation/step19c_high64_two_seed_full_val_gate")
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
