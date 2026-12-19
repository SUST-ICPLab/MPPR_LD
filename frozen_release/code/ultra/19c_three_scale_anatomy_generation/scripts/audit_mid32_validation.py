#!/usr/bin/env python3
"""Numeric and three-view decoded audit for Step19C Mid32 validation samples."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from mid32_common import MID32_STAGE, residual_scale
from mid32_formal_inputs import step19b_paths, verify_formal_inputs
from sample_mid32_validation import DDIM_STEPS, E2E_SAMPLE_SEEDS, GUIDANCE_SCALE, ORACLE_SAMPLE_SEEDS
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder, soft_dice  # noqa: E402
from audit_stage2_validation import gradient_energy, rms_distance_matrix  # noqa: E402
from common import (  # noqa: E402
    build_anatomical_support,
    downsample_blocks,
    make_anatomy_conditions,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
    write_csv,
    write_json,
)


def quantile(value: torch.Tensor, probability: float) -> float:
    return float(torch.quantile(value.float(), probability))


def condition_center(condition32: torch.Tensor) -> Tuple[int, int, int]:
    weight = condition32[2].float().clamp_min(0)
    coordinates = torch.nonzero(weight > 0, as_tuple=False)
    if coordinates.numel() == 0:
        return 64, 64, 64
    selected = weight[weight > 0]
    center32 = (coordinates.float() * selected[:, None]).sum(dim=0) / selected.sum().clamp_min(1e-8)
    center128 = ((center32 + 0.5) * 4.0 - 0.5).round().long().clamp(0, 127)
    return tuple(int(value) for value in center128.tolist())


def condition_panel(condition32: torch.Tensor, axis: int, index128: int, label: str, size: int = 192) -> Image.Image:
    index32 = min(31, max(0, int(round((index128 + 0.5) / 4.0 - 0.5))))
    support = np.rot90(np.take(condition32[2].cpu().numpy(), index32, axis=axis))
    lesion = np.rot90(np.take(condition32[1].cpu().numpy(), index32, axis=axis))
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


def compose_montage(path: Path, rows: List[List[Image.Image]]) -> None:
    width = sum(panel.width for panel in rows[0])
    height = sum(row[0].height for row in rows)
    montage = Image.new("RGB", (width, height), "black")
    y = 0
    for row in rows:
        x = 0
        for panel in row:
            montage.paste(panel, (x, y)); x += panel.width
        y += row[0].height
    path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(path)


def verify_sample_chain(args: argparse.Namespace, verified: Dict[str, Any]) -> Dict[str, Any]:
    summary = load_json(args.sampling_summary)
    if summary.get("status") != "VALIDATION_SAMPLES_REQUIRE_MID32_ORACLE_AND_END_TO_END_AUDIT":
        raise RuntimeError("Sampling summary status changed.")
    if summary.get("sample_payload_sha256") != sha256_file(args.sample_payload) or summary.get("test_used") is not False:
        raise RuntimeError("Sampling summary payload identity/test boundary changed.")
    samples = torch_load_compatible(args.sample_payload, "cpu")
    required = {
        "stage": MID32_STAGE,
        "status": "VALIDATION_SAMPLES_REQUIRE_MID32_ORACLE_AND_END_TO_END_AUDIT",
        "training_seed": args.training_seed,
        "ddim_steps": DDIM_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "precision": "fp32",
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
    }
    if any(samples.get(key) != value for key, value in required.items()):
        raise RuntimeError("Mid32 sample contract is stale or over-authorized.")
    if samples.get("input_hashes") != verified["hashes"]:
        raise RuntimeError("Sample input evidence differs from the current chain.")
    if tuple(samples.get("oracle_sample_seeds", ())) != ORACLE_SAMPLE_SEEDS or tuple(samples.get("e2e_sample_seeds", ())) != E2E_SAMPLE_SEEDS:
        raise RuntimeError("Mid32 validation sample seeds changed.")
    checkpoint = torch_load_compatible(args.checkpoint, "cpu")
    if samples.get("checkpoint_sha256") != sha256_file(args.checkpoint) or checkpoint.get("test_used") is not False:
        raise RuntimeError("Samples are not bound to the supplied test-isolated checkpoint.")
    contract = checkpoint.get("run_contract") or {}
    expected_code = {
        **contract.get("implementation_hashes", {}),
        "sampler_sha256": sha256_file(Path(__file__).with_name("sample_mid32_validation.py")),
    }
    if samples.get("implementation_hashes") != expected_code:
        raise RuntimeError("Sampling implementation changed after sample creation.")
    return samples


def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Audit output directory is non-empty: %s" % args.output_dir)
    device = torch.device(args.device)
    verified = verify_formal_inputs(args.dataset, args.build_summary, args.dataset_audit, args.smoke_audit)
    samples = verify_sample_chain(args, verified)
    payload = verified["payload"]
    train_indices, val_indices = verified["train_indices"], verified["val_indices"]
    expected_shapes = {
        "true_low16": (10, 2, 16, 16, 16),
        "true_mid_residual32": (10, 2, 32, 32, 32),
        "oracle_generated_mid_residual32": (10, 2, 2, 32, 32, 32),
        "e2e_generated_low16": (10, 4, 2, 16, 16, 16),
        "e2e_generated_mid_residual32": (10, 4, 2, 32, 32, 32),
        "e2e_lesion_null_mid_residual32": (10, 2, 32, 32, 32),
        "conditions_32": (10, 3, 32, 32, 32),
    }
    tensors: Dict[str, torch.Tensor] = {}
    for name, shape in expected_shapes.items():
        value = samples.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise RuntimeError("Invalid Mid32 sample tensor %s." % name)
        tensors[name] = value.float()
    subjects = [str(payload["metadata"][index]["subject_id"]) for index in val_indices]
    if [str(row.get("subject_id")) for row in samples.get("metadata", [])] != subjects:
        raise RuntimeError("Samples do not cover all validation subjects in order.")
    if not torch.equal(tensors["true_low16"], payload["low16_targets"][val_indices].float()):
        raise RuntimeError("Sample oracle low16 differs from the dataset.")
    if not torch.equal(tensors["true_mid_residual32"], payload["mid_residual32_targets"][val_indices].float()):
        raise RuntimeError("Sample true Mid32 targets differ from the dataset.")
    if not torch.equal(tensors["conditions_32"], payload["conditions_32"][val_indices].float()):
        raise RuntimeError("Sample conditions differ from the dataset.")

    true_low = tensors["true_low16"]
    oracle_mid = tensors["oracle_generated_mid_residual32"]
    e2e_low = tensors["e2e_generated_low16"]
    e2e_mid = tensors["e2e_generated_mid_residual32"]
    lesion_null = tensors["e2e_lesion_null_mid_residual32"]
    condition32 = tensors["conditions_32"]
    oracle_low32 = upsample_blocks(true_low, 2).unsqueeze(1) + oracle_mid
    e2e_low32 = upsample_blocks(e2e_low.flatten(0, 1), 2).reshape(10, 4, 2, 32, 32, 32) + e2e_mid
    q_max = max(
        float(downsample_blocks(oracle_mid.flatten(0, 1), 2).abs().max()),
        float(downsample_blocks(e2e_mid.flatten(0, 1), 2).abs().max()),
        float(downsample_blocks(lesion_null, 2).abs().max()),
    )
    oracle_preservation = float((downsample_blocks(oracle_low32.flatten(0, 1), 2) - true_low.unsqueeze(1).expand(-1, 2, -1, -1, -1, -1).flatten(0, 1)).abs().max())
    e2e_preservation = float((downsample_blocks(e2e_low32.flatten(0, 1), 2) - e2e_low.flatten(0, 1)).abs().max())

    scale = residual_scale(payload, "cpu")
    train_real = payload["mid_residual32_targets"][train_indices].float() / scale
    val_real = payload["mid_residual32_targets"][val_indices].float() / scale
    oracle_normalized = oracle_mid.flatten(0, 1) / scale
    e2e_normalized = e2e_mid.flatten(0, 1) / scale
    validation_nn = rms_distance_matrix(val_real, train_real, device).min(dim=1).values
    oracle_nn = rms_distance_matrix(oracle_normalized, train_real, device).min(dim=1).values
    e2e_nn = rms_distance_matrix(e2e_normalized, train_real, device).min(dim=1).values
    manifold_limit = 1.5 * float(validation_nn.max())
    memorization_floor = 0.02 * float(validation_nn.median())
    train_matrix = rms_distance_matrix(train_real, train_real, device)
    train_pairwise = train_matrix[torch.triu(torch.ones_like(train_matrix, dtype=torch.bool), diagonal=1)]
    within: List[float] = []
    for index in range(10):
        matrix = rms_distance_matrix(e2e_normalized[index * 4:(index + 1) * 4], e2e_normalized[index * 4:(index + 1) * 4], device)
        within.extend(float(value) for value in matrix[torch.triu(torch.ones_like(matrix, dtype=torch.bool), diagonal=1)])
    within_tensor = torch.tensor(within)
    diversity_lower = 0.05 * float(train_pairwise.median())
    diversity_upper = 1.5 * quantile(train_pairwise, 0.95)

    delta = (e2e_mid[:, 0] - lesion_null).abs().mean(dim=1)
    response_rows: List[Dict[str, Any]] = []
    response_ratios: List[float] = []
    for index, subject in enumerate(subjects):
        lesion = condition32[index, 1] > 0.5
        outside_mask = (condition32[index, 2] > 0.25) & ~lesion
        inside = float(delta[index][lesion].mean()) if lesion.any() else math.nan
        outside = float(delta[index][outside_mask].mean()) if outside_mask.any() else math.nan
        ratio = inside / max(outside, 1e-8) if math.isfinite(inside) and math.isfinite(outside) else math.nan
        if math.isfinite(ratio): response_ratios.append(ratio)
        response_rows.append({"subject_id": subject, "lesion_delta": inside, "nonlesion_support_delta": outside, "lesion_to_nonlesion_ratio": ratio})
    response_tensor = torch.tensor(response_ratios)

    paths = step19b_paths()
    autoencoder = load_autoencoder(paths["autoencoder_checkpoint"], device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    montage_rows = {name: [] for name in ("sagittal", "coronal", "axial")}
    decoded_rows: List[Dict[str, Any]] = []
    full_gradients: List[float] = []; low16_gradients: List[float] = []; low32_gradients: List[float] = []
    oracle_gradients: List[float] = []; e2e_gradients: List[float] = []
    low16_support_mae: List[float] = []; oracle_support_mae: List[float] = []; e2e_support_mae: List[float] = []
    e2e_shifted_mae: List[float] = []; e2e_support_dice: List[float] = []
    for subject_index, source_index in enumerate(val_indices):
        low16_parent = upsample_blocks(payload["low16_targets"][source_index:source_index + 1].float(), 4)
        true_low32 = upsample_blocks(payload["low16_targets"][source_index:source_index + 1].float(), 2) + payload["mid_residual32_targets"][source_index:source_index + 1].float()
        low32_parent = upsample_blocks(true_low32, 2)
        full_parent = low32_parent + payload["high_residual64_targets"][source_index:source_index + 1].float()
        full_decoded = decode_parent_normalized(autoencoder, full_parent, parent_mean, parent_std, device)
        low16_decoded = decode_parent_normalized(autoencoder, low16_parent, parent_mean, parent_std, device)
        low32_decoded = decode_parent_normalized(autoencoder, low32_parent, parent_mean, parent_std, device)
        full_gradients.append(gradient_energy(full_decoded)); low16_gradients.append(gradient_energy(low16_decoded)); low32_gradients.append(gradient_energy(low32_decoded))
        low16_support, _ = build_anatomical_support(low16_decoded, np.zeros_like(low16_decoded))
        low16_condition = make_anatomy_conditions(np.zeros_like(low16_support), low16_support, 32)[2]
        low16_support_mae.append(float((low16_condition - condition32[subject_index, 2]).abs().mean()))
        oracle_first = None
        for replicate in range(2):
            parent = upsample_blocks(oracle_low32[subject_index, replicate:replicate + 1], 2)
            decoded = decode_parent_normalized(autoencoder, parent, parent_mean, parent_std, device)
            if replicate == 0: oracle_first = decoded
            support, stats = build_anatomical_support(decoded, np.zeros_like(decoded)); derived = make_anatomy_conditions(np.zeros_like(support), support, 32)[2]
            mae = float((derived - condition32[subject_index, 2]).abs().mean()); gradient = gradient_energy(decoded)
            oracle_support_mae.append(mae); oracle_gradients.append(gradient)
            decoded_rows.append({"subject_id": subjects[subject_index], "branch": "oracle", "replicate": replicate, "support_fraction": stats["support_fraction"], "support_mae": mae, "gradient_energy": gradient})
        generated_low_parent = upsample_blocks(e2e_low[subject_index, 0:1], 4)
        generated_low_decoded = decode_parent_normalized(autoencoder, generated_low_parent, parent_mean, parent_std, device)
        e2e_first = None
        for replicate in range(4):
            parent = upsample_blocks(e2e_low32[subject_index, replicate:replicate + 1], 2)
            decoded = decode_parent_normalized(autoencoder, parent, parent_mean, parent_std, device)
            if replicate == 0: e2e_first = decoded
            support, stats = build_anatomical_support(decoded, np.zeros_like(decoded)); derived = make_anatomy_conditions(np.zeros_like(support), support, 32)[2]
            own = float((derived - condition32[subject_index, 2]).abs().mean()); shifted = float((derived - condition32[(subject_index + 1) % 10, 2]).abs().mean())
            dice = soft_dice(derived, condition32[subject_index, 2]); gradient = gradient_energy(decoded)
            e2e_support_mae.append(own); e2e_shifted_mae.append(shifted); e2e_support_dice.append(dice); e2e_gradients.append(gradient)
            decoded_rows.append({"subject_id": subjects[subject_index], "branch": "end_to_end", "replicate": replicate, "support_fraction": stats["support_fraction"], "support_mae": own, "shifted_support_mae": shifted, "support_soft_dice": dice, "gradient_energy": gradient})
        assert oracle_first is not None and e2e_first is not None
        center = condition_center(condition32[subject_index])
        volumes = [full_decoded, low16_decoded, low32_decoded, oracle_first, generated_low_decoded, e2e_first]
        labels = ["real-AE", "true-low16", "true-low32", "oracle-mid32", "e2e-low16", "e2e-mid32"]
        for axis, name in enumerate(("sagittal", "coronal", "axial")):
            row = [condition_panel(condition32[subject_index], axis, center[axis], "%s condition" % subjects[subject_index])]
            row.extend(gray_panel(volume, axis, center[axis], label) for volume, label in zip(volumes, labels))
            montage_rows[name].append(row)

    med = lambda values: float(np.median(np.asarray(values, dtype=np.float64)))
    low16_gradient_median, low32_gradient_median = med(low16_gradients), med(low32_gradients)
    gradient_lower = low16_gradient_median + 0.25 * max(0.0, low32_gradient_median - low16_gradient_median)
    gradient_upper = 1.5 * max(med(full_gradients), low32_gradient_median)
    support_limit = 1.5 * max(low16_support_mae)
    channel_mean = e2e_normalized.mean(dim=(0, 2, 3, 4)); channel_std = e2e_normalized.std(dim=(0, 2, 3, 4), unbiased=False)
    checks = {
        "all_sample_tensors_finite": True,
        "all_mid_residuals_in_Q2": q_max < 1e-5,
        "oracle_low16_preserved": oracle_preservation < 2e-5,
        "end_to_end_low16_preserved": e2e_preservation < 2e-5,
        "oracle_manifold_fraction_at_least_0p90": float((oracle_nn <= manifold_limit).float().mean()) >= 0.90,
        "end_to_end_manifold_fraction_at_least_0p90": float((e2e_nn <= manifold_limit).float().mean()) >= 0.90,
        "no_near_training_copy": float(torch.cat([oracle_nn, e2e_nn]).min()) > memorization_floor,
        "end_to_end_diversity_not_collapsed": med(within) >= diversity_lower,
        "end_to_end_diversity_not_explosive": med(within) <= diversity_upper,
        "normalized_channel_means_plausible": bool((channel_mean.abs() <= 0.5).all()),
        "normalized_channel_stds_plausible": bool(((channel_std >= 0.25) & (channel_std <= 2.5)).all()),
        "lesion_condition_response_localized": len(response_ratios) > 0 and float(response_tensor.median()) > 1.0,
        "lesion_condition_response_majority": len(response_ratios) > 0 and float((response_tensor > 1).float().mean()) >= 0.60,
        "deterministic_low32_has_more_gradient_than_low16": low32_gradient_median > low16_gradient_median,
        "oracle_recovers_registered_mid_gradient": med(oracle_gradients) >= gradient_lower and med(oracle_gradients) <= gradient_upper,
        "end_to_end_recovers_registered_mid_gradient": med(e2e_gradients) >= gradient_lower and med(e2e_gradients) <= gradient_upper,
        "oracle_support_error_calibrated": med(oracle_support_mae) <= support_limit,
        "end_to_end_support_error_calibrated": med(e2e_support_mae) <= support_limit,
        "end_to_end_support_matches_own_better_than_shifted": float(np.mean(e2e_support_mae)) < float(np.mean(e2e_shifted_mae)),
        "official_validation_only": True, "test_unused": True, "random_paired_target_error_forbidden": True,
    }
    flags = [name for name, passed in checks.items() if not passed]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    montage_paths = {name: args.output_dir / ("mid32_%s.png" % name) for name in montage_rows}
    for name, path in montage_paths.items(): compose_montage(path, montage_rows[name])
    write_csv(args.output_dir / "mid32_decoded_metrics.csv", decoded_rows)
    write_csv(args.output_dir / "mid32_condition_response.csv", response_rows)
    summary = {
        "status": "NUMERIC_PASS_REQUIRES_MID32_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL_REQUIRES_INVESTIGATION",
        "flags": flags, "checks": checks, "stage": MID32_STAGE, "training_seed": args.training_seed,
        "checkpoint": repo_path(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "sample_payload": repo_path(args.sample_payload), "sample_payload_sha256": sha256_file(args.sample_payload),
        "split": "validation_only", "subjects": subjects,
        "q2_contract": {"sampled_residual_D2_max_abs": q_max, "oracle_low16_preservation_max_abs": oracle_preservation, "end_to_end_low16_preservation_max_abs": e2e_preservation},
        "manifold": {"validation_nn_train_median": float(validation_nn.median()), "registered_limit": manifold_limit, "memorization_floor": memorization_floor, "oracle_nn_train_median": float(oracle_nn.median()), "oracle_fraction": float((oracle_nn <= manifold_limit).float().mean()), "end_to_end_nn_train_median": float(e2e_nn.median()), "end_to_end_fraction": float((e2e_nn <= manifold_limit).float().mean()), "minimum_generated_nn_train": float(torch.cat([oracle_nn, e2e_nn]).min())},
        "diversity": {"within_condition_end_to_end_median": med(within), "registered_lower": diversity_lower, "registered_upper": diversity_upper, "generated_channel_mean": channel_mean.tolist(), "generated_channel_std": channel_std.tolist()},
        "condition_response": {"ratio_median": float(response_tensor.median()) if len(response_ratios) else math.nan, "fraction_gt_1": float((response_tensor > 1).float().mean()) if len(response_ratios) else math.nan, "valid_cases": len(response_ratios)},
        "gradient_recovery": {"true_full_median": med(full_gradients), "true_low16_median": low16_gradient_median, "true_low32_median": low32_gradient_median, "oracle_median": med(oracle_gradients), "end_to_end_median": med(e2e_gradients), "registered_lower": gradient_lower, "registered_upper": gradient_upper},
        "decoded_support": {"true_low16_support_mae_max": max(low16_support_mae), "registered_limit": support_limit, "oracle_mae_median": med(oracle_support_mae), "end_to_end_mae_median": med(e2e_support_mae), "end_to_end_soft_dice_median": med(e2e_support_dice), "end_to_end_own_mae_mean": float(np.mean(e2e_support_mae)), "end_to_end_shifted_mae_mean": float(np.mean(e2e_shifted_mae))},
        "montage_sha256": {name: sha256_file(path) for name, path in montage_paths.items()},
        "implementation_hashes": {"sampler_sha256": sha256_file(Path(__file__).with_name("sample_mid32_validation.py")), "auditor_sha256": sha256_file(Path(__file__).resolve())},
        "official_validation_used": True, "test_access_authorized": False, "test_used": False,
        "random_generated_to_real_paired_error_computed": False,
        "next_gate": "Human must review all three Mid32 montages before recording a seed gate.",
    }
    write_json(args.output_dir / "mid32_audit_summary.json", summary)
    (args.output_dir / "MID32_AUDIT_STATUS.txt").write_text(summary["status"] + "\n", encoding="utf-8")
    print("[%s] flags=%s" % (summary["status"], flags), flush=True)
    if flags: raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit Step19C Mid32 validation samples.")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--smoke-audit", type=Path, default=STEP_ROOT / "audit/mid32_smoke/audit_summary.json")
    result.add_argument("--training-seed", type=int, required=True)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--sample-payload", type=Path, required=True)
    result.add_argument("--sampling-summary", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__": audit(parser().parse_args())
