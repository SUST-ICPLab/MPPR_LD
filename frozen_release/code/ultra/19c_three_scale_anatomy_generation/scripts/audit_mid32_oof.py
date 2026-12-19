#!/usr/bin/env python3
"""Audit leakage, Q2, manifold, condition response and decoded Mid32 OOF quality."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from audit_mid32_validation import compose_montage, condition_center, condition_panel
from export_mid32_oof import DDIM_STEPS, GUIDANCE_SCALE, STATUS as EXPORT_STATUS, training_hashes
from mid32_crossfit_common import MID32_CROSSFIT_STAGE, fit_normalization, verify_crossfit_basis
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder, soft_dice  # noqa: E402
from audit_stage2_validation import gradient_energy, rms_distance_matrix  # noqa: E402
from common import build_anatomical_support, downsample_blocks, make_anatomy_conditions, sha256_file, torch_load_compatible, upsample_blocks, write_csv, write_json  # noqa: E402
from crossfit_common import CROSSFIT_FOLD_COUNTS, CROSSFIT_FOLDS, fold_indices, subject_ids  # noqa: E402


AUDIT_STATUS = "NUMERIC_PASS_REQUIRES_MID32_OOF_VISUAL_REVIEW"
HERE = Path(__file__).resolve().parent


def med(values: List[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def expected_shapes() -> Dict[str, tuple[int, ...]]:
    return {
        "source_oof_low16": (56, 2, 16, 16, 16),
        "generated_mid_residual32_normalized": (56, 2, 32, 32, 32),
        "generated_mid_residual32": (56, 2, 32, 32, 32),
        "generated_low32": (56, 2, 32, 32, 32),
        "lesion_null_mid_residual32_normalized": (56, 2, 32, 32, 32),
        "lesion_null_mid_residual32": (56, 2, 32, 32, 32),
        "lesion_null_low32": (56, 2, 32, 32, 32),
        "fold_low16_mean": (56, 2),
        "fold_low16_std": (56, 2),
        "fold_mid_residual32_rms": (56, 2),
        "conditions_32": (56, 3, 32, 32, 32),
    }


def load_and_verify(args, verified):
    summary = __import__("json").loads(args.export_summary.read_text(encoding="utf-8"))
    if summary.get("status") != EXPORT_STATUS or summary.get("payload_sha256") != sha256_file(args.oof_payload):
        raise RuntimeError("Mid32 OOF export summary is stale or incomplete.")
    if summary.get("official_validation_used") is not False or summary.get("test_used") is not False:
        raise RuntimeError("Mid32 OOF export summary does not preserve data isolation.")
    oof = torch_load_compatible(args.oof_payload, "cpu")
    required = {
        "stage": MID32_CROSSFIT_STAGE, "status": EXPORT_STATUS,
        "ddim_steps": DDIM_STEPS, "guidance_scale": GUIDANCE_SCALE,
        "precision": "fp32", "official_validation_used": False,
        "test_access_authorized": False, "test_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
    }
    if any(oof.get(key) != value for key, value in required.items()):
        raise RuntimeError("Mid32 OOF payload contract changed or over-authorized itself.")
    if oof.get("input_hashes") != verified["hashes"] or oof.get("basis_hashes") != verified["basis_hashes"]:
        raise RuntimeError("Mid32 OOF evidence chain changed.")
    expected_impl = {**training_hashes(), "export_oof_sha256": sha256_file(HERE / "export_mid32_oof.py")}
    if oof.get("implementation_hashes") != expected_impl:
        raise RuntimeError("Mid32 OOF implementation changed after export.")
    tensors: Dict[str, torch.Tensor] = {}
    for name, shape in expected_shapes().items():
        value = oof.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise RuntimeError("Invalid Mid32 OOF tensor %s." % name)
        tensors[name] = value.float()
    return oof, tensors


def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Audit output directory is non-empty: %s" % args.output_dir)
    verified = verify_crossfit_basis(
        args.dataset, args.build_summary, args.dataset_audit, args.smoke_audit,
        args.formal_input_audit, args.visual_fail_gate,
    )
    oof, tensors = load_and_verify(args, verified)
    payload = verified["payload"]
    train_indices = verified["train_indices"]
    metadata = payload["metadata"]
    subjects = subject_ids(metadata, train_indices)
    rows = oof.get("metadata") or []
    if len(rows) != 56 or [str(row.get("subject_id")) for row in rows] != subjects:
        raise RuntimeError("Mid32 OOF rows do not cover the frozen train order.")
    if not torch.equal(tensors["source_oof_low16"], verified["oof_low"].float()):
        raise RuntimeError("Mid32 OOF source low16 differs from frozen Stage1 OOF.")
    if not torch.equal(tensors["conditions_32"], payload["conditions_32"][train_indices].float()):
        raise RuntimeError("Mid32 OOF conditions differ from the frozen dataset.")

    residual = tensors["generated_mid_residual32"]
    residual_norm = tensors["generated_mid_residual32_normalized"]
    low16 = tensors["source_oof_low16"]
    low32 = tensors["generated_low32"]
    null_residual = tensors["lesion_null_mid_residual32"]
    null_residual_norm = tensors["lesion_null_mid_residual32_normalized"]
    null_low32 = tensors["lesion_null_low32"]
    condition = tensors["conditions_32"]
    rms_by_row = tensors["fold_mid_residual32_rms"].view(56, 2, 1, 1, 1)
    if not torch.allclose(residual_norm * rms_by_row, residual, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Normalized and physical Mid32 OOF residuals disagree.")
    if not torch.allclose(null_residual_norm * rms_by_row, null_residual, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Normalized and physical null residuals disagree.")

    q2_max = max(float(downsample_blocks(residual, 2).abs().max()), float(downsample_blocks(null_residual, 2).abs().max()))
    preservation_max = max(
        float((downsample_blocks(low32, 2) - low16).abs().max()),
        float((downsample_blocks(null_low32, 2) - low16).abs().max()),
    )
    checkpoint_rows = {int(row["fold"]): row for row in oof.get("checkpoints", [])}
    if set(checkpoint_rows) != set(range(CROSSFIT_FOLDS)):
        raise RuntimeError("OOF payload must bind exactly five checkpoints.")
    fold_metrics: List[Dict[str, Any]] = []
    leakage_ok = True
    for fold in range(CROSSFIT_FOLDS):
        fit, heldout = fold_indices(payload, fold)
        positions = [train_indices.index(index) for index in heldout]
        fit_subjects = subject_ids(metadata, fit)
        observed = [rows[position] for position in positions]
        if any(row.get("fit_subjects") != fit_subjects or str(row["subject_id"]) in set(fit_subjects) for row in observed):
            leakage_ok = False
        checkpoint_path = Path(checkpoint_rows[fold]["checkpoint"])
        if sha256_file(checkpoint_path) != checkpoint_rows[fold]["checkpoint_sha256"]:
            raise RuntimeError("Fold %d checkpoint hash changed." % fold)
        state = torch_load_compatible(checkpoint_path, "cpu")
        contract = state.get("run_contract") or {}
        if contract.get("crossfit", {}).get("fit_subjects") != fit_subjects or contract.get("crossfit", {}).get("heldout_subjects") != subject_ids(metadata, heldout):
            leakage_ok = False
        mean, std, rms = fit_normalization(payload, fit)
        if not torch.equal(tensors["fold_low16_mean"][positions], mean[0, :, 0, 0, 0].expand(len(positions), -1)):
            leakage_ok = False
        if not torch.equal(tensors["fold_low16_std"][positions], std[0, :, 0, 0, 0].expand(len(positions), -1)):
            leakage_ok = False
        if not torch.equal(tensors["fold_mid_residual32_rms"][positions], rms[0, :, 0, 0, 0].expand(len(positions), -1)):
            leakage_ok = False
        fit_real = payload["mid_residual32_targets"][fit].float() / rms
        heldout_real = payload["mid_residual32_targets"][heldout].float() / rms
        generated = residual_norm[positions]
        heldout_nn = rms_distance_matrix(heldout_real, fit_real, torch.device(args.device)).min(dim=1).values
        generated_nn = rms_distance_matrix(generated, fit_real, torch.device(args.device)).min(dim=1).values
        limit = 1.5 * float(heldout_nn.max())
        floor = 0.02 * float(heldout_nn.median())
        fraction = float((generated_nn <= limit).float().mean())
        fold_metrics.append({
            "fold": fold, "fit_count": len(fit), "heldout_count": len(heldout),
            "generated_nn_fit_median": float(generated_nn.median()), "generated_nn_fit_min": float(generated_nn.min()),
            "heldout_real_nn_fit_median": float(heldout_nn.median()), "manifold_limit": limit,
            "manifold_fraction": fraction, "memorization_floor": floor,
            "manifold_pass": fraction >= 0.90, "no_near_copy_pass": float(generated_nn.min()) >= floor,
        })

    delta = (residual_norm - null_residual_norm).abs().mean(dim=1)
    response_rows: List[Dict[str, Any]] = []
    response_ratios: List[float] = []
    for index, subject in enumerate(subjects):
        lesion = condition[index, 1] > 0.5
        outside_mask = (condition[index, 2] > 0.25) & ~lesion
        inside = float(delta[index][lesion].mean()) if lesion.any() else math.nan
        outside = float(delta[index][outside_mask].mean()) if outside_mask.any() else math.nan
        ratio = inside / max(outside, 1e-8) if math.isfinite(inside) and math.isfinite(outside) else math.nan
        if math.isfinite(ratio):
            response_ratios.append(ratio)
        response_rows.append({"subject_id": subject, "oof_fold": rows[index]["oof_fold"], "lesion_delta": inside, "nonlesion_support_delta": outside, "lesion_to_nonlesion_ratio": ratio})
    response = torch.tensor(response_ratios)

    device = torch.device(args.device)
    paths = __import__("mid32_formal_inputs").step19b_paths()
    autoencoder = load_autoencoder(paths["autoencoder_checkpoint"], device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    representative = []
    for fold in range(CROSSFIT_FOLDS):
        positions = [index for index, row in enumerate(rows) if int(row["oof_fold"]) == fold]
        representative.extend([positions[0], positions[-1]])
    representative_set = set(representative)
    montage_rows = {name: [] for name in ("sagittal", "coronal", "axial")}
    decoded_rows: List[Dict[str, Any]] = []
    full_gradients: List[float] = []
    low16_gradients: List[float] = []
    true32_gradients: List[float] = []
    generated_gradients: List[float] = []
    low16_support_mae: List[float] = []
    generated_support_mae: List[float] = []
    shifted_support_mae: List[float] = []
    generated_support_dice: List[float] = []
    for output_index, source_index in enumerate(train_indices):
        true_low32 = upsample_blocks(payload["low16_targets"][source_index:source_index + 1].float(), 2) + payload["mid_residual32_targets"][source_index:source_index + 1].float()
        parents = [
            upsample_blocks(true_low32, 2) + payload["high_residual64_targets"][source_index:source_index + 1].float(),
            upsample_blocks(payload["low16_targets"][source_index:source_index + 1].float(), 4),
            upsample_blocks(true_low32, 2),
            upsample_blocks(low16[output_index:output_index + 1], 4),
            upsample_blocks(low32[output_index:output_index + 1], 2),
        ]
        decoded = [decode_parent_normalized(autoencoder, parent, parent_mean, parent_std, device) for parent in parents]
        full_gradients.append(gradient_energy(decoded[0])); low16_gradients.append(gradient_energy(decoded[1])); true32_gradients.append(gradient_energy(decoded[2])); generated_gradients.append(gradient_energy(decoded[4]))
        baseline_support, _ = build_anatomical_support(decoded[3], np.zeros_like(decoded[3]))
        generated_support, stats = build_anatomical_support(decoded[4], np.zeros_like(decoded[4]))
        baseline32 = make_anatomy_conditions(np.zeros_like(baseline_support), baseline_support, 32)[2]
        generated32 = make_anatomy_conditions(np.zeros_like(generated_support), generated_support, 32)[2]
        own = condition[output_index, 2]
        shifted = condition[(output_index + 1) % 56, 2]
        baseline_mae = float((baseline32 - own).abs().mean())
        generated_mae = float((generated32 - own).abs().mean())
        shifted_mae = float((generated32 - shifted).abs().mean())
        dice = soft_dice(generated32, own)
        low16_support_mae.append(baseline_mae); generated_support_mae.append(generated_mae); shifted_support_mae.append(shifted_mae); generated_support_dice.append(dice)
        decoded_rows.append({
            "subject_id": subjects[output_index], "oof_fold": rows[output_index]["oof_fold"],
            "support_fraction": stats["support_fraction"], "source_oof_low16_support_mae": baseline_mae,
            "generated_low32_support_mae": generated_mae, "shifted_support_mae": shifted_mae,
            "generated_low32_support_soft_dice": dice, "generated_low32_gradient_energy": generated_gradients[-1],
            "random_image_to_real_target_error_computed": False,
        })
        if output_index in representative_set:
            center = condition_center(condition[output_index])
            labels = ["real-AE", "true-low16", "true-low32", "OOF-low16", "OOF-low32"]
            for axis, name in enumerate(("sagittal", "coronal", "axial")):
                row = [condition_panel(condition[output_index], axis, center[axis], "%s F%d condition" % (subjects[output_index], rows[output_index]["oof_fold"]))]
                row.extend(gray_panel(volume, axis, center[axis], label) for volume, label in zip(decoded, labels))
                montage_rows[name].append(row)

    low16_gradient_median, true32_gradient_median = med(low16_gradients), med(true32_gradients)
    gradient_lower = low16_gradient_median + 0.25 * max(0.0, true32_gradient_median - low16_gradient_median)
    gradient_upper = 1.5 * max(med(full_gradients), true32_gradient_median)
    support_limit = 1.5 * max(low16_support_mae)
    channel_mean = residual_norm.mean(dim=(0, 2, 3, 4))
    channel_std = residual_norm.std(dim=(0, 2, 3, 4), unbiased=False)
    checks = {
        "all_payload_tensors_finite": True,
        "exact_56_train_coverage_once": len(rows) == len(set(subjects)) == 56,
        "fold_counts_frozen": [sum(int(row["oof_fold"]) == fold for row in rows) for fold in range(CROSSFIT_FOLDS)] == CROSSFIT_FOLD_COUNTS,
        "zero_subject_leakage": leakage_ok,
        "all_mid_residuals_in_Q2": q2_max < 1e-5,
        "source_low16_preserved": preservation_max < 2e-5,
        "all_fold_manifold_fraction_at_least_0p90": all(row["manifold_pass"] for row in fold_metrics),
        "no_exact_or_near_fit_copy": all(row["no_near_copy_pass"] for row in fold_metrics),
        "all_generated_low32_unique": int(torch.unique(low32.reshape(56, -1), dim=0).shape[0]) == 56,
        "normalized_channel_means_plausible": bool((channel_mean.abs() <= 0.5).all()),
        "normalized_channel_stds_plausible": bool(((channel_std >= 0.25) & (channel_std <= 2.5)).all()),
        "lesion_condition_response_localized": len(response) > 0 and float(response.median()) > 1.0,
        "lesion_condition_response_majority": len(response) > 0 and float((response > 1.0).float().mean()) >= 0.60,
        "generated_low32_recovers_mid_gradient": med(generated_gradients) >= gradient_lower and med(generated_gradients) <= gradient_upper,
        "decoded_support_error_calibrated": med(generated_support_mae) <= support_limit,
        "decoded_support_matches_own_better_than_shifted": float(np.mean(generated_support_mae)) < float(np.mean(shifted_support_mae)),
        "official_validation_unused": True, "test_unused": True, "paired_target_error_forbidden": True,
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = AUDIT_STATUS if not flags else "NUMERIC_FAIL_REQUIRES_INVESTIGATION"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    montage_paths = {name: args.output_dir / ("mid32_oof_%s.png" % name) for name in montage_rows}
    for name, path in montage_paths.items():
        compose_montage(path, montage_rows[name])
    write_csv(args.output_dir / "mid32_oof_fold_metrics.csv", fold_metrics)
    write_csv(args.output_dir / "mid32_oof_condition_response.csv", response_rows)
    write_csv(args.output_dir / "mid32_oof_decoded_metrics.csv", decoded_rows)
    summary = {
        "status": status, "flags": flags, "checks": checks, "stage": MID32_CROSSFIT_STAGE,
        "oof_payload": repo_path(args.oof_payload), "oof_payload_sha256": sha256_file(args.oof_payload),
        "fold_metrics": fold_metrics,
        "q2_contract": {"residual_D2_max_abs": q2_max, "low16_preservation_max_abs": preservation_max},
        "normalized_residual": {"channel_mean": channel_mean.tolist(), "channel_std": channel_std.tolist()},
        "condition_response": {"ratio_median": float(response.median()) if len(response) else math.nan, "fraction_gt_1": float((response > 1).float().mean()) if len(response) else math.nan, "valid_cases": len(response)},
        "gradient_recovery": {"true_full_median": med(full_gradients), "source_low16_median": low16_gradient_median, "true_low32_median": true32_gradient_median, "generated_low32_median": med(generated_gradients), "registered_lower": gradient_lower, "registered_upper": gradient_upper},
        "decoded_support": {"registered_limit": support_limit, "generated_mae_median": med(generated_support_mae), "generated_soft_dice_median": med(generated_support_dice), "own_mae_mean": float(np.mean(generated_support_mae)), "shifted_mae_mean": float(np.mean(shifted_support_mae))},
        "montage_subjects": [subjects[index] for index in representative],
        "montage_sha256": {name: sha256_file(path) for name, path in montage_paths.items()},
        "implementation_hashes": {"export_oof_sha256": sha256_file(HERE / "export_mid32_oof.py"), "audit_oof_sha256": sha256_file(Path(__file__).resolve())},
        "official_validation_used": False, "test_access_authorized": False, "test_used": False,
        "random_generated_to_real_paired_error_computed": False,
        "next_gate": "Human review of all five folds in all three views is required before High64 formal training.",
    }
    write_json(args.output_dir / "mid32_oof_audit_summary.json", summary)
    (args.output_dir / "MID32_OOF_AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s" % (status, flags), flush=True)
    if flags:
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit 56 train-only Mid32 generated-low32 OOF samples.")
    result.add_argument("--oof-payload", type=Path, default=STEP_ROOT / "oof/step19c_mid32_crossfit_v1/mid32_train_oof_low32.pt")
    result.add_argument("--export-summary", type=Path, default=STEP_ROOT / "oof/step19c_mid32_crossfit_v1/oof_export_summary.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "evaluation/step19c_mid32_crossfit_oof_gate")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--smoke-audit", type=Path, default=STEP_ROOT / "audit/mid32_smoke/audit_summary.json")
    result.add_argument("--formal-input-audit", type=Path, default=STEP_ROOT / "audit/mid32_formal_inputs/audit_summary.json")
    result.add_argument("--visual-fail-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_mid32_q2_seed20260734_val_gate/MID32_VISUAL_GATE.json")
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
