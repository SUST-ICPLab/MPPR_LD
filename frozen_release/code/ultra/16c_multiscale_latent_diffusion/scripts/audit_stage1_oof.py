#!/usr/bin/env python3
"""Independent leakage, manifold, condition and decoded-support audit of Stage 1 OOF lows."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from audit_stage1_low16 import condition_panel, decode_parent_normalized, gray_panel, load_autoencoder, rms_distances, soft_dice, spatial_center
from common import build_anatomical_support, make_anatomy_conditions, sha256_file, torch_load_compatible, upsample_blocks, write_csv, write_json
from crossfit_common import CROSSFIT_FOLDS, CROSSFIT_FOLD_COUNTS, CROSSFIT_STAGE, fold_indices, fold_normalization, subject_ids, verify_promotion
from stage1_common import verify_phase_a


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent


def write_oof_montage(path: Path, rows: List[Tuple[str, torch.Tensor, Tuple[int, int, int], np.ndarray, np.ndarray]], axis: int) -> None:
    panel_rows: List[List[Image.Image]] = []
    for subject, condition, center, true_low, oof_low in rows:
        index = center[axis]
        panel_rows.append([
            condition_panel(condition, axis, index, "%s condition" % subject),
            gray_panel(true_low, axis, index, "true-low"),
            gray_panel(oof_low, axis, index, "OOF-low"),
        ])
    width = sum(panel.width for panel in panel_rows[0])
    height = sum(row[0].height for row in panel_rows)
    montage = Image.new("RGB", (width, height), "black")
    y = 0
    for row in panel_rows:
        x = 0
        for panel in row:
            montage.paste(panel, (x, y))
            x += panel.width
        y += row[0].height
    path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(path)


def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Audit output directory is non-empty: %s" % args.output_dir)
    device = torch.device(args.device)
    scale_montages = {"sagittal": args.scale_montage_sagittal, "coronal": args.scale_montage_coronal, "axial": args.scale_montage_axial}
    parent, phase_hashes = verify_phase_a(
        args.dataset, args.numeric_audit, args.support_gate, args.support_montage,
        args.scale_summary, args.scale_metrics, scale_montages, args.scale_gate,
        args.autoencoder_checkpoint, args.autoencoder_implementation, args.latent_path,
    )
    verify_promotion(args.promotion, args.gate_a, args.gate_b, phase_hashes)
    oof = torch_load_compatible(args.oof_payload, "cpu")
    if oof.get("stage") != CROSSFIT_STAGE or oof.get("status") != "OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT":
        raise RuntimeError("Not a pending formal Stage 1 OOF payload.")
    if oof.get("phase_a_hashes") != phase_hashes or oof.get("promotion_sha256") != sha256_file(args.promotion):
        raise RuntimeError("OOF payload evidence chain changed.")
    if oof.get("official_validation_used") is not False or oof.get("test_used") is not False:
        raise RuntimeError("OOF payload does not prove validation/test isolation.")
    if oof.get("random_generated_to_real_paired_error_is_valid") is not False:
        raise RuntimeError("OOF payload incorrectly authorizes paired generation error.")
    expected_impl = {
        "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
        "crossfit_common_sha256": sha256_file(HERE / "crossfit_common.py"),
        "train_crossfit_sha256": sha256_file(HERE / "train_stage1_crossfit.py"),
        "export_oof_sha256": sha256_file(HERE / "export_stage1_oof.py"),
    }
    if oof.get("implementation_hashes") != expected_impl:
        raise RuntimeError("OOF implementation changed after export.")

    names = ("oof_low_normalized", "oof_low", "lesion_null_low_normalized", "lesion_null_low")
    tensors = [oof.get(name) for name in names]
    if not all(isinstance(value, torch.Tensor) and tuple(value.shape) == (56, 2, 16, 16, 16) for value in tensors):
        raise RuntimeError("OOF low tensors must all have shape [56,2,16,16,16].")
    condition = oof.get("conditions_16")
    if not isinstance(condition, torch.Tensor) or tuple(condition.shape) != (56, 3, 16, 16, 16):
        raise RuntimeError("OOF conditions must have shape [56,3,16,16,16].")
    if not all(torch.isfinite(value).all() for value in [*tensors, condition]):
        raise RuntimeError("OOF payload contains NaN/Inf.")
    train_indices = [int(value) for value in parent["split_indices"]["train"]]
    metadata = parent["metadata"]
    rows = oof.get("metadata") or []
    if len(rows) != 56:
        raise RuntimeError("OOF metadata must contain 56 rows.")
    expected_subjects = subject_ids(metadata, train_indices)
    if [str(row.get("subject_id")) for row in rows] != expected_subjects:
        raise RuntimeError("OOF rows do not follow the frozen 56-train order.")
    if not torch.equal(condition, parent["conditions_16"][train_indices].float()):
        raise RuntimeError("OOF conditions differ from the frozen training conditions.")

    low = parent["low_targets"].float()
    generated_norm = oof["oof_low_normalized"].float()
    generated = oof["oof_low"].float()
    null_norm = oof["lesion_null_low_normalized"].float()
    fold_metrics: List[Dict[str, Any]] = []
    all_generated_nn: List[torch.Tensor] = []
    all_heldout_nn: List[torch.Tensor] = []
    leakage_ok = True
    checkpoint_rows = {int(row["fold"]): row for row in oof.get("checkpoints", [])}
    if set(checkpoint_rows) != set(range(CROSSFIT_FOLDS)):
        raise RuntimeError("OOF payload must bind exactly five checkpoints.")
    for fold in range(CROSSFIT_FOLDS):
        fit, heldout = fold_indices(parent, fold)
        output_positions = [train_indices.index(index) for index in heldout]
        observed_rows = [rows[position] for position in output_positions]
        fit_subjects = subject_ids(metadata, fit)
        if any(row.get("fit_subjects") != fit_subjects or str(row["subject_id"]) in set(fit_subjects) for row in observed_rows):
            leakage_ok = False
        checkpoint_path = Path(checkpoint_rows[fold]["checkpoint"])
        if sha256_file(checkpoint_path) != checkpoint_rows[fold]["checkpoint_sha256"]:
            raise RuntimeError("Fold %d checkpoint hash changed." % fold)
        state = torch_load_compatible(checkpoint_path, "cpu")
        contract = state.get("run_contract") or {}
        if contract.get("crossfit", {}).get("fit_subjects") != fit_subjects or contract.get("crossfit", {}).get("heldout_subjects") != subject_ids(metadata, heldout):
            leakage_ok = False
        mean, std = fold_normalization(low, fit)
        stored_mean = torch.tensor(contract["normalization"]["low_mean"]).view_as(mean)
        stored_std = torch.tensor(contract["normalization"]["low_std"]).view_as(std)
        if not torch.equal(mean, stored_mean) or not torch.equal(std, stored_std):
            leakage_ok = False
        expected_normalized = (generated[output_positions] - mean) / std
        if not torch.allclose(expected_normalized, generated_norm[output_positions], atol=1e-6, rtol=1e-6):
            raise RuntimeError("Fold %d normalized and physical OOF lows disagree." % fold)
        fit_real = (low[fit] - mean) / std
        heldout_real = (low[heldout] - mean) / std
        current_generated = generated_norm[output_positions]
        heldout_nn = rms_distances(heldout_real, fit_real).min(dim=1).values
        generated_nn = rms_distances(current_generated, fit_real).min(dim=1).values
        limit = 1.5 * float(heldout_nn.max())
        floor = 0.02 * float(heldout_nn.median())
        fraction = float((generated_nn <= limit).float().mean())
        fold_metrics.append({
            "fold": fold, "fit_count": len(fit), "heldout_count": len(heldout),
            "generated_nn_fit_median": float(generated_nn.median()),
            "generated_nn_fit_min": float(generated_nn.min()),
            "heldout_real_nn_fit_median": float(heldout_nn.median()),
            "manifold_limit": limit, "manifold_fraction": fraction, "memorization_floor": floor,
            "manifold_pass": fraction >= 0.90, "no_near_copy_pass": float(generated_nn.min()) >= floor,
        })
        all_generated_nn.append(generated_nn)
        all_heldout_nn.append(heldout_nn)

    delta = (generated_norm - null_norm).abs().mean(dim=1)
    lesion = condition[:, 1] > 0.5
    support = condition[:, 2] > 0.25
    response_ratios: List[float] = []
    for index in range(56):
        inside = float(delta[index][lesion[index]].mean()) if lesion[index].any() else math.nan
        outside_mask = support[index] & ~lesion[index]
        outside = float(delta[index][outside_mask].mean()) if outside_mask.any() else math.nan
        if math.isfinite(inside) and math.isfinite(outside):
            response_ratios.append(inside / max(outside, 1e-8))
    response = torch.tensor(response_ratios)

    autoencoder = load_autoencoder(args.autoencoder_checkpoint, device)
    parent_norm = parent["normalization"]["parent"]
    parent_mean = torch.tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    support_rows: List[Dict[str, Any]] = []
    true_mae_values: List[float] = []
    generated_mae_values: List[float] = []
    shifted_mae_values: List[float] = []
    dice_values: List[float] = []
    representative: List[int] = []
    for fold in range(CROSSFIT_FOLDS):
        positions = [index for index, row in enumerate(rows) if int(row["oof_fold"]) == fold]
        representative.extend([positions[0], positions[-1]])
    representative_set = set(representative)
    decoded_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for output_index, source_index in enumerate(train_indices):
        true_parent = upsample_blocks(low[source_index:source_index + 1])
        oof_parent = upsample_blocks(generated[output_index:output_index + 1])
        true_decoded = decode_parent_normalized(autoencoder, true_parent, parent_mean, parent_std, device)
        oof_decoded = decode_parent_normalized(autoencoder, oof_parent, parent_mean, parent_std, device)
        true_support, _ = build_anatomical_support(true_decoded, np.zeros_like(true_decoded))
        oof_support, stats = build_anatomical_support(oof_decoded, np.zeros_like(oof_decoded))
        true16 = make_anatomy_conditions(np.zeros_like(true_support), true_support, 16)[2]
        oof16 = make_anatomy_conditions(np.zeros_like(oof_support), oof_support, 16)[2]
        own = condition[output_index, 2]
        shifted = condition[(output_index + 1) % 56, 2]
        true_mae = float((true16 - own).abs().mean())
        generated_mae = float((oof16 - own).abs().mean())
        shifted_mae = float((oof16 - shifted).abs().mean())
        dice = soft_dice(oof16, own)
        true_mae_values.append(true_mae); generated_mae_values.append(generated_mae); shifted_mae_values.append(shifted_mae); dice_values.append(dice)
        support_rows.append({
            "subject_id": expected_subjects[output_index], "oof_fold": int(rows[output_index]["oof_fold"]),
            "derived_support_fraction": stats["support_fraction"], "true_low_support_mae": true_mae,
            "oof_support_mae_to_own_condition": generated_mae, "oof_support_mae_to_shifted_condition": shifted_mae,
            "oof_support_soft_dice": dice, "random_image_to_real_target_mae_computed": False,
        })
        if output_index in representative_set:
            decoded_cache[output_index] = (true_decoded, oof_decoded)

    montage_rows = [
        (expected_subjects[index], condition[index], spatial_center(condition[index]), decoded_cache[index][0], decoded_cache[index][1])
        for index in representative
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    montage_paths = {name: args.output_dir / ("stage1_oof_%s.png" % name) for name in ("sagittal", "coronal", "axial")}
    for axis, name in enumerate(("sagittal", "coronal", "axial")):
        write_oof_montage(montage_paths[name], montage_rows, axis)
    write_csv(args.output_dir / "oof_fold_metrics.csv", fold_metrics)
    write_csv(args.output_dir / "oof_decoded_support_metrics.csv", support_rows)

    generated_mean = generated_norm.mean(dim=(0, 2, 3, 4))
    generated_std = generated_norm.std(dim=(0, 2, 3, 4), unbiased=False)
    support_limit = max(0.20, 1.5 * max(true_mae_values))
    checks = {
        "all_tensors_finite": all(torch.isfinite(value).all().item() for value in tensors),
        "exact_56_train_coverage_once": len(set(expected_subjects)) == 56 and len(rows) == 56,
        "fold_counts_frozen": [sum(int(row["oof_fold"]) == fold for row in rows) for fold in range(5)] == CROSSFIT_FOLD_COUNTS,
        "zero_subject_leakage": leakage_ok,
        "all_fold_manifold_fraction_at_least_0p90": all(row["manifold_pass"] for row in fold_metrics),
        "no_exact_or_near_fit_copy": all(row["no_near_copy_pass"] for row in fold_metrics),
        "all_oof_samples_unique": int(torch.unique(generated.reshape(56, -1), dim=0).shape[0]) == 56,
        "normalized_channel_means_plausible": bool((generated_mean.abs() <= 1.0).all()),
        "normalized_channel_stds_plausible": bool(((generated_std >= 0.25) & (generated_std <= 2.0)).all()),
        "lesion_condition_response_localized": len(response) > 0 and float(response.median()) >= 1.05,
        "lesion_condition_response_majority": len(response) > 0 and float((response > 1.0).float().mean()) >= 0.60,
        "decoded_support_error_calibrated": float(np.median(generated_mae_values)) <= support_limit,
        "decoded_support_matches_own_better_than_shifted": float(np.mean(generated_mae_values)) < float(np.mean(shifted_mae_values)),
        "official_validation_unused": True, "test_unused": True, "paired_target_error_forbidden": True,
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = "NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL"
    response_median = float(response.median()) if len(response) else math.nan
    response_fraction = float((response > 1.0).float().mean()) if len(response) else math.nan
    summary = {
        "status": status, "flags": flags, "checks": checks,
        "stage": CROSSFIT_STAGE, "oof_payload": str(args.oof_payload).replace("\\", "/"),
        "oof_payload_sha256": sha256_file(args.oof_payload), "promotion_sha256": sha256_file(args.promotion),
        "phase_a_hashes": phase_hashes, "fold_metrics": fold_metrics,
        "generated_normalized_channel_mean": generated_mean.tolist(),
        "generated_normalized_channel_std": generated_std.tolist(),
        "condition_response": {"ratio_median": response_median, "fraction_gt_1": response_fraction, "valid_cases": len(response)},
        "decoded_support": {
            "true_low_mae_max": max(true_mae_values), "registered_mae_limit": support_limit,
            "oof_mae_median": float(np.median(generated_mae_values)), "oof_soft_dice_median": float(np.median(dice_values)),
            "oof_mae_mean": float(np.mean(generated_mae_values)), "shifted_mae_mean": float(np.mean(shifted_mae_values)),
        },
        "montage_subjects": [expected_subjects[index] for index in representative],
        "montage_sha256": {name: sha256_file(path) for name, path in montage_paths.items()},
        "implementation_hashes": {"audit_oof_sha256": sha256_file(Path(__file__).resolve())},
        "official_validation_used": False, "test_used": False,
        "random_generated_to_real_paired_error_computed": False,
        "next_gate": "Human review of all five folds in three views is required before Stage 2 authorization.",
    }
    write_json(args.output_dir / "stage1_oof_audit_summary.json", summary)
    (args.output_dir / "OOF_AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] %s" % (status, args.output_dir), flush=True)


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
    p = argparse.ArgumentParser(description="Audit 56 Stage 1 train-only OOF lows.")
    p.add_argument("--oof-payload", type=Path, default=root / "oof/step16c_stage1_crossfit_v1/stage1_train_oof_low.pt")
    p.add_argument("--output-dir", type=Path, default=root / "evaluation/step16c_stage1_crossfit_oof_gate")
    p.add_argument("--promotion", type=Path, default=root / "evaluation/STAGE1_TWO_SEED_PROMOTION.json")
    p.add_argument("--gate-a", type=Path, default=root / "evaluation/step16c_stage1_low16_seed20260724_val_gate/STAGE1_VISUAL_GATE.json")
    p.add_argument("--gate-b", type=Path, default=root / "evaluation/step16c_stage1_low16_seed20260725_val_gate/STAGE1_VISUAL_GATE.json")
    p.add_argument("--dataset", type=Path, default=root / "dataset/step16c_multiscale_latents.pt")
    p.add_argument("--numeric-audit", type=Path, default=root / "audit/dataset_contract/audit_summary.json")
    p.add_argument("--support-gate", type=Path, default=root / "audit/dataset_contract/SUPPORT_VISUAL_GATE.json")
    p.add_argument("--support-montage", type=Path, default=root / "audit/dataset_contract/anatomical_support_train_only_montage.png")
    p.add_argument("--scale-summary", type=Path, default=root / "audit/decomposition_scale/scale_audit_summary.json")
    p.add_argument("--scale-metrics", type=Path, default=root / "audit/decomposition_scale/scale_audit_metrics.csv")
    p.add_argument("--scale-montage-sagittal", type=Path, default=root / "audit/decomposition_scale/scale_audit_sagittal.png")
    p.add_argument("--scale-montage-coronal", type=Path, default=root / "audit/decomposition_scale/scale_audit_coronal.png")
    p.add_argument("--scale-montage-axial", type=Path, default=root / "audit/decomposition_scale/scale_audit_axial.png")
    p.add_argument("--scale-gate", type=Path, default=root / "audit/decomposition_scale/SCALE_VISUAL_GATE.json")
    p.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    p.add_argument("--autoencoder-implementation", type=Path, default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py")
    p.add_argument("--latent-path", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


if __name__ == "__main__":
    audit(parser().parse_args())
