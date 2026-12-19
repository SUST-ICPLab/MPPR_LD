#!/usr/bin/env python3
"""Select a global Step19E residual gain using train-only Mid32 OOF samples."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
STEP_ROOT = HERE.parent
ULTRA_ROOT = STEP_ROOT.parent
STEP19E_ROOT = ULTRA_ROOT / "19e_decoded_edge_guided_refiner"
STEP19C_ROOT = ULTRA_ROOT / "19c_three_scale_anatomy_generation"
for path in (
    STEP19E_ROOT / "scripts",
    ULTRA_ROOT / "19d_deterministic_paired_high_frequency_refiner/scripts",
    STEP19C_ROOT / "scripts",
    ULTRA_ROOT / "19b_external_anatomy_generation/scripts",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from sample_edge_validation import load_json, verify_checkpoint  # noqa: E402
from refiner_common import (  # noqa: E402
    build_model,
    high64_scale,
    low32_normalization,
    project_q2,
    repo_path,
)
from audit_oracle_validation import add_row, decoded_metrics, summarize  # noqa: E402
from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder  # noqa: E402
from audit_stage2_validation import stage2_condition_panel, stage2_spatial_center  # noqa: E402
from audit_mid32_validation import compose_montage  # noqa: E402
from common import (  # noqa: E402
    downsample_blocks,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
    write_csv,
    write_json,
)


CANDIDATE_GAINS = (0.70, 0.80, 0.90, 1.00)
STATUS_PASS = "CALIBRATION_PASS_READY_FOR_FROZEN_VALIDATION"
STATUS_FAIL = "CALIBRATION_FAIL_RETAIN_STEP16C"


def gain_key(gain: float) -> str:
    return "gain_%.2f" % gain


def verify_train_only_inputs(args: argparse.Namespace) -> dict:
    build = load_json(args.build_summary)
    audit = load_json(args.dataset_audit)
    diagnosis = load_json(args.diagnosis_gate)
    baseline_gate = load_json(args.baseline_gate)
    dataset_hash = sha256_file(args.dataset)
    if build.get("status") != "BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT" or build.get("output_sha256") != dataset_hash:
        raise RuntimeError("Step19C dataset build receipt changed")
    if audit.get("status") != "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" or audit.get("flags") != []:
        raise RuntimeError("Step19C dataset audit changed")
    if audit.get("dataset_sha256") != dataset_hash or audit.get("test_used") is not False:
        raise RuntimeError("Step19C dataset audit is stale or used test")
    if diagnosis.get("status") != "FAIL_HIGH64_STOCHASTIC_STAGE" or diagnosis.get("test_used") is not False:
        raise RuntimeError("Step19C High64 failure diagnosis changed")
    required_baseline = {
        "status": "PASS",
        "training_seed": 20260727,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(baseline_gate.get(key) != value for key, value in required_baseline.items()):
        raise RuntimeError("Frozen Step16C provenance gate changed")
    payload = torch_load_compatible(args.dataset, "cpu")
    isolation = payload.get("test_isolation") or {}
    if isolation.get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("Step19F requires physical test exclusion")
    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    if len(train_indices) != 56:
        raise RuntimeError("Step19F requires exactly 56 train subjects")
    evidence_hashes = {
        "dataset_sha256": dataset_hash,
        "build_summary_sha256": sha256_file(args.build_summary),
        "dataset_audit_sha256": sha256_file(args.dataset_audit),
        "high64_failure_diagnosis_sha256": sha256_file(args.diagnosis_gate),
        "step16c_baseline_gate_sha256": sha256_file(args.baseline_gate),
        "step16c_baseline_sample_sha256": str(baseline_gate.get("sample_payload_sha256")),
    }
    return {"payload": payload, "train_indices": train_indices, "evidence_hashes": evidence_hashes}


def verify_authorization(args: argparse.Namespace) -> None:
    full_gate = load_json(args.full_chain_gate)
    required_full = {
        "gate": "step19e_generated_low32_full_chain_non_degradation",
        "status": "FAIL",
        "manual_decision": True,
        "generated_full_chain_promoted": False,
        "step16c_production_floor_retained": True,
        "train_only_oof_gain_calibration_authorized": True,
        "validation_tuning_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
        "next_stage_authorized": "step19f_train_only_oof_high_frequency_gain_calibration",
    }
    if any(full_gate.get(key) != value for key, value in required_full.items()):
        raise RuntimeError("Step19E full-chain FAIL gate does not authorize Step19F")
    edge_gate = load_json(args.edge_gate)
    if edge_gate.get("status") != "PASS" or edge_gate.get("oracle_high64_refiner_promoted") is not True:
        raise RuntimeError("Frozen Step19E oracle gate changed")
    if edge_gate.get("test_used") is not False:
        raise RuntimeError("Frozen Step19E oracle gate used test data")


def verify_oof(args: argparse.Namespace, payload: dict):
    summary = load_json(args.oof_summary)
    gate = load_json(args.oof_gate)
    oof_hash = sha256_file(args.oof_payload)
    if summary.get("status") != "MID32_OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT":
        raise RuntimeError("Mid32 OOF export status changed")
    if summary.get("payload_sha256") != oof_hash or summary.get("subject_count") != 56:
        raise RuntimeError("Mid32 OOF export receipt changed")
    required_gate = {
        "gate": "step19c_mid32_crossfit_oof_visual",
        "status": "PASS",
        "manual_decision": True,
        "oof_payload_sha256": oof_hash,
        "official_validation_used": False,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(gate.get(key) != value for key, value in required_gate.items()):
        raise RuntimeError("Mid32 OOF PASS gate changed")
    oof = torch_load_compatible(args.oof_payload, "cpu")
    required_oof = {
        "status": "MID32_OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT",
        "official_validation_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(oof.get(key) != value for key, value in required_oof.items()):
        raise RuntimeError("Mid32 OOF payload contract changed")
    low32 = oof.get("generated_low32")
    metadata = oof.get("metadata", [])
    if tuple(low32.shape) != (56, 2, 32, 32, 32) or len(metadata) != 56:
        raise RuntimeError("Mid32 OOF shape/count changed")
    source_indices = [int(row["source_index"]) for row in metadata]
    subjects = [str(row["subject_id"]) for row in metadata]
    if len(set(source_indices)) != 56 or len(set(subjects)) != 56:
        raise RuntimeError("Mid32 OOF identities are not unique")
    for position, source_index in enumerate(source_indices):
        row = payload["metadata"][source_index]
        if row.get("split") != "train" or str(row["subject_id"]) != subjects[position]:
            raise RuntimeError("Mid32 OOF calibration left the train split")
    if not torch.isfinite(low32).all():
        raise RuntimeError("Mid32 OOF generated-low32 contains NaN/Inf")
    return low32.float().contiguous(), source_indices, subjects


@torch.inference_mode()
def calibrate(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Step19F calibration output is non-empty: %s" % args.output_dir)
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    verify_authorization(args)
    verified = verify_train_only_inputs(args)
    checkpoint, _, contract = verify_checkpoint(args, verified["evidence_hashes"])
    payload = verified["payload"]
    generated_low32, source_indices, subjects = verify_oof(args, payload)
    condition64 = payload["conditions_64"][source_indices].float().contiguous()
    true_low32 = payload["low32_targets"][source_indices].float().contiguous()
    true_high64 = payload["high_residual64_targets"][source_indices].float().contiguous()
    if tuple(condition64.shape) != (56, 3, 64, 64, 64):
        raise RuntimeError("Step19F train condition shape changed")

    device = torch.device(args.device)
    mean, std = low32_normalization(payload, device)
    residual_scale = high64_scale(payload, device)
    model = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    print("[step19f] predicting Step19E residuals for 56 train-only OOF subjects", flush=True)
    predicted_batches = []
    for start in range(0, 56, args.batch_size):
        stop = min(start + args.batch_size, 56)
        prediction = model(
            (generated_low32[start:stop].to(device) - mean) / std,
            condition64[start:stop].to(device),
        )
        predicted_batches.append((project_q2(prediction) * residual_scale).cpu())
    predicted = torch.cat(predicted_batches).contiguous()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if tuple(predicted.shape) != (56, 2, 64, 64, 64) or not torch.isfinite(predicted).all():
        raise RuntimeError("Step19F predicted residual shape/finite check failed")
    q2_max = float(F.avg_pool3d(predicted, 2, 2).abs().max())
    preservation_max = max(
        float((downsample_blocks(upsample_blocks(generated_low32, 2) + gain * predicted, 2) - generated_low32).abs().max())
        for gain in CANDIDATE_GAINS
    )

    parent = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent["channel_std"], device=device).view(1, 2, 1, 1, 1)
    autoencoder = load_autoencoder(args.autoencoder, device)
    rows = []
    effects = []
    panel_positions = set(int(value) for value in np.linspace(0, 55, 12).round())
    panel_cache = {}
    print("[step19f] decoding real, low32, and four frozen gain candidates", flush=True)
    for position, subject in enumerate(subjects):
        if position % 4 == 0 or position == 55:
            print("[step19f] decoded subjects %d/56" % position, flush=True)
        real_parent = upsample_blocks(true_low32[position:position + 1], 2) + true_high64[position:position + 1]
        generated_parent = upsample_blocks(generated_low32[position:position + 1], 2)
        real_volume = decode_parent_normalized(autoencoder, real_parent, parent_mean, parent_std, device)
        low_volume = decode_parent_normalized(autoencoder, generated_parent, parent_mean, parent_std, device)
        add_row(rows, subject, "real_ae", real_volume, condition64[position])
        add_row(rows, subject, "generated_low32_only", low_volume, condition64[position], variant="oof")
        low_row = rows[-1]
        real_metrics = decoded_metrics(real_volume, condition64[position])
        candidate_cache = {}
        for gain in CANDIDATE_GAINS:
            candidate_volume = decode_parent_normalized(
                autoencoder,
                generated_parent + gain * predicted[position:position + 1],
                parent_mean,
                parent_std,
                device,
            )
            key = gain_key(gain)
            add_row(rows, subject, key, candidate_volume, condition64[position], variant="oof")
            candidate_row = rows[-1]
            real_gradient = float(real_metrics["gradient_energy"])
            low_distance = abs(float(low_row["gradient_energy"]) - real_gradient)
            candidate_distance = abs(float(candidate_row["gradient_energy"]) - real_gradient)
            effects.append({
                "subject_id": subject,
                "gain": gain,
                "group": key,
                "real_gradient_energy": real_gradient,
                "low32_gradient_energy": float(low_row["gradient_energy"]),
                "candidate_gradient_energy": float(candidate_row["gradient_energy"]),
                "low32_gradient_distance_to_real": low_distance,
                "candidate_gradient_distance_to_real": candidate_distance,
                "gradient_distance_improved": int(candidate_distance < low_distance),
                "support_mae_change": float(candidate_row["support_mae"]) - float(low_row["support_mae"]),
                "support_dice_change": float(candidate_row["support_soft_dice"]) - float(low_row["support_soft_dice"]),
            })
            if position in panel_positions:
                candidate_cache[key] = candidate_volume.astype(np.float16)
        if position in panel_positions:
            panel_cache[position] = {
                "real_ae": real_volume.astype(np.float16),
                "generated_low32_only": low_volume.astype(np.float16),
                **candidate_cache,
            }
    del autoencoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[step19f] computing train-only eligibility and selection", flush=True)
    groups = summarize(rows)
    real_gradient = groups["real_ae"]["gradient_energy_median"]
    low_gradient = groups["generated_low32_only"]["gradient_energy_median"]
    eligibility = {}
    for gain in CANDIDATE_GAINS:
        key = gain_key(gain)
        selected_effects = [row for row in effects if row["group"] == key]
        improvement_fraction = float(np.mean([row["gradient_distance_improved"] for row in selected_effects]))
        checks = {
            "gradient_distance_to_real_better_than_low32_only": abs(groups[key]["gradient_energy_median"] - real_gradient) < abs(low_gradient - real_gradient),
            "gradient_improves_at_least_75_percent_samples": improvement_fraction >= 0.75,
            "gradient_does_not_overshoot_real_by_10_percent": groups[key]["gradient_energy_median"] <= real_gradient * 1.10,
            "support_mae_within_0p005_of_low32_only": groups[key]["support_mae_median"] <= groups["generated_low32_only"]["support_mae_median"] + 0.005,
            "support_dice_within_0p005_of_low32_only": groups[key]["support_soft_dice_median"] >= groups["generated_low32_only"]["support_soft_dice_median"] - 0.005,
        }
        eligibility[key] = {
            "gain": gain,
            "eligible": all(checks.values()),
            "checks": checks,
            "gradient_distance_improved_fraction": improvement_fraction,
            "gradient_distance_to_real": abs(groups[key]["gradient_energy_median"] - real_gradient),
            "support_mae_change_median": float(np.median([row["support_mae_change"] for row in selected_effects])),
            "support_dice_change_median": float(np.median([row["support_dice_change"] for row in selected_effects])),
        }
    eligible = [value for value in eligibility.values() if value["eligible"]]
    selected = min(eligible, key=lambda value: (value["gradient_distance_to_real"], -value["gain"])) if eligible else None
    status = STATUS_PASS if selected is not None else STATUS_FAIL
    selected_gain = None if selected is None else float(selected["gain"])

    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "step19f_oof_gain_metrics.csv", rows)
    write_csv(args.output_dir / "step19f_oof_gain_effects.csv", effects)
    montage_hashes = {}
    for axis, view in enumerate(("sagittal", "coronal", "axial")):
        montage_rows = []
        for position in sorted(panel_cache):
            center = stage2_spatial_center(condition64[position])
            panels = [stage2_condition_panel(condition64[position], axis, center[axis], "%s condition" % subjects[position])]
            panels.append(gray_panel(panel_cache[position]["real_ae"], axis, center[axis], "real-AE"))
            panels.append(gray_panel(panel_cache[position]["generated_low32_only"], axis, center[axis], "OOF-low32"))
            for gain in CANDIDATE_GAINS:
                key = gain_key(gain)
                panels.append(gray_panel(panel_cache[position][key], axis, center[axis], key.replace("gain_", "gain=")))
            montage_rows.append(panels)
        path = args.output_dir / ("step19f_oof_gain_%s.png" % view)
        compose_montage(path, montage_rows)
        montage_hashes[view] = sha256_file(path)

    summary = {
        "status": status,
        "candidate_gains": list(CANDIDATE_GAINS),
        "selection_rule": "Among train-only OOF candidates satisfying all frozen support/gradient checks, minimize median decoded gradient distance to real-AE; ties choose the larger gain.",
        "selected_gain": selected_gain,
        "eligibility": eligibility,
        "groups": groups,
        "q2_constraint_max_abs": q2_max,
        "generated_low32_preservation_max_abs": preservation_max,
        "subject_count": 56,
        "split": "train_only_crossfit_oof",
        "oof_payload_sha256": sha256_file(args.oof_payload),
        "oof_gate_sha256": sha256_file(args.oof_gate),
        "step19e_checkpoint_sha256": sha256_file(args.checkpoint),
        "step19e_full_chain_fail_gate_sha256": sha256_file(args.full_chain_gate),
        "montage_sha256": montage_hashes,
        "official_validation_used": False,
        "validation_tuning_authorized": False,
        "quality_claim_authorized": False,
        "frozen_validation_authorized": selected is not None,
        "next_step": "apply_selected_gain_once_to_frozen_validation" if selected is not None else "retain_step16c_and_redesign_mid32",
        "test_access_authorized": False,
        "test_used": False,
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    write_json(args.output_dir / "step19f_oof_gain_calibration_summary.json", summary)
    if selected is not None:
        write_json(args.output_dir / "SELECTED_GAIN.json", {
            "status": STATUS_PASS,
            "selected_gain": selected_gain,
            "selection_summary": repo_path(args.output_dir / "step19f_oof_gain_calibration_summary.json"),
            "selection_summary_sha256": sha256_file(args.output_dir / "step19f_oof_gain_calibration_summary.json"),
            "candidate_gains": list(CANDIDATE_GAINS),
            "split": "train_only_crossfit_oof",
            "official_validation_used": False,
            "validation_tuning_authorized": False,
            "test_access_authorized": False,
            "test_used": False,
        })
    print("[%s] selected_gain=%r" % (status, selected_gain), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP19C_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP19C_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP19C_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--diagnosis-gate", type=Path, default=STEP19C_ROOT / "evaluation/step19c_high64_oracle_diagnostic/HIGH64_ORACLE_VISUAL_DIAGNOSIS.json")
    result.add_argument("--baseline-gate", type=Path, default=ULTRA_ROOT / "16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json")
    result.add_argument("--step19d-gate", type=Path, required=True)
    result.add_argument("--autoencoder", type=Path, default=ULTRA_ROOT / "19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--run-contract", type=Path, required=True)
    result.add_argument("--training-summary", type=Path, required=True)
    result.add_argument("--edge-gate", type=Path, required=True)
    result.add_argument("--full-chain-gate", type=Path, required=True)
    result.add_argument("--oof-payload", type=Path, default=STEP19C_ROOT / "oof/step19c_mid32_crossfit_v1/mid32_train_oof_low32.pt")
    result.add_argument("--oof-summary", type=Path, default=STEP19C_ROOT / "oof/step19c_mid32_crossfit_v1/oof_export_summary.json")
    result.add_argument("--oof-gate", type=Path, default=STEP19C_ROOT / "evaluation/step19c_mid32_crossfit_oof_gate/MID32_OOF_VISUAL_GATE.json")
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    calibrate(parser().parse_args())
