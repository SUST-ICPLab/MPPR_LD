#!/usr/bin/env python3
"""Decode and compare oracle-low32 and generated-low32 High64 validation paths."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from audit_high64_full_validation import verify_samples as verify_full_samples
from audit_mid32_validation import compose_montage
from mid32_formal_inputs import step19b_paths
from sample_high64_full_validation import HIGH64_SAMPLE_SEEDS, HIGH64_SEEDS
from sample_high64_oracle_validation import STATUS as ORACLE_STATUS
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder, soft_dice  # noqa: E402
from audit_stage2_validation import gradient_energy, stage2_condition_panel, stage2_spatial_center  # noqa: E402
from common import (  # noqa: E402
    build_anatomical_support,
    make_anatomy_conditions,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
    write_csv,
    write_json,
)


STATUS = "HIGH64_ORACLE_COMPARISON_READY_FOR_VISUAL_DIAGNOSIS"


def median(values: List[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def verify_oracle(args: argparse.Namespace, payload, val_indices, subjects):
    summary = load_json(args.oracle_sampling_summary)
    visual_gate = load_json(args.full_visual_gate)
    if summary.get("status") != ORACLE_STATUS or summary.get("sample_payload_sha256") != sha256_file(args.oracle_sample_payload):
        raise RuntimeError("Oracle sample receipt is stale.")
    if summary.get("test_used") is not False or visual_gate.get("status") != "FAIL":
        raise RuntimeError("Oracle diagnosis lacks the visual FAIL/test boundary.")
    if summary.get("full_visual_gate_sha256") != sha256_file(args.full_visual_gate):
        raise RuntimeError("Oracle samples are not bound to the current visual FAIL gate.")
    oracle = torch_load_compatible(args.oracle_sample_payload, "cpu")
    required = {
        "status": ORACLE_STATUS,
        "diagnostic": "true_low32_to_high64_to_mri",
        "high64_training_seeds": list(HIGH64_SEEDS),
        "high64_sample_seeds": list(HIGH64_SAMPLE_SEEDS),
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
    }
    if any(oracle.get(key) != value for key, value in required.items()):
        raise RuntimeError("Oracle sample contract changed.")
    if oracle.get("implementation_sha256") != sha256_file(Path(__file__).with_name("sample_high64_oracle_validation.py")):
        raise RuntimeError("Oracle sampler changed after generation.")
    true_low32 = oracle.get("true_low32")
    high = oracle.get("oracle_high_residual64")
    condition = oracle.get("conditions_64")
    if tuple(true_low32.shape) != (10, 2, 32, 32, 32) or tuple(high.shape) != (10, 2, 2, 2, 64, 64, 64):
        raise RuntimeError("Oracle tensor shapes changed.")
    if tuple(condition.shape) != (10, 3, 64, 64, 64):
        raise RuntimeError("Oracle condition shape changed.")
    if not torch.isfinite(true_low32).all() or not torch.isfinite(high).all() or not torch.isfinite(condition).all():
        raise RuntimeError("Oracle tensors contain NaN/Inf.")
    expected_true = payload["low32_targets"][val_indices].float()
    if not torch.equal(true_low32.float(), expected_true):
        raise RuntimeError("Oracle low32 is not the exact frozen validation true-low32.")
    if [str(row.get("subject_id")) for row in oracle.get("metadata", [])] != subjects:
        raise RuntimeError("Oracle subjects differ from the frozen validation split.")
    return oracle, true_low32.float(), high.float(), condition.float()


def decoded_metrics(decoded: np.ndarray, condition64: torch.Tensor) -> Dict[str, float]:
    support, stats = build_anatomical_support(decoded, np.zeros_like(decoded))
    derived = make_anatomy_conditions(np.zeros_like(support), support, 64)[2]
    return {
        "gradient_energy": gradient_energy(decoded),
        "support_fraction": float(stats["support_fraction"]),
        "support_mae": float((derived - condition64[2]).abs().mean()),
        "support_soft_dice": soft_dice(derived, condition64[2]),
    }


def add_row(rows, subject, path_kind, decoded, condition, seed=None, replicate=None):
    values = decoded_metrics(decoded, condition)
    row = {
        "subject_id": subject,
        "path_kind": path_kind,
        "high64_training_seed": "" if seed is None else seed,
        "replicate": "" if replicate is None else replicate,
        **values,
        "random_image_to_real_target_error_computed": False,
    }
    rows.append(row)
    return values


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    result = {}
    for kind in sorted({str(row["path_kind"]) for row in rows}):
        selected = [row for row in rows if row["path_kind"] == kind]
        result[kind] = {
            "count": len(selected),
            "gradient_energy_median": median([float(row["gradient_energy"]) for row in selected]),
            "support_mae_median": median([float(row["support_mae"]) for row in selected]),
            "support_soft_dice_median": median([float(row["support_soft_dice"]) for row in selected]),
        }
    return result


@torch.inference_mode()
def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Oracle comparison output directory is non-empty: %s" % args.output_dir)
    numeric = load_json(args.full_audit_summary)
    visual_gate = load_json(args.full_visual_gate)
    if numeric.get("status") != "NUMERIC_PASS_REQUIRES_HIGH64_FULL_VISUAL_REVIEW" or numeric.get("flags") != []:
        raise RuntimeError("Full-chain numeric audit is not PASS.")
    if visual_gate.get("status") != "FAIL" or visual_gate.get("oracle_diagnostic_authorized") is not True:
        raise RuntimeError("Oracle comparison requires the explicit full-chain visual FAIL gate.")
    if visual_gate.get("test_used") is not False or numeric.get("test_used") is not False:
        raise RuntimeError("Oracle comparison cannot use test data.")

    payload = torch_load_compatible(args.dataset, "cpu")
    full_samples, full_tensors, val_indices, subjects = verify_full_samples(args, payload)
    oracle, true_low32, oracle_high, oracle_condition = verify_oracle(args, payload, val_indices, subjects)
    generated_low32 = full_tensors["generated_low32"]
    full_high = full_tensors["generated_high_residual64"]
    condition64 = full_tensors["conditions_64"]
    if not torch.equal(oracle_condition, condition64):
        raise RuntimeError("Oracle and full-chain conditions differ.")
    if oracle.get("full_chain_sample_payload_sha256") != sha256_file(args.sample_payload):
        raise RuntimeError("Oracle samples do not bind the current full-chain samples.")

    device = torch.device(args.device)
    autoencoder_path = step19b_paths()["autoencoder_checkpoint"]
    autoencoder = load_autoencoder(autoencoder_path, device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    rows: List[Dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    oracle_dir = args.output_dir / "per_subject_oracle"
    chain_dir = args.output_dir / "per_subject_full_chain"
    oracle_dir.mkdir(); chain_dir.mkdir()

    for subject_index, source_index in enumerate(val_indices):
        subject = subjects[subject_index]
        true_parent = upsample_blocks(true_low32[subject_index:subject_index + 1], 2) + payload["high_residual64_targets"][source_index:source_index + 1].float()
        real_decoded = decode_parent_normalized(autoencoder, true_parent, parent_mean, parent_std, device)
        true_low_decoded = decode_parent_normalized(autoencoder, upsample_blocks(true_low32[subject_index:subject_index + 1], 2), parent_mean, parent_std, device)
        add_row(rows, subject, "real_ae", real_decoded, condition64[subject_index])
        add_row(rows, subject, "true_low32_only", true_low_decoded, condition64[subject_index])

        oracle_decoded = {}
        generated_low_decoded = {}
        full_decoded = {}
        for replicate in range(2):
            generated_parent = upsample_blocks(generated_low32[subject_index, replicate:replicate + 1], 2)
            generated_low_decoded[replicate] = decode_parent_normalized(autoencoder, generated_parent, parent_mean, parent_std, device)
            add_row(rows, subject, "generated_low32_only", generated_low_decoded[replicate], condition64[subject_index], replicate=replicate)
            for model_index, seed in enumerate(HIGH64_SEEDS):
                oracle_parent = upsample_blocks(true_low32[subject_index:subject_index + 1], 2) + oracle_high[subject_index, model_index, replicate:replicate + 1]
                oracle_decoded[(model_index, replicate)] = decode_parent_normalized(autoencoder, oracle_parent, parent_mean, parent_std, device)
                add_row(rows, subject, "oracle_true_low32_plus_high64", oracle_decoded[(model_index, replicate)], condition64[subject_index], seed, replicate)
                full_parent = generated_parent + full_high[subject_index, model_index, replicate:replicate + 1]
                full_decoded[(model_index, replicate)] = decode_parent_normalized(autoencoder, full_parent, parent_mean, parent_std, device)
                add_row(rows, subject, "generated_low32_plus_high64", full_decoded[(model_index, replicate)], condition64[subject_index], seed, replicate)

        center = stage2_spatial_center(condition64[subject_index])
        oracle_volumes = [
            real_decoded,
            true_low_decoded,
            oracle_decoded[(0, 0)],
            oracle_decoded[(1, 0)],
            oracle_decoded[(0, 1)],
            oracle_decoded[(1, 1)],
        ]
        oracle_labels = ["real-AE", "true-low32-only", "oracle36-n0", "oracle37-n0", "oracle36-n1", "oracle37-n1"]
        chain_volumes = [
            real_decoded,
            generated_low_decoded[0],
            full_decoded[(0, 0)],
            full_decoded[(1, 0)],
            generated_low_decoded[1],
            full_decoded[(0, 1)],
            full_decoded[(1, 1)],
        ]
        chain_labels = ["real-AE", "gen-low32-r0", "full36-r0", "full37-r0", "gen-low32-r2", "full36-r2", "full37-r2"]
        for axis, view in enumerate(("sagittal", "coronal", "axial")):
            condition_panel = stage2_condition_panel(condition64[subject_index], axis, center[axis], "%s condition" % subject)
            oracle_panels = [condition_panel] + [gray_panel(volume, axis, center[axis], label) for volume, label in zip(oracle_volumes, oracle_labels)]
            chain_panels = [condition_panel] + [gray_panel(volume, axis, center[axis], label) for volume, label in zip(chain_volumes, chain_labels)]
            compose_montage(oracle_dir / ("subject_%s_%s.png" % (subject, view)), [oracle_panels])
            compose_montage(chain_dir / ("subject_%s_%s.png" % (subject, view)), [chain_panels])

    groups = summarize(rows)
    oracle_gradient_gain = groups["oracle_true_low32_plus_high64"]["gradient_energy_median"] - groups["true_low32_only"]["gradient_energy_median"]
    full_gradient_gain = groups["generated_low32_plus_high64"]["gradient_energy_median"] - groups["generated_low32_only"]["gradient_energy_median"]
    oracle_dice_change = groups["oracle_true_low32_plus_high64"]["support_soft_dice_median"] - groups["true_low32_only"]["support_soft_dice_median"]
    full_dice_change = groups["generated_low32_plus_high64"]["support_soft_dice_median"] - groups["generated_low32_only"]["support_soft_dice_median"]
    write_csv(args.output_dir / "oracle_comparison_metrics.csv", rows)
    write_json(args.output_dir / "oracle_comparison_summary.json", {
        "status": STATUS,
        "split": "validation_only",
        "subjects": subjects,
        "groups": groups,
        "high64_effect": {
            "oracle_gradient_gain_median": oracle_gradient_gain,
            "full_chain_gradient_gain_median": full_gradient_gain,
            "oracle_support_dice_change_median": oracle_dice_change,
            "full_chain_support_dice_change_median": full_dice_change,
        },
        "oracle_sample_payload": repo_path(args.oracle_sample_payload),
        "oracle_sample_payload_sha256": sha256_file(args.oracle_sample_payload),
        "full_chain_sample_payload": repo_path(args.sample_payload),
        "full_chain_sample_payload_sha256": sha256_file(args.sample_payload),
        "full_visual_gate": repo_path(args.full_visual_gate),
        "full_visual_gate_sha256": sha256_file(args.full_visual_gate),
        "autoencoder_checkpoint": repo_path(autoencoder_path),
        "autoencoder_checkpoint_sha256": sha256_file(autoencoder_path),
        "comparison_panels_per_subject": 6,
        "random_generated_to_real_paired_error_computed": False,
        "quality_claim_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
        "interpretation_rule": "If oracle true-low32 plus High64 is visually coherent but the full chain is not, Mid32 is the primary bottleneck. If oracle output is also incoherent, High64 itself fails.",
        "next_gate": "Human review of all oracle and full-chain per-subject panels in all three views.",
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    })
    print("[%s] panels=%s" % (STATUS, args.output_dir), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--sample-payload", type=Path, default=STEP_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0/high64_full_validation_samples.pt")
    result.add_argument("--sampling-summary", type=Path, default=STEP_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0/sampling_summary.json")
    result.add_argument("--oracle-sample-payload", type=Path, default=STEP_ROOT / "samples/step19c_high64_oracle_true_low32_ddim100_g1p0/high64_oracle_true_low32_samples.pt")
    result.add_argument("--oracle-sampling-summary", type=Path, default=STEP_ROOT / "samples/step19c_high64_oracle_true_low32_ddim100_g1p0/sampling_summary.json")
    result.add_argument("--full-audit-summary", type=Path, default=STEP_ROOT / "evaluation/step19c_high64_two_seed_full_val_gate/high64_full_audit_summary.json")
    result.add_argument("--full-visual-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_high64_two_seed_full_val_gate/HIGH64_FULL_VISUAL_GATE.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "evaluation/step19c_high64_oracle_diagnostic")
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
