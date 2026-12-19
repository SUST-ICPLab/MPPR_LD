#!/usr/bin/env python3
"""Decode Step19D oracle output and enforce the frozen Step16C quality floor."""

from __future__ import annotations

import argparse
import gc
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from refiner_common import STEP19C_ROOT, STEP_ROOT, load_json, repo_path
from sample_oracle_validation import STATUS as SAMPLE_STATUS

STEP19B_SCRIPTS = STEP19C_ROOT.parent / "19b_external_anatomy_generation/scripts"
STEP19C_SCRIPTS = STEP19C_ROOT / "scripts"
if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))
if str(STEP19C_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19C_SCRIPTS))

from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder, soft_dice  # noqa: E402
from audit_stage2_validation import gradient_energy, stage2_condition_panel, stage2_spatial_center  # noqa: E402
from audit_mid32_validation import compose_montage  # noqa: E402
from common import (  # noqa: E402
    build_anatomical_support,
    make_anatomy_conditions,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
    write_csv,
    write_json,
)


PASS_STATUS = "NUMERIC_PASS_REQUIRES_STEP16C_NONDEGRADATION_VISUAL_REVIEW"
FAIL_STATUS = "NUMERIC_FAIL_RETAIN_STEP16C_BASELINE"


def median(values: List[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def decoded_metrics(decoded: np.ndarray, condition64: torch.Tensor) -> Dict[str, float]:
    support, stats = build_anatomical_support(decoded, np.zeros_like(decoded))
    derived = make_anatomy_conditions(np.zeros_like(support), support, 64)[2]
    return {
        "gradient_energy": gradient_energy(decoded),
        "support_fraction": float(stats["support_fraction"]),
        "support_mae": float((derived - condition64[2]).abs().mean()),
        "support_soft_dice": soft_dice(derived, condition64[2]),
    }


def add_row(rows, subject, group, decoded, condition, real=None, variant=""):
    row = {
        "subject_id": subject,
        "group": group,
        "variant": variant,
        **decoded_metrics(decoded, condition),
        "paired_mri_mae": "" if real is None else float(np.mean(np.abs(decoded - real))),
        "paired_mri_rmse": "" if real is None else float(np.sqrt(np.mean((decoded - real) ** 2))),
        "random_baseline_to_real_paired_error_computed": False,
    }
    rows.append(row)


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    result = {}
    for group in sorted({str(row["group"]) for row in rows}):
        selected = [row for row in rows if row["group"] == group]
        result[group] = {
            "count": len(selected),
            "gradient_energy_median": median([float(row["gradient_energy"]) for row in selected]),
            "support_mae_median": median([float(row["support_mae"]) for row in selected]),
            "support_soft_dice_median": median([float(row["support_soft_dice"]) for row in selected]),
        }
        paired = [float(row["paired_mri_mae"]) for row in selected if row["paired_mri_mae"] != ""]
        if paired:
            result[group]["paired_mri_mae_median"] = median(paired)
    return result


def verify_sample(args: argparse.Namespace):
    summary = load_json(args.sampling_summary)
    if summary.get("status") != SAMPLE_STATUS:
        raise RuntimeError("Step19D sampling summary status changed.")
    if summary.get("sample_payload_sha256") != sha256_file(args.sample_payload):
        raise RuntimeError("Step19D sample payload differs from receipt.")
    if summary.get("deterministic_output") is not True or summary.get("test_used") is not False:
        raise RuntimeError("Step19D sample receipt changed deterministic/test contract.")
    sample = torch_load_compatible(args.sample_payload, "cpu")
    required = {
        "status": SAMPLE_STATUS,
        "deterministic_output": True,
        "sample_seed": None,
        "paired_error_is_valid": True,
        "quality_claim_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(sample.get(key) != value for key, value in required.items()):
        raise RuntimeError("Step19D sample contract changed.")
    if sample.get("implementation_sha256") != sha256_file(Path(__file__).with_name("sample_oracle_validation.py")):
        raise RuntimeError("Step19D sampler changed after generation.")
    return sample


@torch.inference_mode()
def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Step19D audit output is non-empty: %s" % args.output_dir)
    sample = verify_sample(args)
    payload = torch_load_compatible(args.dataset, "cpu")
    baseline_gate = load_json(args.baseline_gate)
    if baseline_gate.get("status") != "PASS" or baseline_gate.get("training_seed") != 20260727:
        raise RuntimeError("Frozen Step16C non-degradation baseline gate changed.")
    if baseline_gate.get("sample_payload_sha256") != sha256_file(args.baseline_samples):
        raise RuntimeError("Step16C baseline sample payload changed.")
    baseline = torch_load_compatible(args.baseline_samples, "cpu")
    if baseline.get("test_used") is not False or baseline.get("official_validation_used") is not True:
        raise RuntimeError("Step16C comparison must remain validation-only.")
    metadata = sample.get("metadata") or []
    subjects = [str(row.get("subject_id")) for row in metadata]
    baseline_subjects = [str(row.get("subject_id")) for row in baseline.get("metadata", [])]
    if len(subjects) != 10 or subjects != baseline_subjects:
        raise RuntimeError("Step19D and Step16C validation subject identity differs.")
    true_low = sample["true_low32"].float()
    predicted = sample["predicted_high_residual64"].float()
    target = sample["target_high_residual64"].float()
    condition64 = sample["conditions_64"].float()
    if tuple(predicted.shape) != (10, 2, 64, 64, 64):
        raise RuntimeError("Step19D sample shape changed.")
    if not all(torch.isfinite(value).all() for value in (true_low, predicted, target, condition64)):
        raise RuntimeError("Step19D samples contain NaN/Inf.")
    q2_max = float(F.avg_pool3d(predicted, 2, 2).abs().max())
    latent_pred_mae = float((predicted - target).abs().mean())
    latent_zero_mae = float(target.abs().mean())
    rms_ratio = float(predicted.square().mean().sqrt() / target.square().mean().sqrt().clamp_min(1e-8))

    device = torch.device(args.device)
    parent_values = payload["normalization"]["parent"]
    current_mean = torch.as_tensor(parent_values["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    current_std = torch.as_tensor(parent_values["channel_std"], device=device).view(1, 2, 1, 1, 1)
    current_ae = load_autoencoder(args.autoencoder, device)
    current_volumes: Dict[str, List[np.ndarray]] = {"real_ae": [], "low32_only": [], "step19d": []}
    for index in range(10):
        low_parent = upsample_blocks(true_low[index:index + 1], 2)
        current_volumes["real_ae"].append(
            decode_parent_normalized(current_ae, low_parent + target[index:index + 1], current_mean, current_std, device)
        )
        current_volumes["low32_only"].append(
            decode_parent_normalized(current_ae, low_parent, current_mean, current_std, device)
        )
        current_volumes["step19d"].append(
            decode_parent_normalized(current_ae, low_parent + predicted[index:index + 1], current_mean, current_std, device)
        )
    del current_ae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    baseline_dataset = torch_load_compatible(args.baseline_dataset, "cpu")
    baseline_parent = baseline_dataset["normalization"]["parent"]
    baseline_mean = torch.as_tensor(baseline_parent["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    baseline_std = torch.as_tensor(baseline_parent["channel_std"], device=device).view(1, 2, 1, 1, 1)
    baseline_ae = load_autoencoder(args.baseline_autoencoder, device)
    baseline_volumes: List[List[np.ndarray]] = []
    for index in range(10):
        variants = []
        for variant in range(2):
            parent = (
                upsample_blocks(baseline["e2e_generated_low"][index:index + 1, variant], 4)
                + baseline["e2e_generated_residual"][index:index + 1, variant]
            )
            variants.append(
                decode_parent_normalized(baseline_ae, parent, baseline_mean, baseline_std, device)
            )
        baseline_volumes.append(variants)
    del baseline_ae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    panel_dir = args.output_dir / "per_subject"
    panel_dir.mkdir()
    rows: List[Dict[str, Any]] = []
    for index, subject in enumerate(subjects):
        real = current_volumes["real_ae"][index]
        add_row(rows, subject, "real_ae", real, condition64[index])
        add_row(rows, subject, "low32_only", current_volumes["low32_only"][index], condition64[index], real)
        add_row(rows, subject, "step19d", current_volumes["step19d"][index], condition64[index], real)
        add_row(rows, subject, "step16c_e2e", baseline_volumes[index][0], condition64[index], variant="v0")
        add_row(rows, subject, "step16c_e2e", baseline_volumes[index][1], condition64[index], variant="v1")
        center = stage2_spatial_center(condition64[index])
        volumes = [
            real,
            current_volumes["low32_only"][index],
            current_volumes["step19d"][index],
            baseline_volumes[index][0],
            baseline_volumes[index][1],
        ]
        labels = ["real-AE-transfer", "true-low32-only", "Step19D", "Step16C-e2e-v0", "Step16C-e2e-v1"]
        for axis, view in enumerate(("sagittal", "coronal", "axial")):
            panels = [stage2_condition_panel(condition64[index], axis, center[axis], "%s condition" % subject)]
            panels.extend(gray_panel(volume, axis, center[axis], label) for volume, label in zip(volumes, labels))
            compose_montage(panel_dir / ("subject_%s_%s.png" % (subject, view)), [panels])

    groups = summarize(rows)
    checks = {
        "all_finite": True,
        "q2_constraint": q2_max < 1e-5,
        "paired_latent_beats_zero_residual": latent_pred_mae < latent_zero_mae,
        "noncollapsed_residual_rms": 0.10 <= rms_ratio <= 1.50,
        "decoded_paired_mae_beats_low32_only": groups["step19d"]["paired_mri_mae_median"] < groups["low32_only"]["paired_mri_mae_median"],
        "gradient_distance_to_real_not_worse_than_step16c": abs(groups["step19d"]["gradient_energy_median"] - groups["real_ae"]["gradient_energy_median"]) <= abs(groups["step16c_e2e"]["gradient_energy_median"] - groups["real_ae"]["gradient_energy_median"]),
        "support_mae_not_worse_than_step16c": groups["step19d"]["support_mae_median"] <= groups["step16c_e2e"]["support_mae_median"],
        "support_dice_not_worse_than_step16c": groups["step19d"]["support_soft_dice_median"] >= groups["step16c_e2e"]["support_soft_dice_median"],
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = PASS_STATUS if not flags else FAIL_STATUS
    write_csv(args.output_dir / "step19d_non_degradation_metrics.csv", rows)
    panel_hashes = {
        repo_path(path): sha256_file(path)
        for path in sorted(panel_dir.glob("*.png"))
    }
    write_json(
        args.output_dir / "step19d_oracle_audit_summary.json",
        {
            "status": status,
            "flags": flags,
            "checks": checks,
            "split": "validation_only",
            "subjects": subjects,
            "groups": groups,
            "latent": {
                "predicted_mae_to_target": latent_pred_mae,
                "zero_residual_mae_to_target": latent_zero_mae,
                "prediction_to_target_rms_ratio": rms_ratio,
                "q2_constraint_max_abs": q2_max,
            },
            "sample_payload": repo_path(args.sample_payload),
            "sample_payload_sha256": sha256_file(args.sample_payload),
            "step16c_baseline_gate": repo_path(args.baseline_gate),
            "step16c_baseline_gate_sha256": sha256_file(args.baseline_gate),
            "step16c_baseline_samples": repo_path(args.baseline_samples),
            "step16c_baseline_samples_sha256": sha256_file(args.baseline_samples),
            "panel_count": len(panel_hashes),
            "panel_sha256": panel_hashes,
            "paired_step19d_to_real_metrics_valid": True,
            "random_step16c_to_real_paired_metrics_computed": False,
            "quality_claim_authorized": False,
            "manual_three_view_review_required": True,
            "next_step": "record_oracle_visual_gate" if not flags else "retain_step16c_and_close_or_redesign_step19d",
            "test_access_authorized": False,
            "test_used": False,
            "implementation_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    print("[%s] flags=%r panels=%d" % (status, flags, len(panel_hashes)), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP19C_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--sample-payload", type=Path, required=True)
    result.add_argument("--sampling-summary", type=Path, required=True)
    result.add_argument("--autoencoder", type=Path, default=STEP19C_ROOT.parent / "19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt")
    result.add_argument("--baseline-gate", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json")
    result.add_argument("--baseline-samples", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/samples/step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/stage2_validation_samples.pt")
    result.add_argument("--baseline-dataset", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt")
    result.add_argument("--baseline-autoencoder", type=Path, default=STEP19C_ROOT.parent / "14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
