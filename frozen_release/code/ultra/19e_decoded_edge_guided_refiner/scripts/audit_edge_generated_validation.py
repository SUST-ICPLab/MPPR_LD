#!/usr/bin/env python3
"""Audit frozen generated-low32 -> Step19E validation without paired claims."""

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
STEP19C_ROOT = STEP_ROOT.parent / "19c_three_scale_anatomy_generation"
STEP19C_SCRIPTS = STEP19C_ROOT / "scripts"
STEP19B_SCRIPTS = STEP_ROOT.parent / "19b_external_anatomy_generation/scripts"
for path in (HERE, STEP19C_SCRIPTS, STEP19B_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from sample_edge_generated_validation import STATUS as SAMPLE_STATUS  # noqa: E402
from sample_edge_validation import STATUS as ORACLE_STATUS  # noqa: E402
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
from three_scale_common import load_json, repo_path  # noqa: E402


PASS_STATUS = "NUMERIC_PASS_REQUIRES_FULL_CHAIN_VISUAL_REVIEW"
FAIL_STATUS = "NUMERIC_FAIL_RETAIN_STEP16C_AND_REDESIGN_LOW_FREQUENCY"


def verify_generated(args: argparse.Namespace) -> dict:
    summary = load_json(args.sampling_summary)
    sample_hash = sha256_file(args.sample_payload)
    required_summary = {
        "status": SAMPLE_STATUS,
        "subject_count": 10,
        "replicates_per_subject": 2,
        "sample_count": 20,
        "deterministic_given_low32": True,
        "new_randomness_introduced": False,
        "sample_seed": None,
        "sample_payload_sha256": sample_hash,
        "random_generated_to_real_paired_error_is_valid": False,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(summary.get(key) != value for key, value in required_summary.items()):
        raise RuntimeError("Step19E generated-low32 sampling summary changed")
    edge_gate = load_json(args.edge_gate)
    if edge_gate.get("status") != "PASS" or edge_gate.get("generated_low32_validation_authorized") is not True:
        raise RuntimeError("Step19E oracle gate does not authorize this audit")
    if edge_gate.get("test_used") is not False or summary.get("edge_gate_sha256") != sha256_file(args.edge_gate):
        raise RuntimeError("Step19E generated sample/gate binding changed")

    sample = torch_load_compatible(args.sample_payload, "cpu")
    required_sample = {
        "status": SAMPLE_STATUS,
        "selected_mid32_replicates": [0, 2],
        "deterministic_given_low32": True,
        "new_randomness_introduced": False,
        "sample_seed": None,
        "random_generated_to_real_paired_error_is_valid": False,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(sample.get(key) != value for key, value in required_sample.items()):
        raise RuntimeError("Step19E generated-low32 sample contract changed")
    if sample.get("implementation_sha256") != sha256_file(Path(__file__).with_name("sample_edge_generated_validation.py")):
        raise RuntimeError("Step19E generated-low32 sampler changed after generation")
    if sample.get("edge_gate_sha256") != sha256_file(args.edge_gate):
        raise RuntimeError("Step19E generated-low32 payload/gate binding changed")
    return sample


def verify_oracle(args: argparse.Namespace, subjects: list[str]) -> dict:
    summary = load_json(args.oracle_sampling_summary)
    sample_hash = sha256_file(args.oracle_sample_payload)
    if summary.get("status") != ORACLE_STATUS or summary.get("sample_payload_sha256") != sample_hash:
        raise RuntimeError("Step19E oracle sampling receipt changed")
    if summary.get("test_used") is not False or summary.get("deterministic_output") is not True:
        raise RuntimeError("Step19E oracle sample violated the validation contract")
    sample = torch_load_compatible(args.oracle_sample_payload, "cpu")
    if sample.get("status") != ORACLE_STATUS or sample.get("test_used") is not False:
        raise RuntimeError("Step19E oracle payload changed")
    observed = [str(row["subject_id"]) for row in sample.get("metadata", [])]
    if observed != subjects:
        raise RuntimeError("Step19E oracle/generated subject identity differs")
    if sample.get("checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError("Step19E oracle/generated checkpoint identity differs")
    return sample


@torch.inference_mode()
def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Step19E generated audit output is non-empty: %s" % args.output_dir)
    sample = verify_generated(args)
    subjects = [str(row["subject_id"]) for row in sample["metadata"]]
    if len(subjects) != 10 or len(set(subjects)) != 10:
        raise RuntimeError("Expected ten unique validation subjects")
    oracle = verify_oracle(args, subjects)

    low32 = sample["generated_low32"].float()
    residual = sample["predicted_high_residual64"].float()
    condition64 = sample["conditions_64"].float()
    true_low = oracle["true_low32"].float()
    target = oracle["target_high_residual64"].float()
    oracle_residual = oracle["predicted_high_residual64"].float()
    expected_shapes = {
        "low32": ((10, 2, 2, 32, 32, 32), low32),
        "residual": ((10, 2, 2, 64, 64, 64), residual),
        "condition": ((10, 3, 64, 64, 64), condition64),
        "true_low": ((10, 2, 32, 32, 32), true_low),
        "target": ((10, 2, 64, 64, 64), target),
        "oracle_residual": ((10, 2, 64, 64, 64), oracle_residual),
    }
    for name, (shape, value) in expected_shapes.items():
        if tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise RuntimeError("Step19E generated audit %s shape/finite check failed" % name)
    if not torch.equal(condition64, oracle["conditions_64"].float()):
        raise RuntimeError("Step19E oracle/generated conditions differ")

    q2_max = float(F.avg_pool3d(residual.flatten(0, 1), 2, 2).abs().max())
    flat_low = low32.flatten(0, 1)
    full_latent = upsample_blocks(flat_low, 2) + residual.flatten(0, 1)
    preservation_max = float((downsample_blocks(full_latent, 2) - flat_low).abs().max())

    payload = torch_load_compatible(args.dataset, "cpu")
    val_indices = [int(row["source_index"]) for row in sample["metadata"]]
    expected_subjects = [str(payload["metadata"][index]["subject_id"]) for index in val_indices]
    if expected_subjects != subjects or any(payload["metadata"][index].get("split") != "val" for index in val_indices):
        raise RuntimeError("Step19E generated audit left the frozen validation split")

    device = torch.device(args.device)
    parent = payload["normalization"]["parent"]
    mean = torch.as_tensor(parent["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    std = torch.as_tensor(parent["channel_std"], device=device).view(1, 2, 1, 1, 1)
    ae = load_autoencoder(args.autoencoder, device)
    decoded = {key: [] for key in ("real_ae", "oracle_step19e", "generated_low32_only", "generated_step19e")}
    rows = []
    effect_rows = []
    diversity_rows = []
    for i, subject in enumerate(subjects):
        real_parent = upsample_blocks(true_low[i:i + 1], 2) + target[i:i + 1]
        real = decode_parent_normalized(ae, real_parent, mean, std, device)
        oracle_volume = decode_parent_normalized(
            ae, upsample_blocks(true_low[i:i + 1], 2) + oracle_residual[i:i + 1], mean, std, device
        )
        decoded["real_ae"].append(real)
        decoded["oracle_step19e"].append(oracle_volume)
        add_row(rows, subject, "real_ae", real, condition64[i])
        add_row(rows, subject, "oracle_step19e", oracle_volume, condition64[i], real, "oracle")
        low_volumes = []
        refined_volumes = []
        real_metrics = decoded_metrics(real, condition64[i])
        for replicate in range(2):
            base = upsample_blocks(low32[i, replicate:replicate + 1], 2)
            low_volume = decode_parent_normalized(ae, base, mean, std, device)
            refined_volume = decode_parent_normalized(ae, base + residual[i, replicate:replicate + 1], mean, std, device)
            low_volumes.append(low_volume)
            refined_volumes.append(refined_volume)
            add_row(rows, subject, "generated_low32_only", low_volume, condition64[i], variant="r%d" % replicate)
            low_row = rows[-1]
            add_row(rows, subject, "generated_step19e", refined_volume, condition64[i], variant="r%d" % replicate)
            refined_row = rows[-1]
            real_gradient = float(real_metrics["gradient_energy"])
            low_distance = abs(float(low_row["gradient_energy"]) - real_gradient)
            refined_distance = abs(float(refined_row["gradient_energy"]) - real_gradient)
            effect_rows.append({
                "subject_id": subject,
                "replicate": replicate,
                "real_gradient_energy": real_gradient,
                "low32_gradient_energy": float(low_row["gradient_energy"]),
                "step19e_gradient_energy": float(refined_row["gradient_energy"]),
                "low32_gradient_distance_to_real": low_distance,
                "step19e_gradient_distance_to_real": refined_distance,
                "gradient_distance_improved": int(refined_distance < low_distance),
                "support_mae_change": float(refined_row["support_mae"]) - float(low_row["support_mae"]),
                "support_dice_change": float(refined_row["support_soft_dice"]) - float(low_row["support_soft_dice"]),
            })
        decoded["generated_low32_only"].append(low_volumes)
        decoded["generated_step19e"].append(refined_volumes)
        low_diversity = float(np.mean(np.abs(low_volumes[0] - low_volumes[1])))
        refined_diversity = float(np.mean(np.abs(refined_volumes[0] - refined_volumes[1])))
        diversity_rows.append({
            "subject_id": subject,
            "low32_decoded_replicate_mae": low_diversity,
            "step19e_decoded_replicate_mae": refined_diversity,
            "diversity_ratio": refined_diversity / max(low_diversity, 1e-8),
        })
    del ae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    baseline_gate = load_json(args.baseline_gate)
    if baseline_gate.get("status") != "PASS" or baseline_gate.get("training_seed") != 20260727:
        raise RuntimeError("Frozen Step16C baseline gate changed")
    if baseline_gate.get("sample_payload_sha256") != sha256_file(args.baseline_samples):
        raise RuntimeError("Frozen Step16C baseline sample binding changed")
    baseline = torch_load_compatible(args.baseline_samples, "cpu")
    if baseline.get("test_used") is not False or [str(row["subject_id"]) for row in baseline["metadata"]] != subjects:
        raise RuntimeError("Frozen Step16C validation identity/test contract changed")
    baseline_dataset = torch_load_compatible(args.baseline_dataset, "cpu")
    baseline_parent = baseline_dataset["normalization"]["parent"]
    baseline_mean = torch.as_tensor(baseline_parent["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    baseline_std = torch.as_tensor(baseline_parent["channel_std"], device=device).view(1, 2, 1, 1, 1)
    baseline_ae = load_autoencoder(args.baseline_autoencoder, device)
    baseline_volumes = []
    for i, subject in enumerate(subjects):
        current = []
        for variant in range(2):
            parent_latent = upsample_blocks(baseline["e2e_generated_low"][i:i + 1, variant], 4) + baseline["e2e_generated_residual"][i:i + 1, variant]
            volume = decode_parent_normalized(baseline_ae, parent_latent, baseline_mean, baseline_std, device)
            current.append(volume)
            add_row(rows, subject, "step16c_e2e", volume, condition64[i], variant="v%d" % variant)
        baseline_volumes.append(current)
    del baseline_ae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    groups = summarize(rows)
    real_gradient = groups["real_ae"]["gradient_energy_median"]
    refined_gradient = groups["generated_step19e"]["gradient_energy_median"]
    low_gradient = groups["generated_low32_only"]["gradient_energy_median"]
    baseline_gradient = groups["step16c_e2e"]["gradient_energy_median"]
    improvement_fraction = float(np.mean([row["gradient_distance_improved"] for row in effect_rows]))
    support_mae_change_median = float(np.median([row["support_mae_change"] for row in effect_rows]))
    support_dice_change_median = float(np.median([row["support_dice_change"] for row in effect_rows]))
    diversity_ratio_median = float(np.median([row["diversity_ratio"] for row in diversity_rows]))
    checks = {
        "all_finite": True,
        "q2_constraint": q2_max < 1e-5,
        "generated_low32_preserved": preservation_max < 2e-5,
        "gradient_distance_to_real_better_than_low32_only": abs(refined_gradient - real_gradient) < abs(low_gradient - real_gradient),
        "gradient_distance_to_real_not_worse_than_step16c": abs(refined_gradient - real_gradient) <= abs(baseline_gradient - real_gradient),
        "gradient_improves_at_least_75_percent_samples": improvement_fraction >= 0.75,
        "gradient_does_not_overshoot_real_by_10_percent": refined_gradient <= real_gradient * 1.10,
        "support_mae_not_materially_worse_than_low32_only": groups["generated_step19e"]["support_mae_median"] <= groups["generated_low32_only"]["support_mae_median"] + 0.01,
        "support_dice_not_materially_worse_than_low32_only": groups["generated_step19e"]["support_soft_dice_median"] >= groups["generated_low32_only"]["support_soft_dice_median"] - 0.01,
        "support_mae_not_worse_than_step16c": groups["generated_step19e"]["support_mae_median"] <= groups["step16c_e2e"]["support_mae_median"],
        "support_dice_not_worse_than_step16c": groups["generated_step19e"]["support_soft_dice_median"] >= groups["step16c_e2e"]["support_soft_dice_median"],
        "mid32_replicate_diversity_preserved": 0.75 <= diversity_ratio_median <= 1.50,
        "random_generated_to_real_paired_error_not_computed": all(row["paired_mri_mae"] == "" for row in rows if row["group"] in {"generated_low32_only", "generated_step19e", "step16c_e2e"}),
    }
    flags = [key for key, value in checks.items() if not value]
    status = PASS_STATUS if not flags else FAIL_STATUS

    args.output_dir.mkdir(parents=True, exist_ok=False)
    panel_dir = args.output_dir / "per_subject"
    panel_dir.mkdir()
    for i, subject in enumerate(subjects):
        center = stage2_spatial_center(condition64[i])
        display = [
            decoded["real_ae"][i],
            decoded["oracle_step19e"][i],
            decoded["generated_low32_only"][i][0],
            decoded["generated_step19e"][i][0],
            decoded["generated_low32_only"][i][1],
            decoded["generated_step19e"][i][1],
            baseline_volumes[i][0],
            baseline_volumes[i][1],
        ]
        labels = ["real-AE", "Step19E-oracle", "gen-low32-r0", "Step19E-r0", "gen-low32-r2", "Step19E-r2", "Step16C-v0", "Step16C-v1"]
        for axis, view in enumerate(("sagittal", "coronal", "axial")):
            panels = [stage2_condition_panel(condition64[i], axis, center[axis], "%s condition" % subject)]
            panels.extend(gray_panel(value, axis, center[axis], label) for value, label in zip(display, labels))
            compose_montage(panel_dir / ("subject_%s_%s.png" % (subject, view)), [panels])

    write_csv(args.output_dir / "step19e_generated_full_chain_metrics.csv", rows)
    write_csv(args.output_dir / "step19e_generated_high_frequency_effect.csv", effect_rows)
    write_csv(args.output_dir / "step19e_generated_diversity.csv", diversity_rows)
    panel_hashes = {repo_path(path): sha256_file(path) for path in sorted(panel_dir.glob("*.png"))}
    write_json(args.output_dir / "step19e_generated_full_chain_audit_summary.json", {
        "status": status,
        "flags": flags,
        "checks": checks,
        "split": "validation_only",
        "subjects": subjects,
        "groups": groups,
        "effects": {
            "gradient_distance_improved_fraction": improvement_fraction,
            "support_mae_change_median": support_mae_change_median,
            "support_dice_change_median": support_dice_change_median,
            "decoded_replicate_diversity_ratio_median": diversity_ratio_median,
            "q2_constraint_max_abs": q2_max,
            "generated_low32_preservation_max_abs": preservation_max,
        },
        "sample_payload": repo_path(args.sample_payload),
        "sample_payload_sha256": sha256_file(args.sample_payload),
        "edge_gate_sha256": sha256_file(args.edge_gate),
        "oracle_sample_payload_sha256": sha256_file(args.oracle_sample_payload),
        "step16c_baseline_sample_sha256": sha256_file(args.baseline_samples),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "panel_count": len(panel_hashes),
        "panel_sha256": panel_hashes,
        "random_generated_to_real_paired_error_computed": False,
        "quality_claim_authorized": False,
        "manual_three_view_review_required": not flags,
        "next_step": "manual_full_chain_visual_review" if not flags else "retain_step16c_and_redesign_low_frequency_generation",
        "test_access_authorized": False,
        "test_used": False,
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    })
    print("[%s] flags=%r panels=%d" % (status, flags, len(panel_hashes)), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP19C_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--sample-payload", type=Path, required=True)
    result.add_argument("--sampling-summary", type=Path, required=True)
    result.add_argument("--edge-gate", type=Path, required=True)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--oracle-sample-payload", type=Path, default=STEP_ROOT / "samples/step19e_edge_bc24_fp32_seed20260740_val/step19e_oracle_validation.pt")
    result.add_argument("--oracle-sampling-summary", type=Path, default=STEP_ROOT / "samples/step19e_edge_bc24_fp32_seed20260740_val/sampling_summary.json")
    result.add_argument("--autoencoder", type=Path, default=STEP_ROOT.parent / "19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt")
    result.add_argument("--baseline-gate", type=Path, default=STEP_ROOT.parent / "16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json")
    result.add_argument("--baseline-samples", type=Path, default=STEP_ROOT.parent / "16c_multiscale_latent_diffusion/samples/step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/stage2_validation_samples.pt")
    result.add_argument("--baseline-dataset", type=Path, default=STEP_ROOT.parent / "16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt")
    result.add_argument("--baseline-autoencoder", type=Path, default=STEP_ROOT.parent / "14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
