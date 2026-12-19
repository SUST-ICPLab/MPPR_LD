#!/usr/bin/env python3
"""Audit Step19G on its train-only heldout smoke cases.

This is a diagnostic export only. It never reads official validation or test data
and does not make a quality claim from OOF-low16 paired image errors.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STEP_ROOT = HERE.parent
ULTRA_ROOT = STEP_ROOT.parent
STEP19B_ROOT = ULTRA_ROOT / "19b_external_anatomy_generation"
STEP19D_ROOT = ULTRA_ROOT / "19d_deterministic_paired_high_frequency_refiner"
for path in (HERE, STEP19B_ROOT / "scripts", STEP19D_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder  # noqa: E402
from audit_stage2_validation import stage2_condition_panel, stage2_spatial_center  # noqa: E402
from audit_mid32_validation import compose_montage  # noqa: E402
from common import (  # noqa: E402
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
    write_csv,
    write_json,
)
from mid32_common import project_q2  # noqa: E402
from mid32_refiner_common import build_model  # noqa: E402
from three_scale_common import load_json, repo_path  # noqa: E402


STATUS = "STEP19G_HELDOUT_SMOKE_AUDIT_COMPLETE_REQUIRES_VISUAL_REVIEW"


def gradient_energy(value: np.ndarray) -> float:
    return float(np.mean([np.abs(np.diff(value, axis=axis)).mean() for axis in (1, 2, 3)]))


def add_row(rows: List[Dict[str, Any]], subject: str, group: str, value: np.ndarray, target: np.ndarray, paired: bool) -> None:
    target_energy = gradient_energy(target)
    row: Dict[str, Any] = {
        "subject_id": subject,
        "group": group,
        "paired_mri_error_valid": bool(paired),
        "gradient_energy": gradient_energy(value),
        "gradient_energy_distance_to_target": abs(gradient_energy(value) - target_energy),
        "decoded_mri_mae": "" if not paired else float(np.mean(np.abs(value - target))),
    }
    rows.append(row)


def parse_args() -> argparse.Namespace:
    result = argparse.ArgumentParser()
    result.add_argument("--run-dir", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--dataset", type=Path, default=ULTRA_ROOT / "19c_three_scale_anatomy_generation/dataset/step19c_three_scale_latents.pt")
    result.add_argument("--oof-payload", type=Path, default=STEP19B_ROOT / "oof/step19b_stage1_crossfit_v1/stage1_train_oof_low.pt")
    result.add_argument("--init-checkpoint", type=Path, default=ULTRA_ROOT / "19e_decoded_edge_guided_refiner/outputs/step19e_edge_bc24_fp32_seed20260740/checkpoints/best.pt")
    result.add_argument("--autoencoder", type=Path, default=STEP19B_ROOT / "integration/step19b_bonbid_autoencoder.pt")
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result.parse_args()


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    run_dir = args.run_dir.resolve()
    checkpoint_path = run_dir / "checkpoints/best.pt"
    summary_path = run_dir / "training_summary.json"
    contract_path = run_dir / "run_contract.json"
    if not checkpoint_path.is_file() or not summary_path.is_file() or not contract_path.is_file():
        raise RuntimeError("Step19G run is incomplete")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Output directory is non-empty: %s" % args.output_dir)

    summary = load_json(summary_path)
    contract = load_json(contract_path)
    checkpoint = torch_load_compatible(checkpoint_path, "cpu")
    if summary.get("engineering_smoke_only") is not True or summary.get("test_used") is not False:
        raise RuntimeError("Step19G smoke contract changed")
    if checkpoint.get("status") != "SMOKE_CHECKPOINT_NOT_QUALITY_EVIDENCE" or checkpoint.get("test_used") is not False:
        raise RuntimeError("Step19G checkpoint contract changed")
    if summary.get("best_checkpoint_sha256") != sha256_file(checkpoint_path):
        raise RuntimeError("Step19G summary/checkpoint hash mismatch")

    payload = torch_load_compatible(args.dataset, "cpu")
    oof = torch_load_compatible(args.oof_payload, "cpu")
    subjects = [str(value) for value in contract.get("heldout_subjects", [])]
    if len(subjects) != int(summary.get("heldout_case_count", 0)) or len(subjects) < 1:
        raise RuntimeError("Step19G heldout subject contract changed")
    index_by_subject = {str(row["subject_id"]): index for index, row in enumerate(payload["metadata"])}
    indices = [index_by_subject[subject] for subject in subjects]
    if any(payload["metadata"][index].get("split") != "train" for index in indices):
        raise RuntimeError("Heldout smoke audit left the train-only split")
    oof_by_source = {
        int(row["source_index"]): oof["oof_low"][position].float()
        for position, row in enumerate(oof.get("metadata", []))
    }
    if any(index not in oof_by_source for index in indices):
        raise RuntimeError("OOF payload does not cover heldout smoke cases")

    device = torch.device(args.device)
    parent_stats = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_stats["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_stats["channel_std"], device=device).view(1, 2, 1, 1, 1)
    low_stats = checkpoint["normalization"]
    low_mean = torch.as_tensor(low_stats["low16_mean"], device=device).view(1, 2, 1, 1, 1)
    low_std = torch.as_tensor(low_stats["low16_std"], device=device).view(1, 2, 1, 1, 1)
    residual_scale = torch.as_tensor(low_stats["mid_residual32_rms"], device=device).view(1, 2, 1, 1, 1)

    model = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval()
    warm_start = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    init = torch_load_compatible(args.init_checkpoint, "cpu")
    warm_start.load_state_dict(init["ema_model_state"], strict=True)
    warm_start.eval()

    true_low = payload["low16_targets"][indices].float()
    oof_low = torch.stack([oof_by_source[index] for index in indices])
    condition = payload["conditions_32"][indices].float()
    true_mid = payload["mid_residual32_targets"][indices].float()
    true_high = payload["high_residual64_targets"][indices].float()
    predictions: Dict[str, torch.Tensor] = {}
    for name, network in (("warm_start", warm_start), ("step19g", model)):
        for branch, low in (("true_low16", true_low), ("oof_low16", oof_low)):
            raw = network((low.to(device) - low_mean) / low_std, condition.to(device))
            predictions["%s_%s" % (name, branch)] = (project_q2(raw) * residual_scale).cpu()

    ae = load_autoencoder(args.autoencoder, device)
    rows: List[Dict[str, Any]] = []
    decoded: Dict[str, List[np.ndarray]] = {key: [] for key in ("real", "true_low_only", "warm_start_true", "step19g_true", "oof_low_only", "step19g_oof")}
    for position, subject in enumerate(subjects):
        low_true32 = upsample_blocks(true_low[position:position + 1], 2)
        target_parent = upsample_blocks(low_true32 + true_mid[position:position + 1], 2) + true_high[position:position + 1]
        real = decode_parent_normalized(ae, target_parent, parent_mean, parent_std, device)
        true_low_only = decode_parent_normalized(ae, upsample_blocks(low_true32, 2), parent_mean, parent_std, device)
        warm_true_parent = upsample_blocks(low_true32 + predictions["warm_start_true_low16"][position:position + 1].to(device), 2) + true_high[position:position + 1].to(device)
        step_true_parent = upsample_blocks(low_true32 + predictions["step19g_true_low16"][position:position + 1].to(device), 2) + true_high[position:position + 1].to(device)
        oof32 = upsample_blocks(oof_low[position:position + 1], 2)
        oof_low_only = decode_parent_normalized(ae, upsample_blocks(oof32, 2), parent_mean, parent_std, device)
        step_oof_parent = upsample_blocks(oof32 + predictions["step19g_oof_low16"][position:position + 1].to(device), 2) + true_high[position:position + 1].to(device)
        values = {
            "real": real,
            "true_low_only": true_low_only,
            "warm_start_true": decode_parent_normalized(ae, warm_true_parent, parent_mean, parent_std, device),
            "step19g_true": decode_parent_normalized(ae, step_true_parent, parent_mean, parent_std, device),
            "oof_low_only": oof_low_only,
            "step19g_oof": decode_parent_normalized(ae, step_oof_parent, parent_mean, parent_std, device),
        }
        decoded_values = {key: np.asarray(value) for key, value in values.items()}
        if not all(np.isfinite(value).all() for value in decoded_values.values()):
            raise RuntimeError("Decoded Step19G smoke output contains NaN/Inf")
        for key, paired in (("real", False), ("true_low_only", True), ("warm_start_true", True), ("step19g_true", True), ("oof_low_only", False), ("step19g_oof", False)):
            add_row(rows, subject, key, decoded_values[key], decoded_values["real"], paired)
        for key, value in decoded_values.items():
            decoded[key].append(value)
    del ae, model, warm_start
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    panel_dir = args.output_dir / "per_subject"
    panel_dir.mkdir()
    labels = ["real-AE", "true-low16-only", "warm-start true-low16", "Step19G true-low16", "OOF-low16-only", "Step19G OOF-low16"]
    keys = ("real", "true_low_only", "warm_start_true", "step19g_true", "oof_low_only", "step19g_oof")
    for position, subject in enumerate(subjects):
        center = stage2_spatial_center(condition[position])
        for axis, view in enumerate(("sagittal", "coronal", "axial")):
            panels = [stage2_condition_panel(condition[position], axis, center[axis], "%s condition" % subject)]
            panels.extend(gray_panel(decoded[key][position], axis, center[axis], label) for key, label in zip(keys, labels))
            compose_montage(panel_dir / ("subject_%s_%s.png" % (subject, view)), [panels])

    write_csv(args.output_dir / "step19g_heldout_smoke_metrics.csv", rows)
    panel_hashes = {repo_path(path): sha256_file(path) for path in sorted(panel_dir.glob("*.png"))}
    write_json(args.output_dir / "step19g_heldout_smoke_audit_summary.json", {
        "status": STATUS,
        "split": "train_only_fold_heldout_smoke",
        "subjects": subjects,
        "checkpoint": repo_path(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "warm_start_checkpoint_sha256": sha256_file(args.init_checkpoint),
        "rows": rows,
        "paired_mri_error_valid_only_for": ["true_low_only", "warm_start_true", "step19g_true"],
        "paired_mri_error_not_computed_for": ["oof_low_only", "step19g_oof"],
        "official_validation_samples_loaded": False,
        "official_validation_used_for_selection": False,
        "test_used": False,
        "quality_claim_authorized": False,
        "panel_count": len(panel_hashes),
        "panel_sha256": panel_hashes,
        "next_step": "manual_visual_review_then_authorize_formal_train_only_crossfit_or_close",
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    })
    print("[%s] subjects=%d panels=%d" % (STATUS, len(subjects), len(panel_hashes)), flush=True)


if __name__ == "__main__":
    main(parse_args())
