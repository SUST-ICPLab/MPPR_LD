#!/usr/bin/env python3
"""Train-only Step19G heldout smoke diagnostic; no official validation/test."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ULTRA = HERE.parent.parent
STEP19B = ULTRA / "19b_external_anatomy_generation"
STEP19C = ULTRA / "19c_three_scale_anatomy_generation"
STEP19D = ULTRA / "19d_deterministic_paired_high_frequency_refiner"
for path in (HERE, STEP19B / "scripts", STEP19C / "scripts", STEP19D / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_mid32_validation import compose_montage  # noqa: E402
from audit_stage1_low16 import decode_parent_normalized, gray_panel, load_autoencoder  # noqa: E402
from audit_stage2_validation import stage2_condition_panel, stage2_spatial_center  # noqa: E402
from common import sha256_file, torch_load_compatible, upsample_blocks, write_csv, write_json  # noqa: E402
from mid32_common import project_q2  # noqa: E402
from mid32_refiner_common import build_model  # noqa: E402
from three_scale_common import load_json, repo_path  # noqa: E402

STATUS = "STEP19G_HELDOUT_SMOKE_AUDIT_COMPLETE_REQUIRES_VISUAL_REVIEW"


def energy(value: np.ndarray) -> float:
    return float(np.mean([np.abs(np.diff(value, axis=axis)).mean() for axis in (1, 2, 3)]))


def add_row(rows: list[dict[str, Any]], subject: str, group: str, value: np.ndarray, real: np.ndarray, paired: bool) -> None:
    real_energy = energy(real)
    rows.append({
        "subject_id": subject,
        "group": group,
        "paired_mri_error_valid": bool(paired),
        "gradient_energy": energy(value),
        "gradient_energy_distance_to_real_ae": abs(energy(value) - real_energy),
        "decoded_mri_mae": "" if not paired else float(np.abs(value - real).mean()),
    })


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=STEP19C / "dataset/step19c_three_scale_latents.pt")
    p.add_argument("--oof-payload", type=Path, default=STEP19B / "oof/step19b_stage1_crossfit_v1/stage1_train_oof_low.pt")
    p.add_argument("--init-checkpoint", type=Path, default=ULTRA / "19e_decoded_edge_guided_refiner/outputs/step19e_edge_bc24_fp32_seed20260740/checkpoints/best.pt")
    p.add_argument("--autoencoder", type=Path, default=STEP19B / "integration/step19b_bonbid_autoencoder.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    run = args.run_dir.resolve()
    checkpoint_path = run / "checkpoints/best.pt"
    summary_path = run / "training_summary.json"
    contract_path = run / "run_contract.json"
    if not all(path.is_file() for path in (checkpoint_path, summary_path, contract_path)):
        raise RuntimeError("Step19G smoke run is incomplete")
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
        raise RuntimeError("Step19G checkpoint hash mismatch")

    payload = torch_load_compatible(args.dataset, "cpu")
    oof = torch_load_compatible(args.oof_payload, "cpu")
    subjects = [str(value) for value in contract.get("heldout_subjects", [])]
    if len(subjects) != int(summary.get("heldout_case_count", 0)) or not subjects:
        raise RuntimeError("heldout smoke subject contract changed")
    by_subject = {str(row["subject_id"]): index for index, row in enumerate(payload["metadata"])}
    indices = [by_subject[subject] for subject in subjects]
    if any(payload["metadata"][index].get("split") != "train" for index in indices):
        raise RuntimeError("heldout smoke audit left train-only split")
    oof_by_source = {int(row["source_index"]): oof["oof_low"][position].float() for position, row in enumerate(oof["metadata"])}
    if any(index not in oof_by_source for index in indices):
        raise RuntimeError("OOF payload does not cover heldout cases")

    device = torch.device(args.device)
    parent = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent["channel_std"], device=device).view(1, 2, 1, 1, 1)
    norm = checkpoint["normalization"]
    low_mean = torch.as_tensor(norm["low16_mean"], device=device).view(1, 2, 1, 1, 1)
    low_std = torch.as_tensor(norm["low16_std"], device=device).view(1, 2, 1, 1, 1)
    residual_scale = torch.as_tensor(norm["mid_residual32_rms"], device=device).view(1, 2, 1, 1, 1)
    true_low = payload["low16_targets"][indices].float().to(device)
    oof_low = torch.stack([oof_by_source[index] for index in indices]).to(device)
    condition = payload["conditions_32"][indices].float().to(device)
    true_mid = payload["mid_residual32_targets"][indices].float().to(device)
    true_high = payload["high_residual64_targets"][indices].float().to(device)

    model = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval()
    warm = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    warm.load_state_dict(torch_load_compatible(args.init_checkpoint, "cpu")["ema_model_state"], strict=True)
    warm.eval()
    predictions: dict[str, torch.Tensor] = {}
    for name, network in (("warm", warm), ("step19g", model)):
        for branch, low in (("true", true_low), ("oof", oof_low)):
            predictions["%s_%s" % (name, branch)] = project_q2(network((low - low_mean) / low_std, condition)) * residual_scale

    ae = load_autoencoder(args.autoencoder, device)
    keys = ("real", "true_low_only", "warm_true", "step19g_true", "oof_low_only", "step19g_oof")
    decoded: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    rows: list[dict[str, Any]] = []
    for position, subject in enumerate(subjects):
        low32 = upsample_blocks(true_low[position:position + 1], 2)
        oof32 = upsample_blocks(oof_low[position:position + 1], 2)
        real = decode_parent_normalized(ae, upsample_blocks(low32 + true_mid[position:position + 1], 2) + true_high[position:position + 1], parent_mean, parent_std, device)
        values = {
            "real": real,
            "true_low_only": decode_parent_normalized(ae, upsample_blocks(low32, 2), parent_mean, parent_std, device),
            "warm_true": decode_parent_normalized(ae, upsample_blocks(low32 + predictions["warm_true"][position:position + 1], 2) + true_high[position:position + 1], parent_mean, parent_std, device),
            "step19g_true": decode_parent_normalized(ae, upsample_blocks(low32 + predictions["step19g_true"][position:position + 1], 2) + true_high[position:position + 1], parent_mean, parent_std, device),
            "oof_low_only": decode_parent_normalized(ae, upsample_blocks(oof32, 2), parent_mean, parent_std, device),
            "step19g_oof": decode_parent_normalized(ae, upsample_blocks(oof32 + predictions["step19g_oof"][position:position + 1], 2) + true_high[position:position + 1], parent_mean, parent_std, device),
        }
        values = {key: np.asarray(value) for key, value in values.items()}
        if not all(np.isfinite(value).all() for value in values.values()):
            raise RuntimeError("decoded output contains NaN/Inf")
        for key in keys:
            add_row(rows, subject, key, values[key], values["real"], key in {"true_low_only", "warm_true", "step19g_true"})
            decoded[key].append(values[key])
    del ae, model, warm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=False)
    panel_dir = args.output_dir / "per_subject"
    panel_dir.mkdir()
    labels = ("real-AE", "true-low16-only", "warm-start true-low16", "Step19G true-low16", "OOF-low16-only", "Step19G OOF-low16")
    for position, subject in enumerate(subjects):
        center = stage2_spatial_center(condition[position].cpu())
        for axis, view in enumerate(("sagittal", "coronal", "axial")):
            panels = [stage2_condition_panel(condition[position].cpu(), axis, center[axis], "%s condition" % subject)]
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
        "paired_mri_error_valid_only_for": ["true_low_only", "warm_true", "step19g_true"],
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
    main(parser().parse_args())
