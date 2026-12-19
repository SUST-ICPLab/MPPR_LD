#!/usr/bin/env python3
"""Frozen Step19B OOF/validation inputs for formal Step19C Mid32 training."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import torch

from three_scale_common import STEP19B_ROOT, STEP19B_SCRIPTS, STEP_ROOT, load_json

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import sha256_file, torch_load_compatible  # noqa: E402
from stage2_common import verify_stage2_inputs  # noqa: E402


def step19b_paths() -> Dict[str, Path]:
    root = STEP19B_ROOT
    return {
        "dataset": root / "dataset/step19b_multiscale_latents.pt",
        "numeric_audit": root / "audit/dataset_contract/audit_summary.json",
        "support_gate": root / "audit/dataset_contract/SUPPORT_VISUAL_GATE.json",
        "support_montage": root / "audit/dataset_contract/anatomical_support_train_only_montage.png",
        "scale_summary": root / "audit/decomposition_scale/scale_audit_summary.json",
        "scale_metrics": root / "audit/decomposition_scale/scale_audit_metrics.csv",
        "scale_montage_sagittal": root / "audit/decomposition_scale/scale_audit_sagittal.png",
        "scale_montage_coronal": root / "audit/decomposition_scale/scale_audit_coronal.png",
        "scale_montage_axial": root / "audit/decomposition_scale/scale_audit_axial.png",
        "scale_gate": root / "audit/decomposition_scale/SCALE_VISUAL_GATE.json",
        "autoencoder_checkpoint": root / "integration/step19b_bonbid_autoencoder.pt",
        "autoencoder_implementation": STEP_ROOT.parent / "14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py",
        "latent_path": root / "integration/reencoded_train_val/reencoded_latents.pt",
        "promotion": root / "evaluation/STAGE1_TWO_SEED_PROMOTION.json",
        "stage1_gate_a": root / "evaluation/step19b_stage1_low16_seed20260730_val_gate/STAGE1_VISUAL_GATE.json",
        "stage1_gate_b": root / "evaluation/step19b_stage1_low16_seed20260731_val_gate/STAGE1_VISUAL_GATE.json",
        "stage1_sample_a": root / "samples/step19b_stage1_low16_seed20260730_val_ddim100_g1p5/stage1_validation_samples.pt",
        "stage1_sample_b": root / "samples/step19b_stage1_low16_seed20260731_val_ddim100_g1p5/stage1_validation_samples.pt",
        "oof_payload": root / "oof/step19b_stage1_crossfit_v1/stage1_train_oof_low.pt",
        "oof_audit": root / "evaluation/step19b_stage1_crossfit_oof_gate/stage1_oof_audit_summary.json",
        "oof_gate": root / "evaluation/step19b_stage1_crossfit_oof_gate/OOF_VISUAL_GATE.json",
        "oof_montage_sagittal": root / "evaluation/step19b_stage1_crossfit_oof_gate/stage1_oof_sagittal.png",
        "oof_montage_coronal": root / "evaluation/step19b_stage1_crossfit_oof_gate/stage1_oof_coronal.png",
        "oof_montage_axial": root / "evaluation/step19b_stage1_crossfit_oof_gate/stage1_oof_axial.png",
    }


def verify_formal_inputs(
    dataset_path: Path,
    build_summary_path: Path,
    dataset_audit_path: Path,
    smoke_audit_path: Path,
) -> Dict[str, Any]:
    build = load_json(build_summary_path)
    dataset_audit = load_json(dataset_audit_path)
    smoke_audit = load_json(smoke_audit_path)
    dataset_hash = sha256_file(dataset_path)
    if build.get("status") != "BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT" or build.get("output_sha256") != dataset_hash:
        raise RuntimeError("Step19C build receipt is stale or failed.")
    if dataset_audit.get("status") != "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" or dataset_audit.get("flags") != []:
        raise RuntimeError("Step19C numeric dataset audit is not PASS.")
    if dataset_audit.get("dataset_sha256") != dataset_hash or dataset_audit.get("test_used") is not False:
        raise RuntimeError("Step19C dataset audit identity/test isolation changed.")
    if smoke_audit.get("status") != "SMOKE_AUDIT_PASS_READY_FOR_FORMAL_INPUT_INTEGRATION" or smoke_audit.get("flags") != []:
        raise RuntimeError("Formal input integration requires an independently audited Mid32 smoke.")
    if smoke_audit.get("dataset_sha256") != dataset_hash or smoke_audit.get("test_used") is not False:
        raise RuntimeError("Mid32 smoke audit is stale or used test data.")
    if smoke_audit.get("quality_claim_authorized") is not False or smoke_audit.get("formal_training_authorized") is not False:
        raise RuntimeError("Smoke audit over-authorized its evidence.")

    paths = step19b_paths()
    verified = verify_stage2_inputs(
        paths["dataset"], paths["numeric_audit"], paths["support_gate"], paths["support_montage"],
        paths["scale_summary"], paths["scale_metrics"],
        {"sagittal": paths["scale_montage_sagittal"], "coronal": paths["scale_montage_coronal"], "axial": paths["scale_montage_axial"]},
        paths["scale_gate"], paths["autoencoder_checkpoint"], paths["autoencoder_implementation"], paths["latent_path"],
        paths["promotion"], paths["stage1_gate_a"], paths["stage1_gate_b"], paths["stage1_sample_a"], paths["stage1_sample_b"],
        paths["oof_payload"], paths["oof_audit"], paths["oof_gate"],
        {"sagittal": paths["oof_montage_sagittal"], "coronal": paths["oof_montage_coronal"], "axial": paths["oof_montage_axial"]},
    )
    step19b = verified["payload"]
    step19c = torch_load_compatible(dataset_path, "cpu")
    for key19c, key19b in (("low16_targets", "low_targets"), ("conditions_16", "conditions_16"), ("conditions_64", "conditions_64")):
        if not torch.equal(step19c[key19c].float(), step19b[key19b].float()):
            raise RuntimeError("Step19C %s differs from frozen Step19B %s." % (key19c, key19b))
    if step19c.get("split_indices") != step19b.get("split_indices"):
        raise RuntimeError("Step19C train/validation indices differ from Step19B.")
    identity19c = [(str(row["subject_id"]), str(row["split"])) for row in step19c["metadata"]]
    identity19b = [(str(row["subject_id"]), str(row["split"])) for row in step19b["metadata"]]
    if identity19c != identity19b:
        raise RuntimeError("Step19C subject order differs from Step19B.")

    train_indices = [int(value) for value in step19c["split_indices"]["train"]]
    val_indices = [int(value) for value in step19c["split_indices"]["val"]]
    oof_low = verified["oof_low"].float().contiguous()
    validation_low = verified["validation_generated_low"].float().contiguous()
    if tuple(oof_low.shape) != (len(train_indices), 2, 16, 16, 16):
        raise RuntimeError("OOF low shape is not aligned to all Step19C train cases.")
    if tuple(validation_low.shape) != (len(val_indices), 2, 2, 16, 16, 16):
        raise RuntimeError("Validation low must contain two independent variants per Step19C validation case.")
    if not torch.isfinite(oof_low).all() or not torch.isfinite(validation_low).all():
        raise RuntimeError("Generated low16 conditioning contains NaN/Inf.")

    hashes = {
        "step19c_dataset_sha256": dataset_hash,
        "step19c_build_summary_sha256": sha256_file(build_summary_path),
        "step19c_dataset_audit_sha256": sha256_file(dataset_audit_path),
        "step19c_smoke_audit_sha256": sha256_file(smoke_audit_path),
        "step19b_input_hashes": verified["stage2_input_hashes"],
    }
    return {
        "payload": step19c,
        "oof_low": oof_low,
        "validation_generated_low": validation_low,
        "hashes": hashes,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_used": False,
    }
