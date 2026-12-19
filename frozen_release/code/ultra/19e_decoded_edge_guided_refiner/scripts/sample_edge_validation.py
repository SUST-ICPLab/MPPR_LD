#!/usr/bin/env python3
"""Run deterministic Step19E inference on the frozen validation subjects."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
STEP_ROOT = HERE.parent
STEP19D_ROOT = STEP_ROOT.parent / "19d_deterministic_paired_high_frequency_refiner"
STEP19D_SCRIPTS = STEP19D_ROOT / "scripts"
STEP19B_SCRIPTS = STEP_ROOT.parent / "19b_external_anatomy_generation/scripts"
for path in (HERE, STEP19D_SCRIPTS, STEP19B_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from train_edge_refiner import FORMAL_SEEDS, STAGE  # noqa: E402
from refiner_common import (  # noqa: E402
    STEP19C_ROOT,
    build_model,
    high64_scale,
    low32_normalization,
    project_q2,
    repo_path,
    verify_inputs,
)
from common import atomic_torch_save, sha256_file, torch_load_compatible, write_json  # noqa: E402

STATUS = "STEP19E_DETERMINISTIC_ORACLE_SAMPLES_REQUIRE_NONDEGRADATION_AUDIT"


def load_json(path: Path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected JSON object: %s" % path)
    return value


def verify_checkpoint(args, evidence_hashes):
    summary = load_json(args.training_summary)
    contract = load_json(args.run_contract)
    gate = load_json(args.step19d_gate)
    if summary.get("status") != "STEP19E_ORACLE_TRAINING_COMPLETE_REQUIRES_VALIDATION":
        raise RuntimeError("Step19E training summary is not formal and complete.")
    required_contract = {
        "stage": STAGE,
        "formal": True,
        "seed": FORMAL_SEEDS[0],
        "training_pair": "same_subject_true_low32_to_true_high_residual64",
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(contract.get(key) != value for key, value in required_contract.items()):
        raise RuntimeError("Step19E run contract changed.")
    if gate.get("status") != "FAIL" or gate.get("test_used") is not False:
        raise RuntimeError("Frozen Step19D redesign trigger changed.")
    if summary.get("best_checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError("Step19E best checkpoint differs from training summary.")
    checkpoint = torch_load_compatible(args.checkpoint, "cpu")
    required_checkpoint = {
        "stage": STAGE,
        "status": "FORMAL_CHECKPOINT",
        "step19d_gate_sha256": sha256_file(args.step19d_gate),
        "autoencoder_sha256": sha256_file(args.autoencoder),
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(checkpoint.get(key) != value for key, value in required_checkpoint.items()):
        raise RuntimeError("Step19E checkpoint contract changed.")
    if checkpoint.get("evidence_hashes") != evidence_hashes:
        raise RuntimeError("Step19E checkpoint evidence chain changed.")
    return checkpoint, summary, contract


@torch.inference_mode()
def sample(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Step19E sample output is non-empty: %s" % args.output_dir)
    verified = verify_inputs(
        args.dataset, args.build_summary, args.dataset_audit,
        args.diagnosis_gate, args.baseline_gate, args.baseline_samples,
    )
    checkpoint, summary, contract = verify_checkpoint(args, verified["evidence_hashes"])
    payload = verified["payload"]
    val_indices = verified["val_indices"]
    device = torch.device(args.device)
    mean, std = low32_normalization(payload, device)
    residual_scale = high64_scale(payload, device)
    model = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    outputs = []
    for start in range(0, len(val_indices), max(1, args.batch_size)):
        selected = val_indices[start:start + max(1, args.batch_size)]
        low = payload["low32_targets"][selected].to(device).float()
        condition = payload["conditions_64"][selected].to(device).float()
        outputs.append((project_q2(model((low - mean) / std, condition)) * residual_scale).cpu())
    predicted = torch.cat(outputs).contiguous()
    true_low = payload["low32_targets"][val_indices].float().contiguous()
    target = payload["high_residual64_targets"][val_indices].float().contiguous()
    condition64 = payload["conditions_64"][val_indices].float().contiguous()
    if tuple(predicted.shape) != (10, 2, 64, 64, 64) or not torch.isfinite(predicted).all():
        raise RuntimeError("Step19E validation sample shape/finite check failed.")
    q2_max = float(torch.nn.functional.avg_pool3d(predicted, 2, 2).abs().max())
    if q2_max >= 1e-5:
        raise RuntimeError("Step19E output left Q2: %.8g" % q2_max)
    subjects = [str(payload["metadata"][index]["subject_id"]) for index in val_indices]
    metadata = [
        {"output_index": pos, "source_index": source, "subject_id": subjects[pos], "split": "val"}
        for pos, source in enumerate(val_indices)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output_path = args.output_dir / "step19e_oracle_validation.pt"
    atomic_torch_save({
        "status": STATUS,
        "stage": STAGE,
        "true_low32": true_low,
        "predicted_high_residual64": predicted,
        "target_high_residual64": target,
        "conditions_64": condition64,
        "metadata": metadata,
        "training_seed": int(contract["seed"]),
        "checkpoint": repo_path(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "run_contract_sha256": sha256_file(args.run_contract),
        "training_summary_sha256": sha256_file(args.training_summary),
        "evidence_hashes": verified["evidence_hashes"],
        "deterministic_output": True,
        "sample_seed": None,
        "q2_constraint_max_abs": q2_max,
        "paired_error_is_valid": True,
        "quality_claim_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }, output_path)
    write_json(args.output_dir / "sampling_summary.json", {
        "status": STATUS,
        "subjects": subjects,
        "subject_count": len(subjects),
        "samples_per_subject": 1,
        "deterministic_output": True,
        "sample_seed": None,
        "sample_payload": repo_path(output_path),
        "sample_payload_sha256": sha256_file(output_path),
        "q2_constraint_max_abs": q2_max,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "quality_claim_authorized": False,
        "next_step": "decoded_mri_non_degradation_audit_against_step16c_and_step19d",
        "test_access_authorized": False,
        "test_used": False,
    })
    print("[done] Step19E validation samples -> %s" % output_path, flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=STEP19C_ROOT / "dataset/step19c_three_scale_latents.pt")
    p.add_argument("--build-summary", type=Path, default=STEP19C_ROOT / "dataset/build_summary.json")
    p.add_argument("--dataset-audit", type=Path, default=STEP19C_ROOT / "audit/dataset_contract/audit_summary.json")
    p.add_argument("--diagnosis-gate", type=Path, default=STEP19C_ROOT / "evaluation/step19c_high64_oracle_diagnostic/HIGH64_ORACLE_VISUAL_DIAGNOSIS.json")
    p.add_argument("--baseline-gate", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json")
    p.add_argument("--baseline-samples", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/samples/step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/stage2_validation_samples.pt")
    p.add_argument("--step19d-gate", type=Path, required=True)
    p.add_argument("--autoencoder", type=Path, default=STEP19C_ROOT.parent / "19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--run-contract", type=Path, required=True)
    p.add_argument("--training-summary", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


if __name__ == "__main__":
    sample(parser().parse_args())
