#!/usr/bin/env python3
"""Run deterministic Step19D inference on all frozen validation subjects."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from refiner_common import (
    STAGE,
    STEP19C_ROOT,
    STEP_ROOT,
    build_model,
    high64_scale,
    low32_normalization,
    project_q2,
    repo_path,
    verify_inputs,
)

import sys

if str(STEP19C_ROOT.parent / "19b_external_anatomy_generation/scripts") not in sys.path:
    sys.path.insert(0, str(STEP19C_ROOT.parent / "19b_external_anatomy_generation/scripts"))

from common import atomic_torch_save, sha256_file, torch_load_compatible, write_json  # noqa: E402


STATUS = "STEP19D_DETERMINISTIC_ORACLE_SAMPLES_REQUIRE_NONDEGRADATION_AUDIT"


def verify_checkpoint(args: argparse.Namespace, evidence_hashes):
    summary = json_load(args.training_summary)
    contract = json_load(args.run_contract)
    if summary.get("status") != "STEP19D_ORACLE_TRAINING_COMPLETE_REQUIRES_VALIDATION":
        raise RuntimeError("Step19D training summary is not formal and complete.")
    if contract.get("stage") != STAGE or contract.get("formal") is not True:
        raise RuntimeError("Step19D run contract is not formal.")
    if contract.get("stochastic_sampling") is not False or contract.get("test_used") is not False:
        raise RuntimeError("Step19D run contract changed its deterministic/test boundary.")
    if contract.get("evidence_hashes") != evidence_hashes:
        raise RuntimeError("Step19D evidence chain changed after training.")
    if summary.get("best_checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError("Step19D best checkpoint differs from training summary.")
    checkpoint = torch_load_compatible(args.checkpoint, "cpu")
    if checkpoint.get("stage") != STAGE or checkpoint.get("status") != "FORMAL_CHECKPOINT":
        raise RuntimeError("Checkpoint is not a formal Step19D checkpoint.")
    if checkpoint.get("evidence_hashes") != evidence_hashes or checkpoint.get("test_used") is not False:
        raise RuntimeError("Checkpoint evidence/test contract changed.")
    return checkpoint, summary, contract


def json_load(path: Path):
    import json

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected JSON object: %s" % path)
    return value


@torch.inference_mode()
def sample(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Step19D sample output is non-empty: %s" % args.output_dir)
    verified = verify_inputs(
        args.dataset,
        args.build_summary,
        args.dataset_audit,
        args.diagnosis_gate,
        args.baseline_gate,
        args.baseline_samples,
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
    batch_size = max(1, args.batch_size)
    for start in range(0, len(val_indices), batch_size):
        selected = val_indices[start : start + batch_size]
        low = payload["low32_targets"][selected].to(device).float()
        condition = payload["conditions_64"][selected].to(device).float()
        prediction = model((low - mean) / std, condition)
        outputs.append(project_q2(prediction).cpu() * residual_scale.cpu())
    predicted = torch.cat(outputs, dim=0).contiguous()
    true_low = payload["low32_targets"][val_indices].float().contiguous()
    target = payload["high_residual64_targets"][val_indices].float().contiguous()
    condition64 = payload["conditions_64"][val_indices].float().contiguous()
    if tuple(predicted.shape) != (10, 2, 64, 64, 64) or not torch.isfinite(predicted).all():
        raise RuntimeError("Step19D predicted residual shape/finite check failed.")
    q2_max = float(torch.nn.functional.avg_pool3d(predicted, 2, 2).abs().max())
    if q2_max >= 1e-5:
        raise RuntimeError("Step19D output left Q2: %.8g" % q2_max)
    subjects = [str(payload["metadata"][index]["subject_id"]) for index in val_indices]
    metadata = [
        {"output_index": position, "source_index": source, "subject_id": subjects[position], "split": "val"}
        for position, source in enumerate(val_indices)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output_path = args.output_dir / "step19d_oracle_validation.pt"
    atomic_torch_save(
        {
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
        },
        output_path,
    )
    write_json(
        args.output_dir / "sampling_summary.json",
        {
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
            "next_step": "decoded_mri_non_degradation_audit_against_step16c",
            "test_access_authorized": False,
            "test_used": False,
        },
    )
    print("[done] Step19D deterministic oracle samples -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP19C_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP19C_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP19C_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--diagnosis-gate", type=Path, default=STEP19C_ROOT / "evaluation/step19c_high64_oracle_diagnostic/HIGH64_ORACLE_VISUAL_DIAGNOSIS.json")
    result.add_argument("--baseline-gate", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json")
    result.add_argument("--baseline-samples", type=Path, default=STEP19C_ROOT.parent / "16c_multiscale_latent_diffusion/samples/step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/stage2_validation_samples.pt")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--run-contract", type=Path, required=True)
    result.add_argument("--training-summary", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
