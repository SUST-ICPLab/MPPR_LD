#!/usr/bin/env python3
"""Sample frozen High64 models from true-low32 validation anatomy."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import List

import torch

from high64_common import CosineVSchedule, build_model, high_scale, low32_normalization
from sample_high64_full_validation import (
    COSINE_OFFSET,
    DIFFUSION_TIMESTEPS,
    GUIDANCE_SCALE,
    HIGH64_SAMPLE_SEEDS,
    HIGH64_SEEDS,
    DDIM_STEPS,
    sample_batches,
    verify_high64_checkpoint,
)
from three_scale_common import STEP_ROOT, load_json, repo_path
from train_high64_formal import verify_inputs

import sys

if str(STEP_ROOT.parent / "19b_external_anatomy_generation/scripts") not in sys.path:
    sys.path.insert(0, str(STEP_ROOT.parent / "19b_external_anatomy_generation/scripts"))

from common import atomic_torch_save, downsample_blocks, sha256_file, write_json  # noqa: E402


STATUS = "HIGH64_ORACLE_TRUE_LOW32_SAMPLES_REQUIRE_COMPARISON_AUDIT"


def verify_authorization(args: argparse.Namespace):
    stability = load_json(args.stability_summary)
    full_audit = load_json(args.full_audit_summary)
    visual_gate = load_json(args.full_visual_gate)
    full_sampling = load_json(args.full_sampling_summary)
    if stability.get("status") != "HIGH64_TWO_SEED_STABILITY_PASS_READY_FOR_FULL_DECODE_VALIDATION" or stability.get("flags") != []:
        raise RuntimeError("Two-seed stability audit is not PASS.")
    if stability.get("test_used") is not False:
        raise RuntimeError("Two-seed stability audit used test data.")
    if full_audit.get("status") != "NUMERIC_PASS_REQUIRES_HIGH64_FULL_VISUAL_REVIEW" or full_audit.get("flags") != []:
        raise RuntimeError("Full validation numeric audit is not PASS.")
    if full_audit.get("quality_claim_authorized") is not False or full_audit.get("test_used") is not False:
        raise RuntimeError("Full validation numeric audit overstepped its evidence.")
    if visual_gate.get("status") != "FAIL" or visual_gate.get("oracle_diagnostic_authorized") is not True:
        raise RuntimeError("Oracle diagnostic requires the explicit High64 full visual FAIL gate.")
    if visual_gate.get("test_used") is not False:
        raise RuntimeError("High64 visual gate used test data.")
    full_hash = sha256_file(args.full_sample_payload)
    if full_sampling.get("sample_payload_sha256") != full_hash or full_audit.get("sample_payload_sha256") != full_hash:
        raise RuntimeError("Full-chain sample evidence changed before oracle diagnosis.")
    if visual_gate.get("sample_payload_sha256") != full_hash:
        raise RuntimeError("Visual FAIL gate is not bound to the current full-chain samples.")
    return stability, full_hash


@torch.inference_mode()
def sample(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Oracle output directory is non-empty: %s" % args.output_dir)
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive.")
    stability, full_hash = verify_authorization(args)
    payload, _, _, val_indices, dataset_hash, oof_hash, gate_hash = verify_inputs(args)
    if len(val_indices) != 10:
        raise RuntimeError("Oracle diagnostic requires all ten validation subjects.")
    true_low32 = payload["low32_targets"][val_indices].float().contiguous()
    condition64 = payload["conditions_64"][val_indices].float().contiguous()
    subjects = [str(payload["metadata"][index]["subject_id"]) for index in val_indices]
    if tuple(true_low32.shape) != (10, 2, 32, 32, 32):
        raise RuntimeError("True-low32 validation shape changed.")

    device = torch.device(args.device)
    mean, std = low32_normalization(payload, device)
    scale = high_scale(payload, device)
    schedule = CosineVSchedule(DIFFUSION_TIMESTEPS, device, COSINE_OFFSET)
    generated_by_model: List[torch.Tensor] = []
    checkpoint_rows = []
    for seed, checkpoint_path, contract_path, audit_path in zip(HIGH64_SEEDS, args.checkpoints, args.run_contracts, args.audit_summaries):
        checkpoint, contract, checkpoint_hash = verify_high64_checkpoint(
            checkpoint_path, contract_path, audit_path, seed, stability,
        )
        model = build_model(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["ema_model_state"], strict=True)
        model.eval().requires_grad_(False)
        replicates = []
        for replicate, sample_seed in enumerate(HIGH64_SAMPLE_SEEDS):
            print("[oracle-high64] model_seed=%d replicate=%d sample_seed=%d" % (seed, replicate, sample_seed), flush=True)
            replicates.append(sample_batches(
                model, schedule, true_low32, condition64, sample_seed,
                mean, std, scale, device, args.batch_size,
            ))
        generated_by_model.append(torch.stack(replicates, dim=1))
        checkpoint_rows.append({
            "training_seed": seed,
            "checkpoint": repo_path(checkpoint_path),
            "checkpoint_sha256": checkpoint_hash,
            "run_contract": repo_path(contract_path),
            "run_contract_sha256": sha256_file(contract_path),
            "independent_audit": repo_path(audit_path),
            "independent_audit_sha256": sha256_file(audit_path),
            "best_epoch": int(checkpoint["epoch"]),
        })
        del model, checkpoint
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    generated = torch.stack(generated_by_model, dim=1).contiguous()
    if tuple(generated.shape) != (10, 2, 2, 2, 64, 64, 64) or not torch.isfinite(generated).all():
        raise RuntimeError("Oracle High64 output shape/finite contract failed.")
    q2_max = float(downsample_blocks(generated.flatten(0, 2), 2).abs().max())
    if q2_max >= 1e-5:
        raise RuntimeError("Oracle High64 residual left Q2: %.8g" % q2_max)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "high64_oracle_true_low32_samples.pt"
    metadata = [
        {"output_index": position, "source_index": source, "subject_id": subjects[position], "split": "val"}
        for position, source in enumerate(val_indices)
    ]
    atomic_torch_save({
        "status": STATUS,
        "diagnostic": "true_low32_to_high64_to_mri",
        "true_low32": true_low32,
        "oracle_high_residual64": generated,
        "conditions_64": condition64,
        "metadata": metadata,
        "high64_training_seeds": list(HIGH64_SEEDS),
        "high64_sample_seeds": list(HIGH64_SAMPLE_SEEDS),
        "checkpoints": checkpoint_rows,
        "ddim_steps": DDIM_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "precision": "fp32",
        "q2_constraint_max_abs": q2_max,
        "dataset_sha256": dataset_hash,
        "mid32_oof_sha256": oof_hash,
        "mid32_oof_gate_sha256": gate_hash,
        "full_chain_sample_payload_sha256": full_hash,
        "full_visual_gate_sha256": sha256_file(args.full_visual_gate),
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }, output_path)
    write_json(args.output_dir / "sampling_summary.json", {
        "status": STATUS,
        "subject_count": 10,
        "subjects": subjects,
        "samples_per_subject": 4,
        "sample_payload": repo_path(output_path),
        "sample_payload_sha256": sha256_file(output_path),
        "q2_constraint_max_abs": q2_max,
        "full_chain_sample_payload_sha256": full_hash,
        "full_visual_gate_sha256": sha256_file(args.full_visual_gate),
        "official_validation_used": True,
        "test_used": False,
        "warning": "Oracle true-low32 samples diagnose High64 capacity; they are not paired reconstructions of the real validation MRI.",
    })
    print("[done] High64 oracle true-low32 samples -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--mid32-oof", type=Path, default=STEP_ROOT / "oof/step19c_mid32_crossfit_v1/mid32_train_oof_low32.pt")
    result.add_argument("--mid32-oof-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_mid32_crossfit_oof_gate/MID32_OOF_VISUAL_GATE.json")
    result.add_argument("--stability-summary", type=Path, default=STEP_ROOT / "audit/high64_two_seed_stability/stability_summary.json")
    result.add_argument("--full-audit-summary", type=Path, default=STEP_ROOT / "evaluation/step19c_high64_two_seed_full_val_gate/high64_full_audit_summary.json")
    result.add_argument("--full-visual-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_high64_two_seed_full_val_gate/HIGH64_FULL_VISUAL_GATE.json")
    result.add_argument("--full-sampling-summary", type=Path, default=STEP_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0/sampling_summary.json")
    result.add_argument("--full-sample-payload", type=Path, default=STEP_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0/high64_full_validation_samples.pt")
    result.add_argument("--checkpoints", type=Path, nargs=2, default=[STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260736/checkpoints/best.pt", STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260737/checkpoints/best.pt"])
    result.add_argument("--run-contracts", type=Path, nargs=2, default=[STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260736/run_contract.json", STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260737/run_contract.json"])
    result.add_argument("--audit-summaries", type=Path, nargs=2, default=[STEP_ROOT / "audit/high64_formal_seed20260736/audit_summary.json", STEP_ROOT / "audit/high64_formal_seed20260737/audit_summary.json"])
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "samples/step19c_high64_oracle_true_low32_ddim100_g1p0")
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
