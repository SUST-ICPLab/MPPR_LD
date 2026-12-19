#!/usr/bin/env python3
"""Generate two-seed High64 validation latents from frozen generated-low32 inputs."""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

from high64_common import CosineVSchedule, HIGH64_STAGE, build_model, ddim_v_sample, high_scale, low32_normalization
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json, repo_path
from train_high64_formal import verify_inputs

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import atomic_torch_save, downsample_blocks, sha256_file, torch_load_compatible, upsample_blocks, write_json  # noqa: E402


HIGH64_SEEDS = (20260736, 20260737)
MID32_REPLICATES = (0, 2)
HIGH64_SAMPLE_SEEDS = (20260921, 20260922)
DDIM_STEPS = 100
GUIDANCE_SCALE = 1.0
DIFFUSION_TIMESTEPS = 1000
COSINE_OFFSET = 0.008
STATUS = "HIGH64_FULL_VALIDATION_SAMPLES_REQUIRE_NUMERIC_AND_VISUAL_AUDIT"


@torch.inference_mode()
def sample_batches(model, schedule, low32, condition64, seed, mean, std, scale, device, batch_size):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((len(low32), 2, 64, 64, 64), generator=generator, dtype=torch.float32)
    output: List[torch.Tensor] = []
    for start in range(0, len(low32), batch_size):
        stop = min(start + batch_size, len(low32))
        normalized_low = (low32[start:stop].to(device).float() - mean) / std
        generated = ddim_v_sample(
            model, schedule, normalized_low, condition64[start:stop].to(device).float(),
            noise[start:stop].to(device), DDIM_STEPS, GUIDANCE_SCALE,
        )
        output.append((generated * scale).cpu())
    return torch.cat(output).contiguous()


def verify_mid32_samples(args, payload, val_indices):
    summary = load_json(args.mid32_sampling_summary)
    if summary.get("sample_payload_sha256") != sha256_file(args.mid32_samples) or summary.get("test_used") is not False:
        raise RuntimeError("Mid32 validation sample receipt is stale or used test data.")
    samples = torch_load_compatible(args.mid32_samples, "cpu")
    required = {
        "status": "VALIDATION_SAMPLES_REQUIRE_MID32_ORACLE_AND_END_TO_END_AUDIT",
        "training_seed": 20260734,
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
    }
    if any(samples.get(key) != value for key, value in required.items()):
        raise RuntimeError("Mid32 validation sample contract changed.")
    low16 = samples.get("e2e_generated_low16")
    mid = samples.get("e2e_generated_mid_residual32")
    if tuple(low16.shape) != (10, 4, 2, 16, 16, 16) or tuple(mid.shape) != (10, 4, 2, 32, 32, 32):
        raise RuntimeError("Mid32 end-to-end validation shapes changed.")
    if not torch.isfinite(low16).all() or not torch.isfinite(mid).all():
        raise RuntimeError("Mid32 end-to-end validation samples contain NaN/Inf.")
    subjects = [str(payload["metadata"][index]["subject_id"]) for index in val_indices]
    if [str(row.get("subject_id")) for row in samples.get("metadata", [])] != subjects:
        raise RuntimeError("Mid32 validation subjects differ from the frozen validation split.")
    selected_low = low16[:, MID32_REPLICATES].float()
    selected_mid = mid[:, MID32_REPLICATES].float()
    low32 = upsample_blocks(selected_low.flatten(0, 1), 2).reshape(10, 2, 2, 32, 32, 32) + selected_mid
    return samples, low32.contiguous(), subjects


def verify_high64_checkpoint(checkpoint_path, contract_path, audit_path, seed, stability):
    contract = load_json(contract_path)
    audit = load_json(audit_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    rows = {int(row["seed"]): row for row in stability.get("seed_metrics", [])}
    if seed not in rows or rows[seed].get("run_contract_sha256") != sha256_file(contract_path):
        raise RuntimeError("High64 stability receipt does not bind seed %d." % seed)
    if audit.get("flags") != [] or not str(audit.get("status", "")).startswith("HIGH64_FORMAL_TRAINING_AUDIT_PASS"):
        raise RuntimeError("High64 seed %d independent audit is not PASS." % seed)
    if checkpoint_hash != (audit.get("actual_sha256") or {}).get("best_checkpoint_sha256"):
        raise RuntimeError("High64 seed %d best checkpoint changed after audit." % seed)
    checkpoint = torch_load_compatible(checkpoint_path, "cpu")
    if contract.get("seed") != seed or checkpoint.get("stage") != HIGH64_STAGE or checkpoint.get("test_used") is not False:
        raise RuntimeError("High64 seed/checkpoint identity mismatch.")
    for key in ("dataset_sha256", "mid32_oof_sha256", "mid32_oof_gate_sha256", "model_config"):
        if checkpoint.get(key) != contract.get(key):
            raise RuntimeError("High64 checkpoint binding mismatch: %s" % key)
    return checkpoint, contract, checkpoint_hash


def sample(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Sampling output directory is non-empty: %s" % args.output_dir)
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive.")
    stability = load_json(args.stability_summary)
    if stability.get("status") != "HIGH64_TWO_SEED_STABILITY_PASS_READY_FOR_FULL_DECODE_VALIDATION" or stability.get("flags") != []:
        raise RuntimeError("Two-seed stability audit does not authorize full validation decode.")
    if stability.get("full_decode_validation_authorized") is not True or stability.get("test_used") is not False:
        raise RuntimeError("Two-seed stability receipt overstepped the test boundary.")
    mid32_gate = load_json(args.mid32_visual_gate)
    if mid32_gate.get("status") != "FAIL" or mid32_gate.get("quality_claim_authorized") is not False or mid32_gate.get("test_used") is not False:
        raise RuntimeError("Expected the frozen, disclosed Mid32 intermediate visual FAIL gate.")

    payload, _, _, val_indices, dataset_hash, oof_hash, gate_hash = verify_inputs(args)
    if len(val_indices) != 10:
        raise RuntimeError("Full High64 validation requires all ten validation subjects.")
    _, low32, subjects = verify_mid32_samples(args, payload, val_indices)
    condition64 = payload["conditions_64"][val_indices].float().contiguous()
    if tuple(low32.shape) != (10, 2, 2, 32, 32, 32) or tuple(condition64.shape) != (10, 3, 64, 64, 64):
        raise RuntimeError("Full validation conditioning shapes changed.")

    device = torch.device(args.device)
    mean, std = low32_normalization(payload, device)
    scale = high_scale(payload, device)
    schedules = CosineVSchedule(DIFFUSION_TIMESTEPS, device, COSINE_OFFSET)
    generated_by_model: List[torch.Tensor] = []
    null_by_model: List[torch.Tensor] = []
    checkpoint_rows = []
    for model_index, (seed, checkpoint_path, contract_path, audit_path) in enumerate(zip(HIGH64_SEEDS, args.checkpoints, args.run_contracts, args.audit_summaries)):
        checkpoint, contract, checkpoint_hash = verify_high64_checkpoint(checkpoint_path, contract_path, audit_path, seed, stability)
        model = build_model(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["ema_model_state"], strict=True)
        model.eval().requires_grad_(False)
        replicates = []
        for replicate, sample_seed in enumerate(HIGH64_SAMPLE_SEEDS):
            print("[high64] model_seed=%d replicate=%d sample_seed=%d" % (seed, replicate, sample_seed), flush=True)
            replicates.append(sample_batches(model, schedules, low32[:, replicate], condition64, sample_seed, mean, std, scale, device, args.batch_size))
        generated_by_model.append(torch.stack(replicates, dim=1))
        null_condition = condition64.clone(); null_condition[:, 0:2] = 0
        print("[high64-null] model_seed=%d replicate=0 sample_seed=%d" % (seed, HIGH64_SAMPLE_SEEDS[0]), flush=True)
        null_by_model.append(sample_batches(model, schedules, low32[:, 0], null_condition, HIGH64_SAMPLE_SEEDS[0], mean, std, scale, device, args.batch_size))
        checkpoint_rows.append({
            "training_seed": seed,
            "checkpoint": repo_path(checkpoint_path),
            "checkpoint_sha256": checkpoint_hash,
            "run_contract": repo_path(contract_path),
            "run_contract_sha256": sha256_file(contract_path),
            "independent_audit": repo_path(audit_path),
            "independent_audit_sha256": sha256_file(audit_path),
            "best_epoch": int(checkpoint["epoch"]),
            "model_config": contract["model_config"],
        })
        del model, checkpoint
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    generated = torch.stack(generated_by_model, dim=1).contiguous()
    lesion_null = torch.stack(null_by_model, dim=1).contiguous()
    if tuple(generated.shape) != (10, 2, 2, 2, 64, 64, 64) or tuple(lesion_null.shape) != (10, 2, 2, 64, 64, 64):
        raise RuntimeError("Generated High64 output shapes changed.")
    if not torch.isfinite(generated).all() or not torch.isfinite(lesion_null).all():
        raise RuntimeError("High64 sampling produced NaN/Inf.")
    q2_max = max(float(downsample_blocks(generated.flatten(0, 2), 2).abs().max()), float(downsample_blocks(lesion_null.flatten(0, 1), 2).abs().max()))
    if q2_max >= 1e-5:
        raise RuntimeError("Generated High64 residual left Q2: %.8g" % q2_max)

    rows = [{"output_index": i, "source_index": source, "subject_id": subjects[i], "split": "val"} for i, source in enumerate(val_indices)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "high64_full_validation_samples.pt"
    atomic_torch_save({
        "stage": HIGH64_STAGE,
        "status": STATUS,
        "high64_training_seeds": list(HIGH64_SEEDS),
        "selected_mid32_replicates": list(MID32_REPLICATES),
        "high64_sample_seeds": list(HIGH64_SAMPLE_SEEDS),
        "generated_low32": low32,
        "generated_high_residual64": generated,
        "lesion_null_high_residual64": lesion_null,
        "conditions_64": condition64,
        "metadata": rows,
        "checkpoints": checkpoint_rows,
        "ddim_steps": DDIM_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "diffusion_timesteps": DIFFUSION_TIMESTEPS,
        "cosine_offset": COSINE_OFFSET,
        "precision": "fp32",
        "sampler": "deterministic_projected_ddim_v_eta0",
        "dataset_sha256": dataset_hash,
        "mid32_oof_sha256": oof_hash,
        "mid32_oof_gate_sha256": gate_hash,
        "mid32_validation_samples_sha256": sha256_file(args.mid32_samples),
        "mid32_visual_gate_sha256": sha256_file(args.mid32_visual_gate),
        "mid32_intermediate_visual_gate_status": "FAIL",
        "two_seed_stability_sha256": sha256_file(args.stability_summary),
        "q2_constraint_max_abs": q2_max,
        "official_validation_used": True,
        "test_access_authorized": False,
        "test_used": False,
        "random_generated_to_real_paired_error_is_valid": False,
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }, output_path)
    write_json(args.output_dir / "sampling_summary.json", {
        "status": STATUS,
        "subjects": subjects,
        "subject_count": len(subjects),
        "high64_training_seeds": list(HIGH64_SEEDS),
        "selected_mid32_replicates": list(MID32_REPLICATES),
        "high64_sample_seeds": list(HIGH64_SAMPLE_SEEDS),
        "samples_per_subject": 4,
        "sample_payload": repo_path(output_path),
        "sample_payload_sha256": sha256_file(output_path),
        "q2_constraint_max_abs": q2_max,
        "mid32_intermediate_visual_gate_status": "FAIL",
        "official_validation_used": True,
        "test_used": False,
        "warning": "Random full-chain draws are not paired reconstructions of individual validation targets.",
    })
    print("[done] High64 full validation samples -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Sample two audited High64 seeds on frozen generated-low32 validation inputs.")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--mid32-oof", type=Path, default=STEP_ROOT / "oof/step19c_mid32_crossfit_v1/mid32_train_oof_low32.pt")
    result.add_argument("--mid32-oof-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_mid32_crossfit_oof_gate/MID32_OOF_VISUAL_GATE.json")
    result.add_argument("--stability-summary", type=Path, default=STEP_ROOT / "audit/high64_two_seed_stability/stability_summary.json")
    result.add_argument("--mid32-samples", type=Path, default=STEP_ROOT / "samples/step19c_mid32_q2_seed20260734_val_ddim100_g1p0/mid32_validation_samples.pt")
    result.add_argument("--mid32-sampling-summary", type=Path, default=STEP_ROOT / "samples/step19c_mid32_q2_seed20260734_val_ddim100_g1p0/sampling_summary.json")
    result.add_argument("--mid32-visual-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_mid32_q2_seed20260734_val_gate/MID32_VISUAL_GATE.json")
    result.add_argument("--checkpoints", type=Path, nargs=2, default=[STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260736/checkpoints/best.pt", STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260737/checkpoints/best.pt"])
    result.add_argument("--run-contracts", type=Path, nargs=2, default=[STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260736/run_contract.json", STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260737/run_contract.json"])
    result.add_argument("--audit-summaries", type=Path, nargs=2, default=[STEP_ROOT / "audit/high64_formal_seed20260736/audit_summary.json", STEP_ROOT / "audit/high64_formal_seed20260737/audit_summary.json"])
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "samples/step19c_high64_two_seed_full_val_ddim100_g1p0")
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
