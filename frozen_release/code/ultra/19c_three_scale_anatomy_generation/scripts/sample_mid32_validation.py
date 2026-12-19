#!/usr/bin/env python3
"""Sample frozen oracle and end-to-end validation panels for a formal Mid32 seed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

from mid32_common import MID32_STAGE, CosineVSchedule, build_model, ddim_v_sample, low16_normalization, residual_scale
from mid32_formal_inputs import verify_formal_inputs
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import atomic_torch_save, downsample_blocks, sha256_file, torch_load_compatible, write_json  # noqa: E402


FORMAL_SEEDS = (20260734, 20260735)
ORACLE_SAMPLE_SEEDS = (20260911, 20260912)
E2E_SAMPLE_SEEDS = (20260911, 20260912, 20260913, 20260914)
DDIM_STEPS = 100
GUIDANCE_SCALE = 1.0


def sample_batches(
    model: torch.nn.Module,
    schedule: CosineVSchedule,
    raw_low16: torch.Tensor,
    condition32: torch.Tensor,
    seed: int,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    residual_rms: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((len(raw_low16), 2, 32, 32, 32), generator=generator, dtype=torch.float32)
    results: List[torch.Tensor] = []
    for start in range(0, len(raw_low16), batch_size):
        stop = min(start + batch_size, len(raw_low16))
        low = raw_low16[start:stop].to(device).float()
        condition = condition32[start:stop].to(device).float()
        normalized_low = (low - low_mean) / low_std
        normalized_residual = ddim_v_sample(
            model, schedule, normalized_low, condition, noise[start:stop].to(device),
            DDIM_STEPS, GUIDANCE_SCALE,
        )
        results.append((normalized_residual * residual_rms).cpu())
    return torch.cat(results, dim=0).contiguous()


def verify_training(args: argparse.Namespace, verified: Dict[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
    summary = load_json(args.training_summary)
    if summary.get("status") != "TRAINING_COMPLETE_REQUIRES_MID32_GENERATION_GATES":
        raise RuntimeError("Mid32 training is incomplete or already represented by another contract.")
    if summary.get("test_used") is not False or summary.get("generation_quality_not_yet_established") is not True:
        raise RuntimeError("Training summary does not preserve the pre-generation quality boundary.")
    checkpoint_hash = sha256_file(args.checkpoint)
    if summary.get("best_checkpoint_sha256") != checkpoint_hash:
        raise RuntimeError("Best checkpoint differs from the training summary.")
    checkpoint = torch_load_compatible(args.checkpoint, "cpu")
    if checkpoint.get("stage") != MID32_STAGE or checkpoint.get("test_used") is not False:
        raise RuntimeError("Checkpoint is not a test-isolated Mid32 model.")
    contract = checkpoint.get("run_contract") or {}
    if contract.get("formal") is not True or int(contract.get("training", {}).get("seed", -1)) != args.training_seed:
        raise RuntimeError("Checkpoint training seed/formal identity mismatch.")
    if args.training_seed not in FORMAL_SEEDS or contract.get("selection", {}).get("test_used") is not False:
        raise RuntimeError("Checkpoint is outside the preregistered two-seed protocol.")
    if contract.get("input_hashes") != verified["hashes"]:
        raise RuntimeError("Checkpoint input evidence differs from the current frozen chain.")
    if contract.get("formal_input_audit_sha256") != sha256_file(args.formal_input_audit):
        raise RuntimeError("Checkpoint formal-input audit identity changed.")
    expected_code = {
        "mid32_common_sha256": sha256_file(Path(__file__).with_name("mid32_common.py")),
        "mid32_formal_inputs_sha256": sha256_file(Path(__file__).with_name("mid32_formal_inputs.py")),
        "trainer_sha256": sha256_file(Path(__file__).with_name("train_mid32_formal.py")),
    }
    if contract.get("implementation_hashes") != expected_code:
        raise RuntimeError("Training implementation changed after checkpoint creation.")
    if int(summary.get("best_epoch", -1)) != int(checkpoint.get("best_epoch", -2)):
        raise RuntimeError("Training summary and checkpoint best epoch differ.")
    return checkpoint, contract


def sample(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Sampling output directory is non-empty: %s" % args.output_dir)
    if args.sample_batch_size < 1:
        raise ValueError("sample_batch_size must be positive.")
    verified = verify_formal_inputs(args.dataset, args.build_summary, args.dataset_audit, args.smoke_audit)
    input_audit = load_json(args.formal_input_audit)
    if input_audit.get("status") != "FORMAL_INPUT_PASS_READY_FOR_MID32_TRAINING" or input_audit.get("flags") != []:
        raise RuntimeError("Formal input audit is not PASS.")
    checkpoint, contract = verify_training(args, verified)
    device = torch.device(args.device)
    model = build_model(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    diffusion = contract["diffusion"]
    schedule = CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))
    payload = verified["payload"]
    val_indices = verified["val_indices"]
    if len(val_indices) != 10:
        raise RuntimeError("Mid32 validation gate requires all ten validation subjects.")
    true_low = payload["low16_targets"][val_indices].float()
    true_mid = payload["mid_residual32_targets"][val_indices].float()
    condition32 = payload["conditions_32"][val_indices].float()
    two_source_low = verified["validation_generated_low"].float()
    e2e_low = torch.stack(
        [two_source_low[:, 0], two_source_low[:, 0], two_source_low[:, 1], two_source_low[:, 1]], dim=1
    ).contiguous()
    low_mean, low_std = low16_normalization(payload, device)
    residual_rms = residual_scale(payload, device)

    oracle: List[torch.Tensor] = []
    for replicate, seed in enumerate(ORACLE_SAMPLE_SEEDS):
        print("[oracle] replicate=%d seed=%d" % (replicate, seed), flush=True)
        oracle.append(sample_batches(model, schedule, true_low, condition32, seed, low_mean, low_std, residual_rms, device, args.sample_batch_size))
    e2e: List[torch.Tensor] = []
    for replicate, seed in enumerate(E2E_SAMPLE_SEEDS):
        print("[end-to-end] replicate=%d seed=%d" % (replicate, seed), flush=True)
        e2e.append(sample_batches(model, schedule, e2e_low[:, replicate], condition32, seed, low_mean, low_std, residual_rms, device, args.sample_batch_size))
    null_condition = condition32.clone()
    null_condition[:, 0:2] = 0
    print("[counterfactual] end-to-end replicate=0 lesion-null", flush=True)
    lesion_null = sample_batches(model, schedule, e2e_low[:, 0], null_condition, E2E_SAMPLE_SEEDS[0], low_mean, low_std, residual_rms, device, args.sample_batch_size)
    oracle_tensor = torch.stack(oracle, dim=1)
    e2e_tensor = torch.stack(e2e, dim=1)
    tensors = (oracle_tensor, e2e_tensor, lesion_null)
    if not all(torch.isfinite(value).all() for value in tensors):
        raise RuntimeError("Mid32 sampling produced NaN/Inf.")
    q_error = max(
        float(downsample_blocks(value.flatten(0, 1) if value.ndim == 6 else value, 2).abs().max())
        for value in tensors
    )
    if q_error >= 1e-5:
        raise RuntimeError("Sampled Mid32 residual left Q2: %.8g" % q_error)
    rows = [
        {"output_index": output_index, "source_index": source_index, "subject_id": str(payload["metadata"][source_index]["subject_id"]), "split": "val"}
        for output_index, source_index in enumerate(val_indices)
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "mid32_validation_samples.pt"
    atomic_torch_save({
        "stage": MID32_STAGE,
        "status": "VALIDATION_SAMPLES_REQUIRE_MID32_ORACLE_AND_END_TO_END_AUDIT",
        "training_seed": args.training_seed,
        "true_low16": true_low,
        "true_mid_residual32": true_mid,
        "oracle_generated_mid_residual32": oracle_tensor,
        "e2e_generated_low16": e2e_low,
        "e2e_generated_mid_residual32": e2e_tensor,
        "e2e_lesion_null_mid_residual32": lesion_null,
        "conditions_32": condition32,
        "metadata": rows,
        "oracle_sample_seeds": list(ORACLE_SAMPLE_SEEDS),
        "e2e_sample_seeds": list(E2E_SAMPLE_SEEDS),
        "e2e_low_sources": [
            {"stage1_training_seed": 20260730, "source_variant": 0, "residual_seed": E2E_SAMPLE_SEEDS[0]},
            {"stage1_training_seed": 20260730, "source_variant": 0, "residual_seed": E2E_SAMPLE_SEEDS[1]},
            {"stage1_training_seed": 20260731, "source_variant": 0, "residual_seed": E2E_SAMPLE_SEEDS[2]},
            {"stage1_training_seed": 20260731, "source_variant": 0, "residual_seed": E2E_SAMPLE_SEEDS[3]},
        ],
        "ddim_steps": DDIM_STEPS, "guidance_scale": GUIDANCE_SCALE,
        "sampler": "deterministic_projected_ddim_v_eta0", "precision": "fp32",
        "checkpoint": repo_path(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "input_hashes": verified["hashes"],
        "implementation_hashes": {
            **contract["implementation_hashes"],
            "sampler_sha256": sha256_file(Path(__file__).resolve()),
        },
        "q2_constraint_max_abs": q_error,
        "random_generated_to_real_paired_error_is_valid": False,
        "official_validation_used": True, "test_access_authorized": False, "test_used": False,
    }, output_path)
    write_json(args.output_dir / "sampling_summary.json", {
        "status": "VALIDATION_SAMPLES_REQUIRE_MID32_ORACLE_AND_END_TO_END_AUDIT",
        "training_seed": args.training_seed,
        "subjects": [row["subject_id"] for row in rows], "subject_count": len(rows),
        "oracle_samples_per_subject": len(ORACLE_SAMPLE_SEEDS),
        "end_to_end_samples_per_subject": len(E2E_SAMPLE_SEEDS),
        "counterfactual_samples_per_subject": 1,
        "oracle_sample_seeds": list(ORACLE_SAMPLE_SEEDS), "e2e_sample_seeds": list(E2E_SAMPLE_SEEDS),
        "ddim_steps": DDIM_STEPS, "guidance_scale": GUIDANCE_SCALE, "precision": "fp32",
        "checkpoint": repo_path(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "sample_payload": repo_path(output_path), "sample_payload_sha256": sha256_file(output_path),
        "q2_constraint_max_abs": q_error, "test_used": False,
        "warning": "Random Mid32 draws are not paired estimates of each real validation target.",
    })
    print("[done] Mid32 validation samples -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Sample a formal Step19C Mid32 validation gate.")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--smoke-audit", type=Path, default=STEP_ROOT / "audit/mid32_smoke/audit_summary.json")
    result.add_argument("--formal-input-audit", type=Path, default=STEP_ROOT / "audit/mid32_formal_inputs/audit_summary.json")
    result.add_argument("--training-seed", type=int, required=True)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--training-summary", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
