#!/usr/bin/env python3
"""Generate the frozen Stage 2 oracle and end-to-end validation panel."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch

from common import atomic_torch_save, downsample_blocks, sha256_file, torch_load_compatible, write_json
from stage1_common import CosineVSchedule, low_normalization, normalize_low
from stage2_common import (
    STAGE2_DDIM_STEPS,
    STAGE2_E2E_SAMPLE_SEEDS,
    STAGE2_GUIDANCE_SCALE,
    STAGE2_NAME,
    STAGE2_ORACLE_SAMPLE_SEEDS,
    STAGE2_TRAINING_SEEDS,
    build_model,
    denormalize_residual,
    residual_ddim_v_sample,
    residual_scale,
)
from train_stage2_residual import add_input_arguments, verify_stage2_inputs_from_args


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
ARCHIVED_BASE24_TRAIN_SHA256 = "9120FCFB318DB4D2C15BA20C64871808CF05B8D40A81A9E52732E0B322AF6AB1"


def expected_training_implementation(
    contract: Dict[str, Any], allow_archived_base24: bool
) -> Dict[str, str]:
    current = {
        "stage2_common_sha256": sha256_file(HERE / "stage2_common.py"),
        "train_stage2_residual_sha256": sha256_file(HERE / "train_stage2_residual.py"),
    }
    observed = contract.get("implementation_hashes")
    if observed == current:
        return current
    archived = {
        "stage2_common_sha256": "7CC3B4D29E5C46F7ECFE664DA51F911261729B958D5EA1F6007CA3FA7F7159AF",
        "train_stage2_residual_sha256": ARCHIVED_BASE24_TRAIN_SHA256,
    }
    model = contract.get("model_config") or {}
    training = contract.get("training") or {}
    valid_archive = (
        allow_archived_base24
        and observed == archived
        and contract.get("formal") is True
        and int(model.get("base_channels", -1)) == 24
        and int(training.get("seed", -1)) == 20260732
        and int(training.get("epochs", -1)) == 400
        and int(training.get("batch_size", -1)) == 1
        and int(training.get("gradient_accumulation_steps", -1)) == 4
        and training.get("test_used", False) is False
        and contract.get("test_used", False) is False
    )
    if not valid_archive:
        raise RuntimeError(
            "Stage 2 training code changed after checkpoint creation. The only compatibility "
            "exception is the exact archived base24/seed20260732 ablation contract."
        )
    return archived


def sample_batches(
    model: torch.nn.Module,
    schedule: CosineVSchedule,
    raw_low: torch.Tensor,
    condition64: torch.Tensor,
    seed: int,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    residual_rms: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    raw_noise = torch.randn((len(raw_low), 2, 64, 64, 64), generator=generator, dtype=torch.float32)
    results: List[torch.Tensor] = []
    for start in range(0, len(raw_low), args.sample_batch_size):
        stop = min(start + args.sample_batch_size, len(raw_low))
        low = raw_low[start:stop].to(device).float()
        condition = condition64[start:stop].to(device).float()
        noise = raw_noise[start:stop].to(device)
        low_normalized = normalize_low(low, low_mean, low_std)
        generated = residual_ddim_v_sample(
            model, schedule, low_normalized, condition, noise,
            args.ddim_steps, args.guidance_scale, args.amp,
        )
        results.append(generated.cpu())
    normalized = torch.cat(results, dim=0)
    return denormalize_residual(normalized, residual_rms.cpu())


def sample(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Sampling output directory is non-empty; choose a new directory: %s" % args.output_dir)
    if args.formal:
        if args.ddim_steps != STAGE2_DDIM_STEPS or args.guidance_scale != STAGE2_GUIDANCE_SCALE or args.amp:
            raise ValueError("Formal Stage 2 gate sampling is frozen to DDIM100, CFG1.0 and FP32.")
    if args.sample_batch_size < 1:
        raise ValueError("sample_batch_size must be positive.")
    device = torch.device(args.device)
    verified = verify_stage2_inputs_from_args(args)
    checkpoint = torch_load_compatible(args.checkpoint, device)
    if checkpoint.get("stage") != STAGE2_NAME or checkpoint.get("test_used") is not False:
        raise RuntimeError("Checkpoint is not a test-isolated Stage 2 model.")
    contract = checkpoint.get("run_contract") or {}
    if contract.get("formal") is not True or int(contract.get("training", {}).get("seed", -1)) not in STAGE2_TRAINING_SEEDS:
        raise RuntimeError("Formal sampling requires a registered Stage 2 training seed.")
    if contract.get("input_hashes") != verified["stage2_input_hashes"]:
        raise RuntimeError("Checkpoint Stage 2 input evidence differs from the current chain.")
    expected_training_code = expected_training_implementation(
        contract, args.allow_archived_base24
    )
    if contract.get("selection", {}).get("test_used") is not False:
        raise RuntimeError("Stage 2 checkpoint does not prove test isolation.")
    model = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    diffusion = contract["diffusion"]
    schedule = CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))
    payload = verified["payload"]
    metadata = payload["metadata"]
    val_indices = [int(value) for value in payload["split_indices"]["val"]]
    if len(val_indices) != 10:
        raise RuntimeError("Stage 2 gate must cover all ten validation subjects.")
    true_low = payload["low_targets"][val_indices].float()
    condition64 = payload["conditions_64"][val_indices].float()
    sample_a, sample_b = verified["stage1_validation_samples"]
    e2e_low = torch.stack([
        sample_a["generated_low"][:, 0], sample_a["generated_low"][:, 1],
        sample_b["generated_low"][:, 0], sample_b["generated_low"][:, 1],
    ], dim=1).float()
    low_mean, low_std = low_normalization(payload, device)
    residual_rms = residual_scale(payload, device)
    oracle_residuals: List[torch.Tensor] = []
    for replicate, seed in enumerate(STAGE2_ORACLE_SAMPLE_SEEDS):
        print("[oracle] replicate=%d seed=%d" % (replicate, seed), flush=True)
        oracle_residuals.append(sample_batches(
            model, schedule, true_low, condition64, seed, low_mean, low_std,
            residual_rms, device, args,
        ))
    e2e_residuals: List[torch.Tensor] = []
    for replicate, seed in enumerate(STAGE2_E2E_SAMPLE_SEEDS):
        print("[end-to-end] replicate=%d seed=%d" % (replicate, seed), flush=True)
        e2e_residuals.append(sample_batches(
            model, schedule, e2e_low[:, replicate], condition64, seed,
            low_mean, low_std, residual_rms, device, args,
        ))
    null_condition = condition64.clone()
    null_condition[:, 0:2] = 0
    print("[counterfactual] end-to-end replicate=0 lesion-null", flush=True)
    lesion_null_residual = sample_batches(
        model, schedule, e2e_low[:, 0], null_condition, STAGE2_E2E_SAMPLE_SEEDS[0],
        low_mean, low_std, residual_rms, device, args,
    )
    oracle_tensor = torch.stack(oracle_residuals, dim=1)
    e2e_tensor = torch.stack(e2e_residuals, dim=1)
    tensors = (oracle_tensor, e2e_tensor, lesion_null_residual)
    if not all(torch.isfinite(value).all() for value in tensors):
        raise RuntimeError("Stage 2 sampling produced NaN/Inf.")
    q_error = max(float(downsample_blocks(value.flatten(0, 1) if value.ndim == 6 else value).abs().max()) for value in tensors)
    if q_error >= 1e-5:
        raise RuntimeError("Stage 2 sampled residual left the Q subspace: %.8g" % q_error)
    rows: List[Dict[str, Any]] = []
    for output_index, source_index in enumerate(val_indices):
        rows.append({
            "output_index": output_index, "source_index": source_index,
            "subject_id": str(metadata[source_index]["subject_id"]), "split": "val",
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "stage2_validation_samples.pt"
    atomic_torch_save({
        "stage": STAGE2_NAME,
        "status": "VALIDATION_SAMPLES_REQUIRE_ORACLE_AND_END_TO_END_AUDIT",
        "oracle_true_low": true_low,
        "oracle_generated_residual": oracle_tensor,
        "e2e_generated_low": e2e_low,
        "e2e_generated_residual": e2e_tensor,
        "e2e_lesion_null_residual": lesion_null_residual,
        "conditions_64": condition64,
        "metadata": rows,
        "oracle_sample_seeds": list(STAGE2_ORACLE_SAMPLE_SEEDS),
        "e2e_sample_seeds": list(STAGE2_E2E_SAMPLE_SEEDS),
        "e2e_low_sources": [
            {"stage1_training_seed": 20260730, "stage1_sample_index": 0},
            {"stage1_training_seed": 20260730, "stage1_sample_index": 1},
            {"stage1_training_seed": 20260731, "stage1_sample_index": 0},
            {"stage1_training_seed": 20260731, "stage1_sample_index": 1},
        ],
        "ddim_steps": args.ddim_steps, "guidance_scale": args.guidance_scale,
        "sampler": "deterministic_projected_ddim_v_eta0", "precision": "fp32",
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "input_hashes": verified["stage2_input_hashes"],
        "implementation_hashes": {
            **expected_training_code,
            "sample_stage2_validation_sha256": sha256_file(Path(__file__).resolve()),
        },
        "q_constraint_max_abs": q_error,
        "random_generated_to_real_paired_error_is_valid": False,
        "official_validation_used": True, "test_access_authorized": False, "test_used": False,
    }, output_path)
    write_json(args.output_dir / "sampling_summary.json", {
        "status": "VALIDATION_SAMPLES_REQUIRE_ORACLE_AND_END_TO_END_AUDIT",
        "subjects": [row["subject_id"] for row in rows], "subject_count": 10,
        "oracle_samples_per_subject": 2, "end_to_end_samples_per_subject": 4,
        "counterfactual_samples_per_subject": 1,
        "oracle_sample_seeds": list(STAGE2_ORACLE_SAMPLE_SEEDS),
        "e2e_sample_seeds": list(STAGE2_E2E_SAMPLE_SEEDS),
        "ddim_steps": args.ddim_steps, "guidance_scale": args.guidance_scale, "precision": "fp32",
        "checkpoint": args.checkpoint, "checkpoint_sha256": sha256_file(args.checkpoint),
        "sample_payload": output_path, "sample_payload_sha256": sha256_file(output_path),
        "q_constraint_max_abs": q_error, "test_used": False,
        "warning": "Random residual/full-image draws are not paired estimates of each real validation image.",
    })
    print("[done] Stage 2 validation samples -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/19b_external_anatomy_generation"
    result = argparse.ArgumentParser(description="Sample Stage 2 oracle and end-to-end validation gates.")
    add_input_arguments(result, root)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--formal", action="store_true")
    result.add_argument("--ddim-steps", type=int, default=STAGE2_DDIM_STEPS)
    result.add_argument("--guidance-scale", type=float, default=STAGE2_GUIDANCE_SCALE)
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=False)
    result.add_argument("--allow-archived-base24", action="store_true", default=False)
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
