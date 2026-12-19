#!/usr/bin/env python3
"""Train-split-only Stage 2 capacity probe with measured CUDA peaks and Q errors."""

from __future__ import annotations

import argparse
import math
import platform
from pathlib import Path
from typing import Any, Dict

import torch

from common import (
    downsample_blocks,
    highpass_project,
    set_global_seed,
    sha256_file,
    write_json,
)
from stage1_common import CosineVSchedule, low_normalization, normalize_low
from stage2_common import (
    Stage2ResidualUNet,
    normalize_residual,
    project_unit_noise,
    residual_scale,
)
from train_stage2_residual import (
    add_input_arguments,
    amp_scaler,
    verify_stage2_inputs_from_args,
    weighted_projected_v_mse,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
GIB = float(1024 ** 3)


def gib(value: int) -> float:
    return float(value) / GIB


def cuda_memory(device: torch.device) -> Dict[str, float]:
    free, total = torch.cuda.mem_get_info(device)
    return {
        "peak_allocated_gib": gib(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_gib": gib(torch.cuda.max_memory_reserved(device)),
        "allocated_after_step_gib": gib(torch.cuda.memory_allocated(device)),
        "reserved_after_step_gib": gib(torch.cuda.memory_reserved(device)),
        "free_after_step_gib": gib(free),
        "device_total_gib": gib(total),
    }


def probe(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("Capacity result already exists: %s" % args.output)
    if args.batch_size < 1 or args.batch_size > 56:
        raise ValueError("batch_size must be within [1,56].")
    if args.base_channels < 8 or args.base_channels % 4:
        raise ValueError("base_channels must be >=8 and divisible by 4.")
    if args.time_dim < 16 or args.time_dim % 2:
        raise ValueError("time_dim must be an even integer >=16.")
    if not args.amp:
        raise ValueError("Capacity comparison is frozen to AMP, matching formal Stage 2 training.")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The Stage 2 capacity probe requires CUDA.")
    set_global_seed(args.seed, True)
    verified = verify_stage2_inputs_from_args(args)
    payload = verified["payload"]
    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    source_indices = train_indices[: args.batch_size]

    raw_residual = payload["residual_targets"][source_indices].to(device).float()
    # OOF rows are ordered exactly like train_indices. Using them exercises the
    # deployment-shift conditioning branch without accessing validation/test.
    selected_low = verified["oof_low"][: args.batch_size].to(device).float()
    condition64 = payload["conditions_64"][source_indices].to(device).float()
    scale = residual_scale(payload, device)
    low_mean, low_std = low_normalization(payload, device)
    clean = highpass_project(normalize_residual(raw_residual, scale))
    low_normalized = normalize_low(selected_low, low_mean, low_std)

    model = Stage2ResidualUNet(
        base_channels=args.base_channels,
        time_dim=args.time_dim,
        dropout=args.dropout,
        attention_heads=args.attention_heads,
        use_checkpoint=True,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    if float(optimizer.param_groups[0]["lr"]) != float(args.learning_rate):
        raise RuntimeError("Optimizer learning-rate construction changed unexpectedly.")
    scaler = amp_scaler(device, True)
    schedule = CosineVSchedule(args.timesteps, device, args.cosine_offset)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    timesteps = torch.randint(0, schedule.timesteps, (args.batch_size,), device=device)
    noise = project_unit_noise(torch.randn_like(clean))
    noisy = highpass_project(schedule.q_sample(clean, timesteps, noise))
    target = highpass_project(schedule.v_target(clean, timesteps, noise))
    with torch.autocast(device_type="cuda", enabled=True):
        prediction = model(noisy, timesteps, low_normalized, condition64)
        prediction = highpass_project(prediction.float())
        loss = weighted_projected_v_mse(prediction, target, condition64, args)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize(device)
    loss_value = float(loss.detach().cpu())
    gradient_norm_value = float(torch.as_tensor(gradient_norm).cpu())
    if not math.isfinite(loss_value) or not math.isfinite(gradient_norm_value):
        raise RuntimeError("Capacity probe produced a non-finite loss or gradient norm.")
    optimizer_state_elements = sum(
        value.numel()
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )
    if optimizer_state_elements == 0:
        raise RuntimeError("AdamW state was not allocated; the measured peak is incomplete.")

    q_errors = {
        "clean_D_max_abs": float(downsample_blocks(clean).abs().max()),
        "noise_D_max_abs": float(downsample_blocks(noise).abs().max()),
        "noisy_D_max_abs": float(downsample_blocks(noisy).abs().max()),
        "target_D_max_abs": float(downsample_blocks(target).abs().max()),
        "prediction_D_max_abs": float(downsample_blocks(prediction).abs().max()),
    }
    if max(q_errors.values()) >= 1e-5:
        raise RuntimeError("Capacity probe violated the Q contract: %r" % q_errors)

    properties = torch.cuda.get_device_properties(device)
    result: Dict[str, Any] = {
        "status": "CAPACITY_PROBE_PASS_NO_VALIDATION_OR_TEST_USED",
        "purpose": "hardware feasibility only; not architecture-quality selection",
        "configuration": {
            "base_channels": args.base_channels,
            "time_dim": args.time_dim,
            "attention_heads": args.attention_heads,
            "dropout": args.dropout,
            "batch_size": args.batch_size,
            "amp": True,
            "activation_checkpointing": True,
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "timesteps": args.timesteps,
            "cosine_offset": args.cosine_offset,
            "seed": args.seed,
        },
        "model": {
            "trainable_parameters": int(parameter_count),
            "parameter_count_millions": float(parameter_count / 1e6),
            "optimizer_state_elements": int(optimizer_state_elements),
        },
        "one_step": {
            "weighted_projected_v_mse": loss_value,
            "gradient_norm_before_clip": gradient_norm_value,
            "source_subjects": [str(payload["metadata"][index]["subject_id"]) for index in source_indices],
            "low_source": "leakage_free_oof_train_only",
        },
        "q_contract": q_errors,
        "cuda": {
            "device_name": properties.name,
            "compute_capability": "%d.%d" % (properties.major, properties.minor),
            **cuda_memory(device),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "input_hashes": verified["stage2_input_hashes"],
        "implementation_hashes": {
            "stage2_common_sha256": sha256_file(HERE / "stage2_common.py"),
            "train_stage2_residual_sha256": sha256_file(HERE / "train_stage2_residual.py"),
            "probe_stage2_capacity_sha256": sha256_file(Path(__file__).resolve()),
        },
        "official_validation_used": False,
        "test_access_authorized": False,
        "test_used": False,
        "formal_protocol_changed": False,
        "next_step": "Review peak memory before changing the common two-seed formal Stage 2 contract.",
    }
    write_json(args.output, result)
    print(
        "[capacity-pass] base=%d batch=%d params=%.3fM peak_alloc=%.3fGiB peak_reserved=%.3fGiB -> %s"
        % (
            args.base_channels,
            args.batch_size,
            result["model"]["parameter_count_millions"],
            result["cuda"]["peak_allocated_gib"],
            result["cuda"]["peak_reserved_gib"],
            args.output,
        ),
        flush=True,
    )


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/19b_external_anatomy_generation"
    result = argparse.ArgumentParser(description="Train-only CUDA capacity probe for Stage 2.")
    add_input_arguments(result, root)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--base-channels", type=int, default=40)
    result.add_argument("--time-dim", type=int, default=192)
    result.add_argument("--attention-heads", type=int, default=4)
    result.add_argument("--dropout", type=float, default=0.10)
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--learning-rate", type=float, default=1e-4)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--grad-clip", type=float, default=1.0)
    result.add_argument("--timesteps", type=int, default=1000)
    result.add_argument("--cosine-offset", type=float, default=0.008)
    result.add_argument("--lesion-fraction-loss-weight", type=float, default=2.0)
    result.add_argument("--lesion-presence-loss-weight", type=float, default=2.0)
    result.add_argument("--support-loss-weight", type=float, default=0.50)
    result.add_argument("--support-boundary-loss-weight", type=float, default=1.0)
    result.add_argument("--seed", type=int, default=20260728)
    result.add_argument("--device", default="cuda")
    result.add_argument("--amp", action="store_true", default=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    probe(parser().parse_args())
