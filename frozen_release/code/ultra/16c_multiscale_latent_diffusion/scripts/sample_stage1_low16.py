#!/usr/bin/env python3
"""Generate the preregistered 10-validation x 4-seed Stage 1 low16 panel."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch

from common import atomic_torch_save, sha256_file, torch_load_compatible, write_json
from stage1_common import (
    STAGE1_NAME,
    STAGE1_SAMPLE_SEEDS,
    CosineVSchedule,
    build_model,
    ddim_v_sample,
    denormalize_low,
    low_normalization,
    reject_step16b_checkpoint,
    verify_phase_a,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent


def parse_seeds(text: str) -> List[int]:
    values = [int(value.strip()) for value in text.split(",") if value.strip()]
    if len(values) != 4 or len(set(values)) != 4:
        raise ValueError("The Stage 1 gate requires exactly four distinct sampling seeds.")
    return values


def sample(args: argparse.Namespace) -> None:
    seeds = parse_seeds(args.sample_seeds)
    if args.ddim_steps < 2 or args.guidance_scale < 0:
        raise ValueError("DDIM steps must be >=2 and guidance scale non-negative.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Sampling output directory is non-empty; use a new directory: %s" % args.output_dir)
    device = torch.device(args.device)
    scale_montages = {
        "sagittal": args.scale_montage_sagittal,
        "coronal": args.scale_montage_coronal,
        "axial": args.scale_montage_axial,
    }
    payload, phase_hashes = verify_phase_a(
        args.dataset, args.numeric_audit, args.support_gate, args.support_montage,
        args.scale_summary, args.scale_metrics, scale_montages, args.scale_gate,
        args.autoencoder_checkpoint, args.autoencoder_implementation, args.latent_path,
    )
    checkpoint = torch_load_compatible(args.checkpoint, device)
    reject_step16b_checkpoint(checkpoint, args.checkpoint)
    contract = checkpoint.get("run_contract") or {}
    if contract.get("stage") != STAGE1_NAME:
        raise RuntimeError("Checkpoint run contract is not Stage 1 low16.")
    if contract.get("phase_a_hashes") != phase_hashes:
        raise RuntimeError("Checkpoint was trained from another Phase-A evidence chain.")
    expected_training_code = {
        "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
        "train_stage1_low16_sha256": sha256_file(HERE / "train_stage1_low16.py"),
    }
    if contract.get("implementation_hashes") != expected_training_code:
        raise RuntimeError("Training implementation changed after this checkpoint was created.")
    if contract.get("selection", {}).get("test_used") is not False:
        raise RuntimeError("Checkpoint does not prove test isolation.")
    if contract.get("diffusion", {}).get("prediction_type") != "v":
        raise RuntimeError("Stage 1 sampling requires the registered v-prediction model.")

    model = build_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    if "ema_model_state" not in checkpoint:
        raise RuntimeError("Stage 1 gate sampling requires EMA weights.")
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    schedule_config = contract["diffusion"]
    schedule = CosineVSchedule(
        int(schedule_config["timesteps"]), device, float(schedule_config["cosine_offset"])
    )

    metadata = payload["metadata"]
    val_indices = list(payload["split_indices"]["val"])
    if len(val_indices) != 10 or any(metadata[index]["split"] != "val" for index in val_indices):
        raise RuntimeError("Sampling must cover exactly all ten validation subjects.")
    condition = payload["conditions_16"][val_indices].float().to(device)
    lesion_null = condition.clone()
    lesion_null[:, 0:2] = 0
    mean, std = low_normalization(payload, device)
    generated_normalized: List[torch.Tensor] = []
    lesion_null_normalized: List[torch.Tensor] = []

    for seed in seeds:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        initial = torch.randn((10, 2, 16, 16, 16), generator=generator, device=device)
        print("[sample] seed=%d matched conditions" % seed, flush=True)
        matched = ddim_v_sample(
            model, schedule, condition, initial.clone(), args.ddim_steps,
            args.guidance_scale, args.amp,
        )
        print("[sample] seed=%d lesion-null counterfactual" % seed, flush=True)
        null = ddim_v_sample(
            model, schedule, lesion_null, initial.clone(), args.ddim_steps,
            args.guidance_scale, args.amp,
        )
        generated_normalized.append(matched.cpu())
        lesion_null_normalized.append(null.cpu())

    generated_normalized_tensor = torch.stack(generated_normalized, dim=1)
    lesion_null_normalized_tensor = torch.stack(lesion_null_normalized, dim=1)
    cpu_mean, cpu_std = mean.cpu(), std.cpu()
    generated_low = denormalize_low(generated_normalized_tensor, cpu_mean.unsqueeze(1), cpu_std.unsqueeze(1))
    lesion_null_low = denormalize_low(
        lesion_null_normalized_tensor, cpu_mean.unsqueeze(1), cpu_std.unsqueeze(1)
    )
    rows: List[Dict[str, Any]] = []
    for output_index, source_index in enumerate(val_indices):
        source = metadata[source_index]
        rows.append({
            "output_index": output_index,
            "source_index": source_index,
            "subject_id": str(source["subject_id"]),
            "split": "val",
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = args.output_dir / "stage1_validation_samples.pt"
    atomic_torch_save({
        "stage": STAGE1_NAME,
        "status": "VALIDATION_SAMPLES_REQUIRE_INDEPENDENT_AUDIT",
        "generated_low_normalized": generated_normalized_tensor,
        "generated_low": generated_low,
        "lesion_null_low_normalized": lesion_null_normalized_tensor,
        "lesion_null_low": lesion_null_low,
        "conditions_16": condition.cpu(),
        "metadata": rows,
        "sample_seeds": seeds,
        "ddim_steps": args.ddim_steps,
        "guidance_scale": args.guidance_scale,
        "sampler": "deterministic_ddim_v_eta0",
        "precision": "amp" if args.amp and device.type == "cuda" else "fp32",
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "dataset_sha256": phase_hashes["dataset_sha256"],
        "scale_visual_gate_sha256": phase_hashes["scale_visual_gate_sha256"],
        "phase_a_hashes": phase_hashes,
        "implementation_hashes": {
            "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
            "sample_stage1_low16_sha256": sha256_file(Path(__file__).resolve()),
        },
        "test_used": False,
        "paired_target_error_is_valid": False,
    }, sample_path)
    write_json(args.output_dir / "sampling_summary.json", {
        "status": "VALIDATION_SAMPLES_REQUIRE_INDEPENDENT_AUDIT",
        "subjects": [row["subject_id"] for row in rows],
        "subject_count": 10,
        "samples_per_subject": 4,
        "sample_count": 40,
        "sample_seeds": seeds,
        "ddim_steps": args.ddim_steps,
        "guidance_scale": args.guidance_scale,
        "precision": "amp" if args.amp and device.type == "cuda" else "fp32",
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "sample_payload": sample_path,
        "sample_payload_sha256": sha256_file(sample_path),
        "test_used": False,
        "warning": "Random samples are not paired estimates of the corresponding real validation image.",
    })
    print("[done] 10 validation conditions x 4 fixed seeds: %s" % sample_path, flush=True)


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
    result = argparse.ArgumentParser(description="Sample the complete Step16C Stage 1 validation gate panel.")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--dataset", type=Path, default=root / "dataset/step16c_multiscale_latents.pt")
    result.add_argument("--numeric-audit", type=Path, default=root / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--support-gate", type=Path, default=root / "audit/dataset_contract/SUPPORT_VISUAL_GATE.json")
    result.add_argument("--support-montage", type=Path, default=root / "audit/dataset_contract/anatomical_support_train_only_montage.png")
    result.add_argument("--scale-summary", type=Path, default=root / "audit/decomposition_scale/scale_audit_summary.json")
    result.add_argument("--scale-metrics", type=Path, default=root / "audit/decomposition_scale/scale_audit_metrics.csv")
    result.add_argument("--scale-montage-sagittal", type=Path, default=root / "audit/decomposition_scale/scale_audit_sagittal.png")
    result.add_argument("--scale-montage-coronal", type=Path, default=root / "audit/decomposition_scale/scale_audit_coronal.png")
    result.add_argument("--scale-montage-axial", type=Path, default=root / "audit/decomposition_scale/scale_audit_axial.png")
    result.add_argument("--scale-gate", type=Path, default=root / "audit/decomposition_scale/SCALE_VISUAL_GATE.json")
    result.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--autoencoder-implementation", type=Path, default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py")
    result.add_argument("--latent-path", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    result.add_argument("--sample-seeds", default=",".join(str(value) for value in STAGE1_SAMPLE_SEEDS))
    result.add_argument("--ddim-steps", type=int, default=100)
    result.add_argument("--guidance-scale", type=float, default=1.5)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--amp", action="store_true", default=False)
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
