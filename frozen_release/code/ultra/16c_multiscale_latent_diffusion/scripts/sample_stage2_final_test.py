#!/usr/bin/env python3
"""Execute the preregistered Step16C final test exactly once."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from common import (
    EXPECTED_FULL_SHAPE,
    EXPECTED_INPUT_SHAPE,
    atomic_torch_save,
    build_anatomical_support,
    center_crop_or_pad,
    downsample_blocks,
    geometry_matches,
    make_anatomy_conditions,
    read_nifti_with_sha256,
    resolve_path,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
)
from final_test_common import (
    FINAL_TEST_STAGE,
    STAGE1_SAMPLE_SEEDS,
    STAGE2_E2E_SAMPLE_SEEDS,
    STAGE2_ORACLE_SAMPLE_SEEDS,
    STEP_ROOT,
    current_implementation_hashes,
    read_csv,
    repo_path,
    require_hash,
    resolve_registered_path,
    validate_protocol,
    write_json_exclusive,
)
from stage1_common import (
    STAGE1_NAME,
    CosineVSchedule,
    build_model as build_stage1_model,
    ddim_v_sample,
    denormalize_low,
    low_normalization,
    reject_step16b_checkpoint,
)
from stage2_common import (
    STAGE2_NAME,
    build_model as build_stage2_model,
    denormalize_residual,
    residual_ddim_v_sample,
    residual_scale,
)


def load_stage1(path: Path, expected_hash: str, device: torch.device) -> Tuple[torch.nn.Module, CosineVSchedule, Dict[str, Any]]:
    require_hash(path, expected_hash, "registered Stage1 checkpoint")
    checkpoint = torch_load_compatible(path, device)
    reject_step16b_checkpoint(checkpoint, path)
    contract = checkpoint.get("run_contract") or {}
    if "ema_model_state" not in checkpoint or contract.get("selection", {}).get("test_used") is not False:
        raise RuntimeError("Stage1 final-test checkpoint lacks EMA/test-isolation evidence.")
    hashes = current_implementation_hashes()
    expected_training = {
        "stage1_common_sha256": hashes["stage1_common_sha256"],
        "train_stage1_low16_sha256": hashes["train_stage1_low16_sha256"],
    }
    if contract.get("implementation_hashes") != expected_training:
        raise RuntimeError("Stage1 implementation differs from the checkpoint training contract.")
    model = build_stage1_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    diffusion = contract["diffusion"]
    schedule = CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))
    return model, schedule, checkpoint


def load_stage2(path: Path, expected_hash: str, device: torch.device) -> Tuple[torch.nn.Module, CosineVSchedule, Dict[str, Any]]:
    require_hash(path, expected_hash, "registered Stage2 checkpoint")
    checkpoint = torch_load_compatible(path, device)
    if checkpoint.get("stage") != STAGE2_NAME or checkpoint.get("test_used") is not False:
        raise RuntimeError("Stage2 final-test checkpoint is not a test-isolated Step16C model.")
    contract = checkpoint.get("run_contract") or {}
    if contract.get("formal") is not True or int(contract.get("training", {}).get("seed", -1)) != 20260727:
        raise RuntimeError("Stage2 final-test checkpoint differs from the promoted formal seed.")
    hashes = current_implementation_hashes()
    expected_training = {
        "stage2_common_sha256": hashes["stage2_common_sha256"],
        "train_stage2_residual_sha256": hashes["train_stage2_residual_sha256"],
    }
    if contract.get("implementation_hashes") != expected_training:
        raise RuntimeError("Stage2 implementation differs from the checkpoint training contract.")
    model = build_stage2_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    diffusion = contract["diffusion"]
    schedule = CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))
    return model, schedule, checkpoint


@torch.no_grad()
def sample_stage1_variant(
    model: torch.nn.Module,
    schedule: CosineVSchedule,
    condition: torch.Tensor,
    seed: int,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randn((len(condition), 2, 16, 16, 16), generator=generator, dtype=torch.float32)
    output: List[torch.Tensor] = []
    for start in range(0, len(condition), batch_size):
        stop = min(start + batch_size, len(condition))
        normalized = ddim_v_sample(
            model, schedule, condition[start:stop].to(device), initial[start:stop].to(device),
            100, 1.5, False,
        )
        output.append(normalized.cpu())
    normalized = torch.cat(output)
    return denormalize_low(normalized, low_mean.cpu(), low_std.cpu())


@torch.no_grad()
def sample_stage2_variant(
    model: torch.nn.Module,
    schedule: CosineVSchedule,
    low: torch.Tensor,
    condition: torch.Tensor,
    seed: int,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    residual_rms: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((len(low), 2, 64, 64, 64), generator=generator, dtype=torch.float32)
    output: List[torch.Tensor] = []
    for start in range(0, len(low), batch_size):
        stop = min(start + batch_size, len(low))
        normalized_low = (low[start:stop].to(device) - low_mean) / low_std
        generated = residual_ddim_v_sample(
            model, schedule, normalized_low, condition[start:stop].to(device),
            noise[start:stop].to(device), 100, 1.0, False,
        )
        output.append(generated.cpu())
    return denormalize_residual(torch.cat(output), residual_rms.cpu())


def materialize_test_inputs(
    protocol: Dict[str, Any], dataset: Dict[str, Any], data_root: Path
) -> Dict[str, Any]:
    source_info = protocol["source_latents"]
    source_path = resolve_registered_path(source_info["path"])
    require_hash(source_path, source_info["sha256"], "frozen 82-case latent payload")
    source = torch_load_compatible(source_path, "cpu")
    latents = source.get("latents")
    metadata = source.get("metadata") or []
    if source.get("latent_source") != "mu" or not isinstance(latents, torch.Tensor) or tuple(latents.shape) != (82, *EXPECTED_FULL_SHAPE):
        raise RuntimeError("Frozen source latent payload contract changed.")
    manifest_path = resolve_registered_path(protocol["test_manifest"]["path"])
    manifest = read_csv(manifest_path)
    indices = [int(row["source_index"]) for row in manifest]
    for row, index in zip(manifest, indices):
        source_row = metadata[index]
        if str(source_row.get("subject_id")) != row["subject_id"] or str(source_row.get("split")).lower() != "test":
            raise RuntimeError("Source latent metadata differs from the registered test manifest.")

    parent_norm = dataset.get("normalization", {}).get("parent", {})
    mean = torch.as_tensor(parent_norm.get("channel_mean"), dtype=torch.float32).view(1, 2, 1, 1, 1)
    std = torch.as_tensor(parent_norm.get("channel_std"), dtype=torch.float32).view(1, 2, 1, 1, 1)
    source_norm = source.get("normalization") or {}
    if source_norm.get("fit_split") != "train":
        raise RuntimeError("Source latent normalization is not train-only.")
    if not torch.allclose(mean.flatten(), torch.as_tensor(source_norm.get("channel_mean")).float().flatten(), atol=1e-6, rtol=1e-6):
        raise RuntimeError("Parent mean differs between source and Step16C payload.")
    if not torch.allclose(std.flatten(), torch.as_tensor(source_norm.get("channel_std")).float().flatten(), atol=1e-6, rtol=1e-6):
        raise RuntimeError("Parent std differs between source and Step16C payload.")
    selected = latents[indices].float()
    if not torch.isfinite(selected).all():
        raise RuntimeError("Final-test source latents contain NaN/Inf.")
    normalized64 = ((selected - mean) / std).double()
    true_low = downsample_blocks(normalized64).float()
    true_residual = (normalized64 - upsample_blocks(true_low.double())).float()
    if float(downsample_blocks(true_residual).abs().max()) >= 1e-5:
        raise RuntimeError("Final-test target decomposition left the Q subspace.")

    condition16: List[torch.Tensor] = []
    condition64: List[torch.Tensor] = []
    provenance: List[Dict[str, Any]] = []
    for row in manifest:
        image_path = resolve_path(row["image_path"], data_root, Path(__file__).resolve().parents[4])
        mask_path = resolve_path(row["mask_path"], data_root, Path(__file__).resolve().parents[4])
        image, image_geometry, image_hash = read_nifti_with_sha256(image_path)
        mask_raw, mask_geometry, mask_hash = read_nifti_with_sha256(mask_path)
        if not geometry_matches(image_geometry, mask_geometry):
            raise RuntimeError("Test image/mask geometry mismatch for %s." % row["subject_id"])
        image = center_crop_or_pad(image, EXPECTED_INPUT_SHAPE, 0.0)
        lesion = center_crop_or_pad((mask_raw > 0).astype(np.float32), EXPECTED_INPUT_SHAPE, 0.0) > 0
        support, support_stats = build_anatomical_support(image, lesion)
        if not 0.10 <= float(support.mean()) <= 0.50 or np.any(lesion & ~(support > 0)):
            raise RuntimeError("Test support contract failed for %s." % row["subject_id"])
        condition16.append(make_anatomy_conditions(lesion, support, 16))
        condition64.append(make_anatomy_conditions(lesion, support, 64))
        provenance.append({
            "source_index": int(row["source_index"]), "subject_id": row["subject_id"], "split": "test",
            "image_sha256": image_hash, "mask_sha256": mask_hash,
            "original_shape": list(image_geometry["shape"]), "original_spacing": list(image_geometry["spacing"]),
            "lesion_voxels_128": int(lesion.sum()), "support_fraction_128": float(support.mean()),
            "support_background_level": support_stats["background_level"],
        })
    c16 = torch.stack(condition16).float()
    c64 = torch.stack(condition64).float()
    if tuple(c16.shape) != (16, 3, 16, 16, 16) or tuple(c64.shape) != (16, 3, 64, 64, 64):
        raise RuntimeError("Final-test condition tensor shape changed.")
    if not torch.isfinite(c16).all() or not torch.isfinite(c64).all():
        raise RuntimeError("Final-test conditions contain NaN/Inf.")
    return {
        "true_low": true_low, "true_residual": true_residual,
        "conditions_16": c16, "conditions_64": c64,
        "metadata": provenance, "parent_mean": mean, "parent_std": std,
    }


def sample(args: argparse.Namespace) -> None:
    if args.sample_batch_size < 1:
        raise ValueError("sample_batch_size must be positive.")
    protocol = validate_protocol(args.protocol)
    registered_output = resolve_registered_path(protocol["registered_outputs"]["sample_output_dir"])
    if args.output_dir.resolve() != registered_output.resolve():
        raise RuntimeError("Output directory differs from the registered immutable path.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Final-test output is non-empty; rerun/overwrite is forbidden: %s" % args.output_dir)

    device = torch.device(args.device)
    dataset_path = resolve_registered_path(protocol["train_validation_payload"]["path"])
    require_hash(dataset_path, protocol["train_validation_payload"]["sha256"], "train/validation Step16C payload")
    dataset = torch_load_compatible(dataset_path, "cpu")
    if dataset.get("test_isolation", {}).get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("Training payload no longer proves physical test exclusion.")

    stage1_loaded = []
    for model_info in protocol["stage1_models"]:
        stage1_loaded.append(load_stage1(resolve_registered_path(model_info["path"]), model_info["sha256"], device))
    stage2_info = protocol["stage2_model"]
    stage2_model, stage2_schedule, _ = load_stage2(
        resolve_registered_path(stage2_info["path"]), stage2_info["sha256"], device
    )

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(exist_ok=False)
    started_path = args.output_dir / "EXECUTION_STARTED.json"
    write_json_exclusive(started_path, {
        "status": "FINAL_TEST_ACCESS_STARTED_DO_NOT_RERUN",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": repo_path(args.protocol), "protocol_sha256": sha256_file(args.protocol),
        "test_access_authorized": True,
    })
    print("[authorized] protocol verified; one-time test access begins", flush=True)
    test = materialize_test_inputs(protocol, dataset, args.data_root)

    low_mean, low_std = low_normalization(dataset, device)
    generated_lows: List[torch.Tensor] = []
    seed_position = 0
    for checkpoint_position, (model, schedule, _) in enumerate(stage1_loaded):
        for _ in range(2):
            seed = STAGE1_SAMPLE_SEEDS[seed_position]
            print("[Stage1] checkpoint=%d seed=%d" % (checkpoint_position + 1, seed), flush=True)
            generated_lows.append(sample_stage1_variant(
                model, schedule, test["conditions_16"], seed, low_mean, low_std,
                device, args.sample_batch_size,
            ))
            seed_position += 1
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    e2e_low = torch.stack(generated_lows, dim=1)

    residual_rms = residual_scale(dataset, device)
    oracle: List[torch.Tensor] = []
    for seed in STAGE2_ORACLE_SAMPLE_SEEDS:
        print("[Stage2 oracle] seed=%d" % seed, flush=True)
        oracle.append(sample_stage2_variant(
            stage2_model, stage2_schedule, test["true_low"], test["conditions_64"], seed,
            low_mean, low_std, residual_rms, device, args.sample_batch_size,
        ))
    e2e: List[torch.Tensor] = []
    for replicate, seed in enumerate(STAGE2_E2E_SAMPLE_SEEDS):
        print("[Stage2 end-to-end] variant=%d seed=%d" % (replicate + 1, seed), flush=True)
        e2e.append(sample_stage2_variant(
            stage2_model, stage2_schedule, e2e_low[:, replicate], test["conditions_64"], seed,
            low_mean, low_std, residual_rms, device, args.sample_batch_size,
        ))
    null_condition = test["conditions_64"].clone()
    null_condition[:, 0:2] = 0
    print("[Stage2 counterfactual] lesion-null seed=%d" % STAGE2_E2E_SAMPLE_SEEDS[0], flush=True)
    lesion_null = sample_stage2_variant(
        stage2_model, stage2_schedule, e2e_low[:, 0], null_condition, STAGE2_E2E_SAMPLE_SEEDS[0],
        low_mean, low_std, residual_rms, device, args.sample_batch_size,
    )
    oracle_tensor = torch.stack(oracle, dim=1)
    e2e_tensor = torch.stack(e2e, dim=1)
    tensors = [test["true_low"], test["true_residual"], e2e_low, oracle_tensor, e2e_tensor, lesion_null]
    if not all(bool(torch.isfinite(value).all()) for value in tensors):
        raise RuntimeError("One-time final-test sampling produced NaN/Inf.")
    q_error = max(
        float(downsample_blocks(oracle_tensor.flatten(0, 1)).abs().max()),
        float(downsample_blocks(e2e_tensor.flatten(0, 1)).abs().max()),
        float(downsample_blocks(lesion_null).abs().max()),
    )
    if q_error >= 1e-5:
        raise RuntimeError("Generated residual left Q subspace: %.9g" % q_error)

    payload_path = args.output_dir / "stage2_final_test_samples.pt"
    atomic_torch_save({
        "stage": FINAL_TEST_STAGE,
        "status": "FINAL_TEST_SAMPLES_COMPLETE_REQUIRES_INDEPENDENT_AUDIT",
        "true_low": test["true_low"], "true_residual": test["true_residual"],
        "generated_low": e2e_low,
        "oracle_generated_residual": oracle_tensor,
        "e2e_generated_residual": e2e_tensor,
        "e2e_lesion_null_residual": lesion_null,
        "conditions_16": test["conditions_16"], "conditions_64": test["conditions_64"],
        "metadata": test["metadata"],
        "stage1_sample_seeds": list(STAGE1_SAMPLE_SEEDS),
        "stage2_oracle_sample_seeds": list(STAGE2_ORACLE_SAMPLE_SEEDS),
        "stage2_e2e_sample_seeds": list(STAGE2_E2E_SAMPLE_SEEDS),
        "stage1_low_sources": [
            {"training_seed": 20260724, "sample_seed": 20261001},
            {"training_seed": 20260724, "sample_seed": 20261002},
            {"training_seed": 20260725, "sample_seed": 20261003},
            {"training_seed": 20260725, "sample_seed": 20261004},
        ],
        "stage1_ddim_steps": 100, "stage1_guidance_scale": 1.5,
        "stage2_ddim_steps": 100, "stage2_guidance_scale": 1.0,
        "precision": "fp32", "q_constraint_max_abs": q_error,
        "protocol": repo_path(args.protocol), "protocol_sha256": sha256_file(args.protocol),
        "implementation_hashes": current_implementation_hashes(),
        "test_access_authorized": True, "test_used": True,
        "random_generated_to_real_paired_error_is_valid": False,
    }, payload_path)
    receipt_path = args.output_dir / "RUN_RECEIPT.json"
    write_json_exclusive(receipt_path, {
        "status": "ONE_TIME_FINAL_TEST_SAMPLING_COMPLETE",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256_file(args.protocol),
        "execution_started_sha256": sha256_file(started_path),
        "sample_payload": repo_path(payload_path), "sample_payload_sha256": sha256_file(payload_path),
        "subject_count": 16, "test_used": True, "rerun_authorized": False,
    })
    print("[done] one-time final-test payload -> %s" % payload_path, flush=True)
    print("[receipt] %s" % receipt_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run the immutable Step16C final test once.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "final_test/STAGE2_FINAL_TEST_PROTOCOL.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "final_test/samples/step16c_stage2_final_test")
    result.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[4] / "data-new")
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
