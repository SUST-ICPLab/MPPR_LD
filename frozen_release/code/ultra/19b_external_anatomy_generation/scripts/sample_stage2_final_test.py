#!/usr/bin/env python3
"""Execute the preregistered Step19B final test exactly once."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from common import (
    EXPECTED_FULL_SHAPE,
    EXPECTED_INPUT_SHAPE,
    SUPPORT_FRACTION_LIMITS,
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

STEP14_DIR = STEP_ROOT.parent / "14c_high_resolution_autoencoder/scripts"
if str(STEP14_DIR) not in sys.path:
    sys.path.insert(0, str(STEP14_DIR))
from train_highres_autoencoder import Dataset3D, HighResAutoencoder, load_cases  # noqa: E402


def load_stage1(path: Path, expected_hash: str, expected_seed: int, device: torch.device) -> Tuple[torch.nn.Module, CosineVSchedule]:
    require_hash(path, expected_hash, "registered Stage1 checkpoint")
    checkpoint = torch_load_compatible(path, device)
    reject_step16b_checkpoint(checkpoint, path)
    contract = checkpoint.get("run_contract") or {}
    hashes = current_implementation_hashes()
    expected_code = {
        "stage1_common_sha256": hashes["stage1_common_sha256"],
        "train_stage1_low16_sha256": hashes["train_stage1_low16_sha256"],
    }
    if int(contract.get("training", {}).get("seed", -1)) != expected_seed:
        raise RuntimeError("Stage1 checkpoint training seed changed.")
    if contract.get("implementation_hashes") != expected_code or contract.get("selection", {}).get("test_used") is not False:
        raise RuntimeError("Stage1 implementation/test-isolation evidence changed.")
    model = build_stage1_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    diffusion = contract["diffusion"]
    return model, CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))


def load_stage2(path: Path, expected_hash: str, expected_seed: int, device: torch.device) -> Tuple[torch.nn.Module, CosineVSchedule]:
    require_hash(path, expected_hash, "registered Stage2 checkpoint")
    checkpoint = torch_load_compatible(path, device)
    contract = checkpoint.get("run_contract") or {}
    hashes = current_implementation_hashes()
    expected_code = {
        "stage2_common_sha256": hashes["stage2_common_sha256"],
        "train_stage2_residual_sha256": hashes["train_stage2_residual_sha256"],
    }
    if checkpoint.get("stage") != STAGE2_NAME or checkpoint.get("test_used") is not False:
        raise RuntimeError("Stage2 checkpoint is not test-isolated.")
    if contract.get("formal") is not True or int(contract.get("training", {}).get("seed", -1)) != expected_seed:
        raise RuntimeError("Stage2 checkpoint differs from the promoted formal seed.")
    if contract.get("implementation_hashes") != expected_code or contract.get("selection", {}).get("test_used") is not False:
        raise RuntimeError("Stage2 implementation/test-isolation evidence changed.")
    model = build_stage2_model(checkpoint["model_config"], use_checkpoint=False).to(device)
    model.load_state_dict(checkpoint["ema_model_state"], strict=True)
    model.eval().requires_grad_(False)
    diffusion = contract["diffusion"]
    return model, CosineVSchedule(int(diffusion["timesteps"]), device, float(diffusion["cosine_offset"]))


def load_autoencoder(path: Path, expected_hash: str, device: torch.device) -> Tuple[HighResAutoencoder, Dict[str, Any]]:
    require_hash(path, expected_hash, "registered autoencoder")
    checkpoint = torch_load_compatible(path, device)
    config = checkpoint.get("model_config") or {}
    model = HighResAutoencoder(
        tuple(int(value) for value in config["input_shape"]),
        int(config["base_channels"]), int(config["latent_channels"]),
        int(config["spatial_downsample"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval().requires_grad_(False)
    return model, checkpoint


@torch.no_grad()
def sample_stage1_variant(model: torch.nn.Module, schedule: CosineVSchedule, condition: torch.Tensor, seed: int, low_mean: torch.Tensor, low_std: torch.Tensor, device: torch.device, batch_size: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randn((len(condition), 2, 16, 16, 16), generator=generator, dtype=torch.float32)
    output: List[torch.Tensor] = []
    for start in range(0, len(condition), batch_size):
        stop = min(start + batch_size, len(condition))
        normalized = ddim_v_sample(model, schedule, condition[start:stop].to(device), initial[start:stop].to(device), 100, 1.5, False)
        output.append(normalized.cpu())
    return denormalize_low(torch.cat(output), low_mean.cpu(), low_std.cpu())


@torch.no_grad()
def sample_stage2_variant(model: torch.nn.Module, schedule: CosineVSchedule, low: torch.Tensor, condition: torch.Tensor, seed: int, low_mean: torch.Tensor, low_std: torch.Tensor, residual_rms: torch.Tensor, device: torch.device, batch_size: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((len(low), 2, 64, 64, 64), generator=generator, dtype=torch.float32)
    output: List[torch.Tensor] = []
    for start in range(0, len(low), batch_size):
        stop = min(start + batch_size, len(low))
        normalized_low = (low[start:stop].to(device) - low_mean) / low_std
        generated = residual_ddim_v_sample(model, schedule, normalized_low, condition[start:stop].to(device), noise[start:stop].to(device), 100, 1.0, False)
        output.append(generated.cpu())
    return denormalize_residual(torch.cat(output), residual_rms.cpu())


@torch.no_grad()
def materialize_test_inputs(protocol: Dict[str, Any], dataset: Dict[str, Any], autoencoder: HighResAutoencoder, autoencoder_checkpoint: Dict[str, Any], data_root: Path, metadata_path: Path, split_path: Path, device: torch.device) -> Dict[str, Any]:
    """First test-data access; caller must already have written EXECUTION_STARTED.json."""
    manifest = read_csv(resolve_registered_path(protocol["test_manifest"]["path"]))
    expected_subjects = [row["subject_id"] for row in manifest]
    cases = load_cases(data_root, metadata_path, split_path)
    selected = [case for case in cases if case.split == "test"]
    if [case.subject_id for case in selected] != expected_subjects:
        raise RuntimeError("Resolved test subjects differ from the immutable manifest.")
    model_config = autoencoder_checkpoint["model_config"]
    config = autoencoder_checkpoint.get("config") or {}
    low = float(config.get("percentile_low", 1.0))
    high = float(config.get("percentile_high", 99.0))
    encoder_dataset = Dataset3D(selected, tuple(int(value) for value in model_config["input_shape"]), low, high)
    encoded: List[torch.Tensor] = []
    condition16: List[torch.Tensor] = []
    condition64: List[torch.Tensor] = []
    provenance: List[Dict[str, Any]] = []
    for index, (case, manifest_row) in enumerate(zip(selected, manifest)):
        encoded_item = encoder_dataset[index]
        if str(encoded_item["subject_id"]) != manifest_row["subject_id"]:
            raise RuntimeError("Autoencoder input order differs from the manifest.")
        image_tensor = encoded_item["image"].unsqueeze(0).to(device, dtype=torch.float32)
        mu, _ = autoencoder.encode(image_tensor)
        encoded.append(mu.cpu().contiguous())
        image_path = resolve_path(manifest_row["image_path"], data_root, STEP_ROOT.parents[2])
        mask_path = resolve_path(manifest_row["mask_path"], data_root, STEP_ROOT.parents[2])
        image, image_geometry, image_hash = read_nifti_with_sha256(image_path)
        mask_raw, mask_geometry, mask_hash = read_nifti_with_sha256(mask_path)
        if not geometry_matches(image_geometry, mask_geometry):
            raise RuntimeError("Test image/mask geometry mismatch for %s." % case.subject_id)
        image = center_crop_or_pad(image, EXPECTED_INPUT_SHAPE, 0.0)
        lesion = center_crop_or_pad((mask_raw > 0).astype(np.float32), EXPECTED_INPUT_SHAPE, 0.0) > 0
        support, support_stats = build_anatomical_support(image, lesion)
        support_fraction = float(support.mean())
        if not SUPPORT_FRACTION_LIMITS[0] <= support_fraction <= SUPPORT_FRACTION_LIMITS[1] or np.any(lesion & ~(support > 0)):
            raise RuntimeError("Test support contract failed for %s." % case.subject_id)
        condition16.append(make_anatomy_conditions(lesion, support, 16))
        condition64.append(make_anatomy_conditions(lesion, support, 64))
        provenance.append({
            "output_index": index, "subject_id": case.subject_id, "split": "test",
            "image_sha256": image_hash, "mask_sha256": mask_hash,
            "original_shape": list(image_geometry["shape"]), "original_spacing": list(image_geometry["spacing"]),
            "lesion_voxels_128": int(lesion.sum()), "support_fraction_128": support_fraction,
            "support_background_level": support_stats["background_level"], "latent_source": "deterministic_mu",
        })
        print("[encode] test subject %d/16 id=%s" % (index + 1, case.subject_id), flush=True)
    raw_latents = torch.cat(encoded).float()
    if tuple(raw_latents.shape) != (16, *EXPECTED_FULL_SHAPE) or not torch.isfinite(raw_latents).all():
        raise RuntimeError("Encoded test latent tensor contract changed.")
    parent = dataset["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent["channel_mean"], dtype=torch.float32).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent["channel_std"], dtype=torch.float32).view(1, 2, 1, 1, 1)
    normalized64 = ((raw_latents - parent_mean) / parent_std).double()
    true_low = downsample_blocks(normalized64).float()
    true_residual = (normalized64 - upsample_blocks(true_low.double())).float()
    if float(downsample_blocks(true_residual).abs().max()) >= 1e-5:
        raise RuntimeError("Encoded test decomposition left the Q subspace.")
    c16, c64 = torch.stack(condition16).float(), torch.stack(condition64).float()
    if tuple(c16.shape) != (16, 3, 16, 16, 16) or tuple(c64.shape) != (16, 3, 64, 64, 64):
        raise RuntimeError("Final-test condition shape changed.")
    return {"true_low": true_low, "true_residual": true_residual, "conditions_16": c16, "conditions_64": c64, "metadata": provenance}


def sample(args: argparse.Namespace) -> None:
    if args.sample_batch_size < 1:
        raise ValueError("sample_batch_size must be positive.")
    protocol = validate_protocol(args.protocol)
    registered_output = resolve_registered_path(protocol["registered_outputs"]["sample_output_dir"])
    if args.output_dir.resolve() != registered_output.resolve():
        raise RuntimeError("Output directory differs from the preregistered path.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Final-test output is non-empty; rerun/overwrite is forbidden.")
    device = torch.device(args.device)
    dataset_path = resolve_registered_path(protocol["train_validation_dataset"]["path"])
    require_hash(dataset_path, protocol["train_validation_dataset"]["sha256"], "train/validation dataset")
    dataset = torch_load_compatible(dataset_path, "cpu")
    if dataset.get("test_isolation", {}).get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("Training payload no longer proves physical test exclusion.")
    stage1_loaded = [load_stage1(resolve_registered_path(info["path"]), info["sha256"], info["training_seed"], device) for info in protocol["stage1_models"]]
    stage2_info = protocol["stage2_model"]
    stage2_model, stage2_schedule = load_stage2(resolve_registered_path(stage2_info["path"]), stage2_info["sha256"], stage2_info["training_seed"], device)
    ae_info = protocol["autoencoder"]
    autoencoder, autoencoder_checkpoint = load_autoencoder(resolve_registered_path(ae_info["path"]), ae_info["sha256"], device)

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(exist_ok=False)
    started_path = args.output_dir / "EXECUTION_STARTED.json"
    write_json_exclusive(started_path, {
        "status": "FINAL_TEST_ACCESS_STARTED_DO_NOT_RERUN",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": repo_path(args.protocol), "protocol_sha256": sha256_file(args.protocol),
        "test_access_authorized": True,
    })
    print("[authorized] execution receipt written; one-time test access begins", flush=True)
    metadata_path = resolve_registered_path(protocol["metadata"]["path"])
    split_path = resolve_registered_path(protocol["canonical_split"]["path"])
    test = materialize_test_inputs(protocol, dataset, autoencoder, autoencoder_checkpoint, args.data_root, metadata_path, split_path, device)
    del autoencoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    low_mean, low_std = low_normalization(dataset, device)
    generated_lows: List[torch.Tensor] = []
    seed_position = 0
    for model_position, (model, schedule) in enumerate(stage1_loaded):
        for _ in range(2):
            seed = STAGE1_SAMPLE_SEEDS[seed_position]
            print("[Stage1] model=%d seed=%d" % (model_position + 1, seed), flush=True)
            generated_lows.append(sample_stage1_variant(model, schedule, test["conditions_16"], seed, low_mean, low_std, device, args.sample_batch_size))
            seed_position += 1
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    e2e_low = torch.stack(generated_lows, dim=1)
    residual_rms = residual_scale(dataset, device)
    oracle = [sample_stage2_variant(stage2_model, stage2_schedule, test["true_low"], test["conditions_64"], seed, low_mean, low_std, residual_rms, device, args.sample_batch_size) for seed in STAGE2_ORACLE_SAMPLE_SEEDS]
    e2e = [sample_stage2_variant(stage2_model, stage2_schedule, e2e_low[:, index], test["conditions_64"], seed, low_mean, low_std, residual_rms, device, args.sample_batch_size) for index, seed in enumerate(STAGE2_E2E_SAMPLE_SEEDS)]
    null_condition = test["conditions_64"].clone()
    null_condition[:, 0:2] = 0
    lesion_null = sample_stage2_variant(stage2_model, stage2_schedule, e2e_low[:, 0], null_condition, STAGE2_E2E_SAMPLE_SEEDS[0], low_mean, low_std, residual_rms, device, args.sample_batch_size)
    oracle_tensor, e2e_tensor = torch.stack(oracle, dim=1), torch.stack(e2e, dim=1)
    tensors = [test["true_low"], test["true_residual"], e2e_low, oracle_tensor, e2e_tensor, lesion_null]
    if not all(bool(torch.isfinite(value).all()) for value in tensors):
        raise RuntimeError("Final-test sampling produced NaN/Inf.")
    q_error = max(float(downsample_blocks(oracle_tensor.flatten(0, 1)).abs().max()), float(downsample_blocks(e2e_tensor.flatten(0, 1)).abs().max()), float(downsample_blocks(lesion_null).abs().max()))
    if q_error >= 1e-5:
        raise RuntimeError("Generated residual left Q subspace: %.9g" % q_error)
    payload_path = args.output_dir / "stage2_final_test_samples.pt"
    atomic_torch_save({
        "stage": FINAL_TEST_STAGE, "status": "FINAL_TEST_SAMPLES_COMPLETE_REQUIRES_INDEPENDENT_AUDIT",
        "true_low": test["true_low"], "true_residual": test["true_residual"], "generated_low": e2e_low,
        "oracle_generated_residual": oracle_tensor, "e2e_generated_residual": e2e_tensor,
        "e2e_lesion_null_residual": lesion_null, "conditions_16": test["conditions_16"], "conditions_64": test["conditions_64"],
        "metadata": test["metadata"], "stage1_sample_seeds": list(STAGE1_SAMPLE_SEEDS),
        "stage2_oracle_sample_seeds": list(STAGE2_ORACLE_SAMPLE_SEEDS), "stage2_e2e_sample_seeds": list(STAGE2_E2E_SAMPLE_SEEDS),
        "stage1_low_sources": [{"training_seed": 20260730, "sample_seed": 20261001}, {"training_seed": 20260730, "sample_seed": 20261002}, {"training_seed": 20260731, "sample_seed": 20261003}, {"training_seed": 20260731, "sample_seed": 20261004}],
        "stage1_ddim_steps": 100, "stage1_guidance_scale": 1.5, "stage2_ddim_steps": 100, "stage2_guidance_scale": 1.0,
        "precision": "fp32", "q_constraint_max_abs": q_error, "protocol": repo_path(args.protocol),
        "protocol_sha256": sha256_file(args.protocol), "implementation_hashes": current_implementation_hashes(),
        "test_access_authorized": True, "test_used": True, "random_generated_to_real_paired_error_is_valid": False,
    }, payload_path)
    receipt_path = args.output_dir / "RUN_RECEIPT.json"
    write_json_exclusive(receipt_path, {
        "status": "ONE_TIME_FINAL_TEST_SAMPLING_COMPLETE", "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256_file(args.protocol), "execution_started_sha256": sha256_file(started_path),
        "sample_payload": repo_path(payload_path), "sample_payload_sha256": sha256_file(payload_path),
        "subject_count": 16, "test_used": True, "rerun_authorized": False,
    })
    print("[done] one-time final-test payload -> %s" % payload_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run the immutable Step19B final test once.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "final_test/STAGE2_FINAL_TEST_PROTOCOL.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "final_test/samples/step19b_stage2_final_test")
    result.add_argument("--data-root", type=Path, default=STEP_ROOT.parents[2] / "data-new")
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    sample(parser().parse_args())
