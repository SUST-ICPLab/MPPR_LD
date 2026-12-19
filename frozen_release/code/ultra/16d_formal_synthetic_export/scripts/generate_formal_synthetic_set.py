#!/usr/bin/env python3
"""Generate the preregistered train-only lesion and lesion-null synthetic set."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from formal_synthesis_common import (
    BRANCH_LESION,
    BRANCH_NULL,
    EXPECTED_INPUT_SHAPE,
    EXPECTED_VARIANTS,
    REPO_ROOT,
    STEP_ROOT,
    atomic_torch_save,
    center_crop_or_pad,
    decode_parent_normalized,
    downsample_blocks,
    ensure_empty_directory,
    load_and_verify_protocol,
    load_autoencoder,
    load_stage1,
    load_stage2,
    load_train_payload,
    low_normalization,
    read_nifti_with_sha256,
    repo_path,
    require_hash,
    residual_scale,
    resolve_path,
    resolve_registered_path,
    sample_stage1_variant,
    sample_stage2_variant,
    sha256_file,
    tensor_sha256,
    upsample_blocks,
    write_csv,
    write_json,
    write_nifti_float32,
)


@torch.inference_mode()
def generate(args: argparse.Namespace) -> None:
    if args.sample_batch_size < 1:
        raise ValueError("sample_batch_size must be positive.")
    protocol = load_and_verify_protocol(args.protocol)
    if args.sample_batch_size != int(protocol["sampling"]["sample_batch_size"]):
        raise ValueError("Formal synthesis is frozen to sample_batch_size=%d." % int(protocol["sampling"]["sample_batch_size"]))
    registered_output = resolve_registered_path(protocol["registered_outputs"]["output_dir"])
    if args.output_dir.resolve() != registered_output:
        raise RuntimeError("Output directory differs from the preregistered immutable path.")
    ensure_empty_directory(args.output_dir)
    started_path = args.output_dir / "EXECUTION_STARTED.json"
    write_json(started_path, {
        "status": "FORMAL_TRAIN_ONLY_SYNTHESIS_STARTED",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": repo_path(args.protocol),
        "protocol_sha256": sha256_file(args.protocol),
        "test_payload_read": False,
    }, exclusive=True)

    device = torch.device(args.device)
    payload, train_indices = load_train_payload(protocol)
    metadata = payload["metadata"]
    train_metadata = [metadata[index] for index in train_indices]
    conditions16 = payload["conditions_16"][train_indices].float()
    conditions64 = payload["conditions_64"][train_indices].float()
    if tuple(conditions16.shape) != (56, 3, 16, 16, 16) or tuple(conditions64.shape) != (56, 3, 64, 64, 64):
        raise RuntimeError("Frozen train condition shapes changed.")
    null16 = conditions16.clone()
    null64 = conditions64.clone()
    null16[:, 0:2] = 0
    null64[:, 0:2] = 0
    low_mean, low_std = low_normalization(payload, device)
    residual_rms = residual_scale(payload, device)

    lesion_lows: List[torch.Tensor] = []
    null_lows: List[torch.Tensor] = []
    stage1_models = protocol["stage1_models"]
    stage1_seeds = [int(value) for value in protocol["sampling"]["stage1_sample_seeds"]]
    for variant, (model_info, seed) in enumerate(zip(stage1_models, stage1_seeds)):
        checkpoint_path = resolve_registered_path(model_info["path"])
        model, schedule, _ = load_stage1(checkpoint_path, model_info["sha256"], device)
        print("[Stage1 lesion] variant=%d seed=%d" % (variant, seed), flush=True)
        lesion_lows.append(sample_stage1_variant(
            model, schedule, conditions16, seed, low_mean, low_std, device, args.sample_batch_size,
        ))
        print("[Stage1 null] variant=%d seed=%d paired-noise" % (variant, seed), flush=True)
        null_lows.append(sample_stage1_variant(
            model, schedule, null16, seed, low_mean, low_std, device, args.sample_batch_size,
        ))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    lesion_low = torch.stack(lesion_lows, dim=1)
    null_low = torch.stack(null_lows, dim=1)

    stage2_info = protocol["stage2_model"]
    stage2_model, stage2_schedule, _ = load_stage2(
        resolve_registered_path(stage2_info["path"]), stage2_info["sha256"], device
    )
    stage2_seeds = [int(value) for value in protocol["sampling"]["stage2_sample_seeds"]]
    lesion_residuals: List[torch.Tensor] = []
    null_residuals: List[torch.Tensor] = []
    for variant, seed in enumerate(stage2_seeds):
        print("[Stage2 lesion] variant=%d seed=%d" % (variant, seed), flush=True)
        lesion_residuals.append(sample_stage2_variant(
            stage2_model, stage2_schedule, lesion_low[:, variant], conditions64, seed,
            low_mean, low_std, residual_rms, device, args.sample_batch_size,
        ))
        print("[Stage2 null] variant=%d seed=%d paired-noise" % (variant, seed), flush=True)
        null_residuals.append(sample_stage2_variant(
            stage2_model, stage2_schedule, null_low[:, variant], null64, seed,
            low_mean, low_std, residual_rms, device, args.sample_batch_size,
        ))
    lesion_residual = torch.stack(lesion_residuals, dim=1)
    null_residual = torch.stack(null_residuals, dim=1)
    del stage2_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tensors = (lesion_low, null_low, lesion_residual, null_residual)
    if not all(bool(torch.isfinite(value).all()) for value in tensors):
        raise RuntimeError("Formal generation produced NaN/Inf.")
    q_max = max(
        float(downsample_blocks(lesion_residual.flatten(0, 1)).abs().max()),
        float(downsample_blocks(null_residual.flatten(0, 1)).abs().max()),
    )
    q_limit = float(protocol["thresholds"]["q_residual_D_max_abs_exclusive"])
    if q_max >= q_limit:
        raise RuntimeError("Generated residual left Q: %.9g >= %.9g" % (q_max, q_limit))
    lesion_parent = upsample_blocks(lesion_low.flatten(0, 1)).reshape(56, 2, 2, 64, 64, 64) + lesion_residual
    null_parent = upsample_blocks(null_low.flatten(0, 1)).reshape(56, 2, 2, 64, 64, 64) + null_residual
    lesion_low_error = float((downsample_blocks(lesion_parent.flatten(0, 1)) - lesion_low.flatten(0, 1)).abs().max())
    null_low_error = float((downsample_blocks(null_parent.flatten(0, 1)) - null_low.flatten(0, 1)).abs().max())
    low_limit = float(protocol["thresholds"]["parent_low_preservation_max_abs_exclusive"])
    if max(lesion_low_error, null_low_error) >= low_limit:
        raise RuntimeError("Parent low preservation failed.")

    latent_path = args.output_dir / "formal_synthetic_latents.pt"
    atomic_torch_save({
        "schema_version": protocol["schema_version"],
        "status": "FORMAL_SAMPLES_COMPLETE_REQUIRES_INDEPENDENT_QC",
        "lesion_generated_low": lesion_low,
        "lesion_generated_residual": lesion_residual,
        "null_generated_low": null_low,
        "null_generated_residual": null_residual,
        "conditions_16": conditions16,
        "conditions_64": conditions64,
        "metadata": [{
            "train_position": position,
            "payload_index": int(source_index),
            "subject_id": str(metadata[source_index]["subject_id"]),
            "split": "train",
        } for position, source_index in enumerate(train_indices)],
        "stage1_sample_seeds": stage1_seeds,
        "stage2_sample_seeds": stage2_seeds,
        "protocol": repo_path(args.protocol),
        "protocol_sha256": sha256_file(args.protocol),
        "q_constraint_max_abs": q_max,
        "lesion_low_preservation_max_abs": lesion_low_error,
        "null_low_preservation_max_abs": null_low_error,
        "test_used": False,
    }, latent_path)

    autoencoder_info = protocol["autoencoder"]
    autoencoder_path = resolve_registered_path(autoencoder_info["path"])
    require_hash(autoencoder_path, autoencoder_info["sha256"], "frozen autoencoder")
    autoencoder = load_autoencoder(autoencoder_path, device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)

    lesion_image_dir = args.output_dir / "generated_mri" / BRANCH_LESION
    null_image_dir = args.output_dir / "generated_mri" / BRANCH_NULL
    lesion_mask_dir = args.output_dir / "generated_masks" / BRANCH_LESION
    null_mask_path = args.output_dir / "generated_masks" / BRANCH_NULL / "zero_128.nii.gz"
    write_nifti_float32(null_mask_path, np.zeros(EXPECTED_INPUT_SHAPE, dtype=np.float32))
    condition_metadata: List[Dict[str, Any]] = []
    initial_qc: List[Dict[str, Any]] = []
    sample_index = 0
    for subject_position, source in enumerate(train_metadata):
        subject = str(source["subject_id"])
        source_mask_path = resolve_path(str(source["mask_path"]), args.data_root, REPO_ROOT)
        mask_raw, _, source_mask_hash = read_nifti_with_sha256(source_mask_path)
        lesion_mask = center_crop_or_pad((mask_raw > 0).astype(np.float32), EXPECTED_INPUT_SHAPE, 0.0)
        if int(lesion_mask.sum()) <= 0:
            raise RuntimeError("Lesion-conditioned source has an empty mask: %s" % subject)
        generated_mask_path = lesion_mask_dir / ("%s_lesion.nii.gz" % subject)
        write_nifti_float32(generated_mask_path, lesion_mask)
        for variant in range(EXPECTED_VARIANTS):
            for branch, parent, mask_path in (
                (BRANCH_LESION, lesion_parent, generated_mask_path),
                (BRANCH_NULL, null_parent, null_mask_path),
            ):
                image = decode_parent_normalized(
                    autoencoder, parent[subject_position, variant:variant + 1],
                    parent_mean, parent_std, device,
                )
                if image.shape != EXPECTED_INPUT_SHAPE or not np.isfinite(image).all():
                    raise RuntimeError("Decoded image is invalid: subject=%s branch=%s variant=%d" % (subject, branch, variant))
                image_dir = lesion_image_dir if branch == BRANCH_LESION else null_image_dir
                image_path = image_dir / ("sample_%05d.nii.gz" % sample_index)
                write_nifti_float32(image_path, image)
                record = {
                    "sample_index": sample_index,
                    "sample_id": "step16c_%s_%s_v%d" % (branch, subject, variant),
                    "subject_id": subject,
                    "source_subject_id": subject,
                    "source_subjects": subject,
                    "source_split": "train",
                    "branch": branch,
                    "variant": variant,
                    "stage1_training_seed": int(stage1_models[variant]["training_seed"]),
                    "stage1_sample_seed": stage1_seeds[variant],
                    "stage2_training_seed": int(stage2_info["training_seed"]),
                    "stage2_sample_seed": stage2_seeds[variant],
                    "image_path": repo_path(image_path),
                    "mask_path": repo_path(mask_path),
                    "source_mask_path": repo_path(source_mask_path),
                    "source_mask_sha256": source_mask_hash,
                    "image_sha256": sha256_file(image_path),
                    "mask_sha256": sha256_file(mask_path),
                    "lesion_voxels_image": int(lesion_mask.sum()) if branch == BRANCH_LESION else 0,
                    "decoded_min": float(image.min()),
                    "decoded_max": float(image.max()),
                    "generator_scope": "fixed_56_train_conditions_only",
                }
                condition_metadata.append(record)
                initial_qc.append({
                    "sample_index": sample_index,
                    "sample_id": record["sample_id"],
                    "subject_id": subject,
                    "branch": branch,
                    "variant": variant,
                    "generation_finite": 1,
                    "numeric_qc_pass": 0,
                    "manual_gate_pass": 0,
                    "qc_pass": 0,
                    "status": "PENDING_INDEPENDENT_QC",
                })
                sample_index += 1
    del autoencoder

    if sample_index != 224 or len(condition_metadata) != 224:
        raise RuntimeError("Expected exactly 224 formal images; got %d." % sample_index)
    config_path = args.output_dir / "sampling_config.json"
    write_json(config_path, {
        "schema_version": protocol["schema_version"],
        "status": "FORMAL_SAMPLES_COMPLETE_REQUIRES_INDEPENDENT_QC",
        "protocol": repo_path(args.protocol),
        "protocol_sha256": sha256_file(args.protocol),
        "latent_payload": repo_path(latent_path),
        "latent_payload_sha256": sha256_file(latent_path),
        "generator_scope": "fixed_56_train_conditions_only",
        "primary_step18_branch": BRANCH_LESION,
        "lesion_null_in_primary_segmentation_augmentation": False,
        "formal_gate": protocol["registered_outputs"]["formal_gate"],
        "condition_metadata": condition_metadata,
        "counts": {"subjects": 56, "variants": 2, BRANCH_LESION: 112, BRANCH_NULL: 112, "total": 224},
        "latent_tensor_sha256": {
            "lesion_generated_low": tensor_sha256(lesion_low),
            "lesion_generated_residual": tensor_sha256(lesion_residual),
            "null_generated_low": tensor_sha256(null_low),
            "null_generated_residual": tensor_sha256(null_residual),
        },
        "test_used": False,
    }, exclusive=True)
    qc_path = args.output_dir / "generated_qc.csv"
    write_csv(qc_path, initial_qc)
    receipt_path = args.output_dir / "RUN_RECEIPT.json"
    write_json(receipt_path, {
        "status": "FORMAL_SYNTHESIS_COMPLETE_REQUIRES_QC",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256_file(args.protocol),
        "execution_started_sha256": sha256_file(started_path),
        "latent_payload_sha256": sha256_file(latent_path),
        "sampling_config_sha256": sha256_file(config_path),
        "generated_qc_sha256": sha256_file(qc_path),
        "image_count": 224,
        "source_subject_count": 56,
        "test_used": False,
    }, exclusive=True)
    print("[done] formal samples -> %s" % args.output_dir, flush=True)
    print("[next] run the independent numeric/visual audit; qc_pass is still 0", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Generate frozen Step16D train-only formal samples.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/FORMAL_SYNTHESIS_PROTOCOL.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs/step16d_formal_train56_v1")
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    generate(parser().parse_args())
