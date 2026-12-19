#!/usr/bin/env python3
"""Export a new paired lesion/lesion-null MRI set using the selected parameters."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from step20_common import (
    BRANCH_LESION,
    BRANCH_NULL,
    EXPECTED_INPUT_SHAPE,
    REPO_ROOT,
    STEP_ROOT,
    atomic_torch_save,
    candidate_by_id,
    center_crop_or_pad,
    decode_parent_normalized,
    downsample_blocks,
    ensure_empty_directory,
    file_record,
    load_autoencoder,
    load_stage1,
    load_stage2,
    load_study_protocol,
    load_train_payload,
    low_normalization,
    null_conditions,
    parent_from_parts,
    read_json,
    read_nifti_with_sha256,
    repo_path,
    require_hash,
    residual_scale,
    resolve_path,
    sample_stage1,
    sample_stage2,
    sha256_file,
    tensor_sha256,
    write_csv,
    write_json,
    write_nifti_float32,
)


@torch.inference_mode()
def export(args: argparse.Namespace) -> None:
    protocol, parent = load_study_protocol(args.protocol)
    registered_output = resolve_path(protocol["registered_outputs"]["new_dataset_dir"])
    registered_gate = resolve_path(protocol["registered_outputs"]["parameter_gate"])
    if args.output_dir.resolve() != registered_output or args.parameter_gate.resolve() != registered_gate:
        raise RuntimeError("Export or parameter-gate path differs from the registered protocol.")
    if args.sample_batch_size != int(protocol["screen"]["sample_batch_size"]):
        raise RuntimeError("sample_batch_size differs from the registered runtime contract.")
    gate = read_json(args.parameter_gate)
    if gate.get("status") != "PASS" or gate.get("new_dataset_export_authorized") is not True:
        raise RuntimeError("Parameter-selection gate has not authorized export.")
    if gate.get("test_used") is not False or gate.get("selection_used_step18_test") is not False:
        raise RuntimeError("Parameter selection did not preserve test isolation.")
    selected = candidate_by_id(protocol, str(gate["selected_candidate_id"]))
    if gate.get("selected_parameters") != selected:
        raise RuntimeError("Selected parameters differ from the registered candidate.")
    ensure_empty_directory(args.output_dir)
    started_path = args.output_dir / "EXECUTION_STARTED.json"
    write_json(started_path, {
        "status": "NEW_SYNTHETIC_EXPORT_STARTED",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": file_record(args.protocol),
        "parameter_gate": file_record(args.parameter_gate),
        "test_used": False,
    }, exclusive=True)

    device = torch.device(args.device)
    payload, train_indices = load_train_payload(parent)
    metadata = payload["metadata"]
    train_metadata = [metadata[index] for index in train_indices]
    conditions16 = payload["conditions_16"][train_indices].float()
    conditions64 = payload["conditions_64"][train_indices].float()
    if tuple(conditions16.shape) != (56, 3, 16, 16, 16) or tuple(conditions64.shape) != (56, 3, 64, 64, 64):
        raise RuntimeError("Frozen train-condition shapes changed.")
    null16 = null_conditions(conditions16)
    null64 = null_conditions(conditions64)
    low_mean, low_std = low_normalization(payload, device)
    residual_rms = residual_scale(payload, device)
    stage1_seeds = [int(value) for value in protocol["new_dataset_export"]["stage1_sample_seeds"]]
    stage2_seeds = [int(value) for value in protocol["new_dataset_export"]["stage2_sample_seeds"]]

    lesion_lows: List[torch.Tensor] = []
    null_lows: List[torch.Tensor] = []
    for variant, model_info in enumerate(parent["stage1_models"]):
        model, schedule, _ = load_stage1(resolve_path(model_info["path"]), model_info["sha256"], device)
        print("[Stage1] variant=%d new_seed=%d" % (variant, stage1_seeds[variant]), flush=True)
        lesion_lows.append(sample_stage1(
            model, schedule, conditions16, stage1_seeds[variant], low_mean, low_std, device,
            args.sample_batch_size, int(selected["stage1_ddim_steps"]), float(selected["stage1_guidance_scale"]),
        ))
        null_lows.append(sample_stage1(
            model, schedule, null16, stage1_seeds[variant], low_mean, low_std, device,
            args.sample_batch_size, int(selected["stage1_ddim_steps"]), float(selected["stage1_guidance_scale"]),
        ))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    lesion_low = torch.stack(lesion_lows, dim=1)
    null_low = torch.stack(null_lows, dim=1)

    stage2_info = parent["stage2_model"]
    stage2_model, stage2_schedule, _ = load_stage2(resolve_path(stage2_info["path"]), stage2_info["sha256"], device)
    lesion_residuals: List[torch.Tensor] = []
    null_residuals: List[torch.Tensor] = []
    for variant in range(2):
        print("[Stage2] variant=%d new_seed=%d" % (variant, stage2_seeds[variant]), flush=True)
        lesion_residuals.append(sample_stage2(
            stage2_model, stage2_schedule, lesion_low[:, variant], conditions64, stage2_seeds[variant],
            low_mean, low_std, residual_rms, device, args.sample_batch_size,
            int(selected["stage2_ddim_steps"]), float(selected["stage2_guidance_scale"]),
        ))
        null_residuals.append(sample_stage2(
            stage2_model, stage2_schedule, null_low[:, variant], null64, stage2_seeds[variant],
            low_mean, low_std, residual_rms, device, args.sample_batch_size,
            int(selected["stage2_ddim_steps"]), float(selected["stage2_guidance_scale"]),
        ))
    lesion_residual = torch.stack(lesion_residuals, dim=1)
    null_residual = torch.stack(null_residuals, dim=1)
    del stage2_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tensors = (lesion_low, null_low, lesion_residual, null_residual)
    if not all(bool(torch.isfinite(value).all()) for value in tensors):
        raise RuntimeError("New synthetic generation produced NaN/Inf.")
    lesion_parent = parent_from_parts(lesion_low.flatten(0, 1), lesion_residual.flatten(0, 1)).reshape(56, 2, 2, 64, 64, 64)
    null_parent = parent_from_parts(null_low.flatten(0, 1), null_residual.flatten(0, 1)).reshape(56, 2, 2, 64, 64, 64)
    q_max = max(
        float(downsample_blocks(lesion_residual.flatten(0, 1)).abs().max()),
        float(downsample_blocks(null_residual.flatten(0, 1)).abs().max()),
    )
    low_error = max(
        float((downsample_blocks(lesion_parent.flatten(0, 1)) - lesion_low.flatten(0, 1)).abs().max()),
        float((downsample_blocks(null_parent.flatten(0, 1)) - null_low.flatten(0, 1)).abs().max()),
    )
    thresholds = protocol["numeric_thresholds"]
    if q_max >= float(thresholds["q_residual_D_max_abs_exclusive"]) or low_error >= float(thresholds["parent_low_preservation_max_abs_exclusive"]):
        raise RuntimeError("Generated latents violated the registered multiscale algebraic contract.")

    latent_path = args.output_dir / "new_synthetic_latents.pt"
    atomic_torch_save({
        "schema_version": protocol["schema_version"],
        "status": "NEW_SAMPLES_COMPLETE_REQUIRES_INDEPENDENT_QC",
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
        "selected_candidate": selected,
        "stage1_sample_seeds": stage1_seeds,
        "stage2_sample_seeds": stage2_seeds,
        "q_constraint_max_abs": q_max,
        "low_preservation_max_abs": low_error,
        "paired_noise_between_lesion_and_null": True,
        "test_used": False,
    }, latent_path)

    autoencoder_info = parent["autoencoder"]
    autoencoder = load_autoencoder(resolve_path(autoencoder_info["path"]), device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    lesion_image_dir = args.output_dir / "images" / BRANCH_LESION
    null_image_dir = args.output_dir / "images" / BRANCH_NULL
    lesion_mask_dir = args.output_dir / "annotations" / BRANCH_LESION
    null_mask_path = args.output_dir / "annotations" / BRANCH_NULL / "zero_mask_128.nii.gz"
    write_nifti_float32(null_mask_path, np.zeros(EXPECTED_INPUT_SHAPE, dtype=np.float32))

    manifest: List[Dict[str, Any]] = []
    initial_qc: List[Dict[str, Any]] = []
    sample_index = 0
    for subject_position, source in enumerate(train_metadata):
        subject = str(source["subject_id"])
        source_mask_path = resolve_path(str(source["mask_path"]))
        mask_raw, _, source_mask_hash = read_nifti_with_sha256(source_mask_path)
        lesion_mask = center_crop_or_pad((mask_raw > 0).astype(np.float32), EXPECTED_INPUT_SHAPE, 0.0)
        if int(lesion_mask.sum()) <= 0:
            raise RuntimeError("Lesion-conditioned source mask is empty: %s" % subject)
        lesion_mask_path = lesion_mask_dir / ("%s_conditioning_mask.nii.gz" % subject)
        write_nifti_float32(lesion_mask_path, lesion_mask)
        for variant in range(2):
            for branch, parent_tensor, mask_path in (
                (BRANCH_LESION, lesion_parent, lesion_mask_path),
                (BRANCH_NULL, null_parent, null_mask_path),
            ):
                image = decode_parent_normalized(
                    autoencoder, parent_tensor[subject_position, variant:variant + 1],
                    parent_mean, parent_std, device,
                )
                if image.shape != EXPECTED_INPUT_SHAPE or not np.isfinite(image).all():
                    raise RuntimeError("Decoded image is invalid: %s/%d/%s" % (subject, variant, branch))
                image_dir = lesion_image_dir if branch == BRANCH_LESION else null_image_dir
                image_path = image_dir / ("step20_%s_%s_v%d.nii.gz" % (branch, subject, variant))
                write_nifti_float32(image_path, image)
                row = {
                    "sample_index": sample_index,
                    "sample_id": "step20_%s_%s_v%d" % (branch, subject, variant),
                    "subject_id": subject,
                    "source_subject_id": subject,
                    "source_split": "train",
                    "branch": branch,
                    "lesion_state": 1 if branch == BRANCH_LESION else 0,
                    "variant": variant,
                    "stage1_training_seed": int(parent["stage1_models"][variant]["training_seed"]),
                    "stage1_sample_seed": stage1_seeds[variant],
                    "stage2_training_seed": int(stage2_info["training_seed"]),
                    "stage2_sample_seed": stage2_seeds[variant],
                    **selected,
                    "image_path": repo_path(image_path),
                    "annotation_path": repo_path(mask_path),
                    "annotation_semantics": "conditioning_lesion_mask_not_model_prediction" if branch == BRANCH_LESION else "verified_all_zero_no_lesion_mask",
                    "source_mask_path": repo_path(source_mask_path),
                    "source_mask_sha256": source_mask_hash,
                    "image_sha256": sha256_file(image_path),
                    "annotation_sha256": sha256_file(mask_path),
                    "lesion_voxels": int(lesion_mask.sum()) if branch == BRANCH_LESION else 0,
                    "numeric_qc_pass": 0,
                    "manual_gate_pass": 0,
                    "qc_pass": 0,
                    "status": "PENDING_INDEPENDENT_QC",
                    "test_used": False,
                }
                manifest.append(row)
                initial_qc.append({key: row[key] for key in (
                    "sample_index", "sample_id", "subject_id", "branch", "variant",
                    "image_path", "annotation_path", "numeric_qc_pass", "manual_gate_pass", "qc_pass", "status",
                )})
                sample_index += 1
    del autoencoder
    if len(manifest) != 224 or sample_index != 224:
        raise RuntimeError("Expected exactly 224 new images; observed %d." % len(manifest))

    manifest_path = args.output_dir / "dataset_manifest.csv"
    qc_path = args.output_dir / "dataset_qc.csv"
    write_csv(manifest_path, manifest)
    write_csv(qc_path, initial_qc)
    config_path = args.output_dir / "sampling_config.json"
    write_json(config_path, {
        "schema_version": protocol["schema_version"],
        "status": "NEW_SAMPLES_COMPLETE_REQUIRES_INDEPENDENT_QC",
        "protocol": file_record(args.protocol),
        "parameter_gate": file_record(args.parameter_gate),
        "selected_candidate": selected,
        "latent_payload": file_record(latent_path),
        "manifest": file_record(manifest_path),
        "initial_qc": file_record(qc_path),
        "counts": {"source_subjects": 56, BRANCH_LESION: 112, BRANCH_NULL: 112, "total": 224},
        "latent_tensor_sha256": {
            "lesion_generated_low": tensor_sha256(lesion_low),
            "lesion_generated_residual": tensor_sha256(lesion_residual),
            "null_generated_low": tensor_sha256(null_low),
            "null_generated_residual": tensor_sha256(null_residual),
        },
        "annotation_semantics": "lesion branch exports its conditioning mask as paired annotation; it is not a predicted ground truth",
        "test_used": False,
    }, exclusive=True)
    receipt_path = args.output_dir / "RUN_RECEIPT.json"
    write_json(receipt_path, {
        "status": "NEW_SYNTHETIC_EXPORT_COMPLETE_REQUIRES_QC",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256_file(args.protocol),
        "parameter_gate_sha256": sha256_file(args.parameter_gate),
        "execution_started_sha256": sha256_file(started_path),
        "latent_payload": file_record(latent_path),
        "sampling_config": file_record(config_path),
        "dataset_manifest": file_record(manifest_path),
        "dataset_qc": file_record(qc_path),
        "image_count": 224,
        "test_used": False,
    }, exclusive=True)
    print("[done] new paired synthetic set: %s" % args.output_dir, flush=True)
    print("[counts] lesion=112 null=112 total=224", flush=True)
    print("[next] run the independent Step20 dataset audit", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Export a new Step20 paired lesion/lesion-null MRI set.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/STEP20_PARAMETER_STUDY.json")
    result.add_argument("--parameter-gate", type=Path, default=STEP_ROOT / "evaluation/step20_parameter_study_v1/PARAMETER_SELECTION_GATE.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs/step20_new_synthetic_v1")
    result.add_argument("--sample-batch-size", type=int, default=1)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    export(parser().parse_args())
