#!/usr/bin/env python3
"""Build the fixed-split Step19B exact low/high latent decomposition."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from common import (
    ALGEBRA_TOLERANCE,
    ACTIVE_METADATA_FIELDS,
    CONDITION_CHANNEL_NAMES,
    DECOMPOSITION_FACTOR,
    EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256,
    EXPECTED_FULL_SHAPE,
    EXPECTED_FROZEN_AUTOENCODER_SHA256,
    EXPECTED_FROZEN_LATENT_SHA256,
    EXPECTED_INPUT_SHAPE,
    EXPECTED_LOW_SHAPE,
    SUPPORT_FRACTION_LIMITS,
    SUPPORT_THRESHOLD_FRACTION,
    atomic_torch_save,
    build_anatomical_support,
    center_crop_or_pad,
    channel_mean_std,
    channel_rms,
    downsample_blocks,
    expected_decomposition_contract,
    expected_support_contract,
    geometry_matches,
    make_anatomy_conditions,
    read_nifti_with_sha256,
    resolve_path,
    sha256_file,
    stratified_train_folds,
    torch_load_compatible,
    upsample_blocks,
    validate_metadata,
    verify_train_normalization,
    write_csv,
    write_json,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_VERSION = "step19b_multiscale_v1"


def read_canonical_split(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    subject_ids = [str(row.get("subject_id", "")).strip() for row in rows]
    if len(rows) != 82 or any(not value for value in subject_ids) or len(set(subject_ids)) != 82:
        raise RuntimeError("Canonical split must have exactly 82 non-empty unique subject rows.")
    result = {subject: str(row.get("split", "")).strip().lower() for subject, row in zip(subject_ids, rows)}
    counts = {split: sum(value == split for value in result.values()) for split in ("train", "val", "test")}
    if counts != {"train": 56, "val": 10, "test": 16}:
        raise RuntimeError("Canonical split must contain 82 unique train/val/test subjects.")
    return result


def verify_canonical_split(metadata: List[Dict[str, Any]], canonical: Dict[str, str]) -> None:
    actual = {str(row["subject_id"]): str(row["split"]).lower() for row in metadata}
    active_canonical = {subject: split for subject, split in canonical.items() if split in {"train", "val"}}
    if actual != active_canonical:
        missing = sorted(set(active_canonical) - set(actual))
        extra = sorted(set(actual) - set(active_canonical))
        changed = sorted(subject for subject in set(actual) & set(active_canonical) if actual[subject] != active_canonical[subject])
        raise RuntimeError(
            "Latent metadata differs from canonical split: missing=%r extra=%r changed=%r" % (missing, extra, changed)
        )


def build(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError("Output directory is non-empty: %s. Use a new directory or --overwrite." % output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not math.isclose(
        args.support_threshold_fraction,
        SUPPORT_THRESHOLD_FRACTION,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "The frozen Step19B schema requires support_threshold_fraction=%.6g; "
            "a different threshold needs a separately named exploratory arm/schema."
            % SUPPORT_THRESHOLD_FRACTION
        )

    latent_sha256 = sha256_file(args.latent_path)
    autoencoder_sha256 = sha256_file(args.autoencoder_checkpoint)
    autoencoder_implementation_sha256 = sha256_file(args.autoencoder_implementation)
    split_sha256 = sha256_file(args.canonical_split)
    if latent_sha256 != EXPECTED_FROZEN_LATENT_SHA256:
        raise RuntimeError(
            "Latent payload identity mismatch: observed=%s expected=%s"
            % (latent_sha256, EXPECTED_FROZEN_LATENT_SHA256)
        )
    if autoencoder_sha256 != EXPECTED_FROZEN_AUTOENCODER_SHA256:
        raise RuntimeError(
            "Frozen autoencoder identity mismatch: observed=%s expected=%s"
            % (autoencoder_sha256, EXPECTED_FROZEN_AUTOENCODER_SHA256)
        )
    if autoencoder_implementation_sha256 != EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256:
        raise RuntimeError(
            "Frozen autoencoder implementation identity mismatch: observed=%s expected=%s"
            % (autoencoder_implementation_sha256, EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256)
        )
    latent_payload = torch_load_compatible(args.latent_path, "cpu")
    autoencoder_checkpoint = torch_load_compatible(args.autoencoder_checkpoint, "cpu")

    if latent_payload.get("latent_source") != "mu":
        raise RuntimeError("Step19B requires deterministic Step14D mu latents.")
    latents = latent_payload.get("latents")
    metadata = latent_payload.get("metadata") or []
    if not isinstance(latents, torch.Tensor) or tuple(latents.shape) != (66, *EXPECTED_FULL_SHAPE):
        raise RuntimeError("Expected physically isolated source latents [66,2,64,64,64]; got %r." % (getattr(latents, "shape", None),))
    latents = latents.float().contiguous()
    source_split_indices = validate_metadata(metadata, {"train": 56, "val": 10})
    canonical = read_canonical_split(args.canonical_split)
    verify_canonical_split(metadata, canonical)

    # Test values remain sealed: only train/validation source tensors are
    # inspected for numeric validity during Phase A.
    active_source_indices = [
        index for index, row in enumerate(metadata) if str(row["split"]).lower() in {"train", "val"}
    ]
    if not torch.isfinite(latents[active_source_indices]).all():
        raise RuntimeError("Train/validation source latents contain NaN/Inf.")

    checkpoint_model_config = autoencoder_checkpoint.get("model_config") or {}
    embedded_autoencoder = latent_payload.get("autoencoder") or {}
    if embedded_autoencoder.get("model_config") != checkpoint_model_config:
        raise RuntimeError("Latent payload model contract differs from the supplied frozen autoencoder.")
    required_autoencoder = {
        "input_shape": [128, 128, 128],
        "latent_channels": 2,
        "spatial_downsample": 2,
    }
    for key, expected in required_autoencoder.items():
        actual = checkpoint_model_config.get(key)
        if key == "input_shape":
            actual = list(actual or [])
        else:
            actual = int(actual) if actual is not None else None
        if actual != expected:
            raise RuntimeError("Frozen autoencoder %s=%r; expected %r." % (key, actual, expected))

    embedded_checkpoint = str(embedded_autoencoder.get("checkpoint", "")).replace("\\", "/")
    if not embedded_checkpoint.endswith("19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt"):
        raise RuntimeError("Latent payload does not declare the frozen Step19B converted checkpoint path.")
    if int(embedded_autoencoder.get("epoch", -1)) != 98:
        raise RuntimeError("Latent payload was not exported from the selected seed20260729 epoch-98 checkpoint.")
    parent_mean, parent_std = verify_train_normalization(latent_payload, latents, source_split_indices["train"])

    # Test is physically excluded from every Phase-A payload.  It will be
    # materialized only by a separate post-freeze test builder.
    active_metadata: List[Dict[str, Any]] = []
    for active_index, source_index in enumerate(active_source_indices):
        source_row = dict(metadata[source_index])
        missing_fields = sorted(set(ACTIVE_METADATA_FIELDS[:-2]) - set(source_row))
        if missing_fields:
            raise RuntimeError("Frozen source metadata is missing fields: %r" % missing_fields)
        row = {key: source_row[key] for key in ACTIVE_METADATA_FIELDS[:-2]}
        # ``index`` always addresses tensors in the current payload.  The
        # original 82-case position remains available only as ``source_index``
        # for independently recomputing targets from the frozen source.
        row["index"] = active_index
        row["source_index"] = source_index
        active_metadata.append(row)
    split_indices = validate_metadata(active_metadata, {"train": 56, "val": 10})

    condition_64: List[torch.Tensor] = []
    condition_16: List[torch.Tensor] = []
    audit_rows: List[Dict[str, Any]] = []
    lesion_fractions: List[float] = []
    source_file_manifest: List[Dict[str, str]] = []
    support_low, support_high = SUPPORT_FRACTION_LIMITS
    for index, row in enumerate(active_metadata):
        image_path = resolve_path(str(row.get("image_path", "")), args.data_root, REPO_ROOT)
        mask_path = resolve_path(str(row.get("mask_path", "")), args.data_root, REPO_ROOT)
        image, image_geometry, image_sha256 = read_nifti_with_sha256(image_path)
        lesion_raw, mask_geometry, mask_sha256 = read_nifti_with_sha256(mask_path)
        source_file_manifest.append(
            {
                "subject_id": str(row["subject_id"]),
                "split": str(row["split"]),
                "image_sha256": image_sha256,
                "mask_sha256": mask_sha256,
            }
        )
        geometry_ok = geometry_matches(image_geometry, mask_geometry)
        if not geometry_ok:
            raise RuntimeError("Image/mask geometry mismatch for subject %s." % row["subject_id"])
        image = center_crop_or_pad(image, EXPECTED_INPUT_SHAPE, fill=0.0)
        lesion = center_crop_or_pad((lesion_raw > 0).astype(np.float32), EXPECTED_INPUT_SHAPE, fill=0.0) > 0
        support, support_stats = build_anatomical_support(
            image, lesion, threshold_fraction=args.support_threshold_fraction
        )
        support_fraction = float(support.mean())
        if not support_low <= support_fraction <= support_high:
            raise RuntimeError(
                "Subject %s anatomical support %.6f is outside preregistered [%.2f,%.2f]."
                % (row["subject_id"], support_fraction, support_low, support_high)
            )
        if np.any(lesion & ~(support > 0)):
            raise RuntimeError("Lesion is not contained in anatomical support for subject %s." % row["subject_id"])
        cond64 = make_anatomy_conditions(lesion, support, 64)
        cond16 = make_anatomy_conditions(lesion, support, 16)
        condition_64.append(cond64)
        condition_16.append(cond16)
        lesion_fraction = float(lesion.mean())
        lesion_fractions.append(lesion_fraction)
        audit_rows.append(
            {
                "index": index,
                "subject_id": str(row["subject_id"]),
                "split": str(row["split"]),
                "image_path": str(image_path).replace("\\", "/"),
                "mask_path": str(mask_path).replace("\\", "/"),
                "image_sha256": image_sha256,
                "mask_sha256": mask_sha256,
                "geometry_match": geometry_ok,
                "shape": "x".join(str(value) for value in image.shape),
                "spacing": "x".join("%.6g" % value for value in image_geometry["spacing"]),
                "lesion_voxels_128": int(lesion.sum()),
                "lesion_fraction_128": lesion_fraction,
                "support_fraction_128": support_fraction,
                "support_background_level": support_stats["background_level"],
                "support_dynamic_range": support_stats["dynamic_range"],
                "support_threshold_margin": support_stats["threshold_margin"],
                "support_candidate_fraction": support_stats["candidate_fraction"],
                "lesion_added_voxels": support_stats["lesion_added_voxels"],
                "lesion_added_fraction_of_lesion": support_stats["lesion_added_fraction_of_lesion"],
                "support_centroid_x_fraction": support_stats["centroid_x_fraction"],
                "support_centroid_y_fraction": support_stats["centroid_y_fraction"],
                "support_centroid_z_fraction": support_stats["centroid_z_fraction"],
                "lesion_fraction_64_sum": float(cond64[0].sum()),
                "lesion_presence_voxels_64": int((cond64[1] > 0).sum()),
                "support_fraction_64_sum": float(cond64[2].sum()),
                "lesion_fraction_16_sum": float(cond16[0].sum()),
                "lesion_presence_voxels_16": int((cond16[1] > 0).sum()),
                "support_fraction_16_sum": float(cond16[2].sum()),
            }
        )

    conditions64 = torch.stack(condition_64).float().contiguous()
    conditions16 = torch.stack(condition_16).float().contiguous()
    if tuple(conditions64.shape) != (66, 3, 64, 64, 64):
        raise RuntimeError("Unexpected 64^3 condition shape: %r" % (tuple(conditions64.shape),))
    if tuple(conditions16.shape) != (66, 3, 16, 16, 16):
        raise RuntimeError("Unexpected 16^3 condition shape: %r" % (tuple(conditions16.shape),))
    for name, value in (("conditions64", conditions64), ("conditions16", conditions16)):
        if not torch.isfinite(value).all() or float(value.min()) < 0 or float(value.max()) > 1:
            raise RuntimeError("%s must be finite in [0,1]." % name)
    train_condition_std_16 = conditions16[split_indices["train"]].std(dim=(0, 2, 3, 4), unbiased=False)
    if (train_condition_std_16 < 1e-4).any():
        raise RuntimeError("At least one 16^3 condition channel is effectively constant on train.")

    low_targets = torch.empty((66, *EXPECTED_LOW_SHAPE), dtype=torch.float32)
    residual_targets = torch.empty((66, *EXPECTED_FULL_SHAPE), dtype=torch.float32)
    reconstruction_max_abs = 0.0
    residual_block_mean_max_abs = 0.0
    for index, source_index in enumerate(active_source_indices):
        normalized = (latents[source_index : source_index + 1] - parent_mean) / parent_std
        # Compute the projector in float64, then store float32.  A pure float32
        # subtraction can accumulate block-mean error slightly above 1e-6 for
        # this payload even though the algebra is exact.
        normalized64 = normalized.double()
        low = downsample_blocks(normalized64, DECOMPOSITION_FACTOR).float()
        low_up = upsample_blocks(low.double(), DECOMPOSITION_FACTOR)
        residual = (normalized64 - low_up).float()
        reconstruction = low_up + residual
        reconstruction_max_abs = max(
            reconstruction_max_abs, float((normalized64 - reconstruction.double()).abs().max())
        )
        residual_block_mean_max_abs = max(
            residual_block_mean_max_abs,
            float(downsample_blocks(residual, DECOMPOSITION_FACTOR).abs().max()),
        )
        low_targets[index].copy_(low[0])
        residual_targets[index].copy_(residual[0])
    if reconstruction_max_abs >= ALGEBRA_TOLERANCE:
        raise RuntimeError("Exact reconstruction error %.9g exceeds %.1e." % (reconstruction_max_abs, ALGEBRA_TOLERANCE))
    if residual_block_mean_max_abs >= ALGEBRA_TOLERANCE:
        raise RuntimeError(
            "Residual block mean %.9g exceeds %.1e." % (residual_block_mean_max_abs, ALGEBRA_TOLERANCE)
        )

    low_mean, low_std = channel_mean_std(low_targets, split_indices["train"])
    residual_scale = channel_rms(residual_targets, split_indices["train"])
    residual_global_mean = residual_targets[split_indices["train"]].mean(dim=(0, 2, 3, 4))
    if float(residual_global_mean.abs().max()) >= ALGEBRA_TOLERANCE:
        raise RuntimeError("Train residual mean is inconsistent with Q-subspace construction.")

    fold_assignment = stratified_train_folds(active_metadata, split_indices["train"], lesion_fractions, folds=5)
    enriched_metadata: List[Dict[str, Any]] = []
    for row in active_metadata:
        copy = dict(row)
        subject = str(row["subject_id"])
        copy["oof_fold"] = fold_assignment.get(subject)
        enriched_metadata.append(copy)
    fold_counts = {
        str(fold): sum(1 for value in fold_assignment.values() if value == fold)
        for fold in range(5)
    }

    source_file_manifest_text = json.dumps(source_file_manifest, sort_keys=True, separators=(",", ":"))
    source_file_manifest_sha256 = hashlib.sha256(source_file_manifest_text.encode("utf-8")).hexdigest().upper()
    source_provenance = {
        "latent_path": str(args.latent_path).replace("\\", "/"),
        "latent_sha256": latent_sha256,
        "autoencoder_checkpoint": str(args.autoencoder_checkpoint).replace("\\", "/"),
        "autoencoder_sha256": autoencoder_sha256,
        "autoencoder_implementation": str(args.autoencoder_implementation).replace("\\", "/"),
        "autoencoder_implementation_sha256": autoencoder_implementation_sha256,
        "canonical_split": str(args.canonical_split).replace("\\", "/"),
        "canonical_split_sha256": split_sha256,
        "latent_source": "mu",
        "autoencoder_model_config": checkpoint_model_config,
        "identity_binding": "Step19B integration-contract latent/checkpoint/decoder SHA256 plus embedded checkpoint path/epoch/model_config",
        "source_file_manifest": source_file_manifest,
        "source_file_manifest_sha256": source_file_manifest_sha256,
        "source_file_manifest_split": "train_and_validation_only",
    }
    decomposition_contract = expected_decomposition_contract()
    support_contract = expected_support_contract()
    normalization = {
        "parent": {
            "fit_split": "train",
            "channel_mean": parent_mean.flatten(),
            "channel_std": parent_std.flatten(),
        },
        "low": {
            "fit_split": "train",
            "channel_mean": low_mean,
            "channel_std": low_std,
        },
        "residual": {
            "fit_split": "train",
            "centering": False,
            "channel_rms_scale": residual_scale,
            "train_channel_mean_audit": residual_global_mean,
            "reason": "centering would violate D(residual)=0; scale-only normalization preserves Q subspace",
        },
    }
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "low_targets": low_targets,
        "residual_targets": residual_targets,
        "conditions_64": conditions64,
        "conditions_16": conditions16,
        "condition_channel_names": CONDITION_CHANNEL_NAMES,
        "metadata": enriched_metadata,
        "split_indices": split_indices,
        "oof_fold_assignment": fold_assignment,
        "normalization": normalization,
        "decomposition_contract": decomposition_contract,
        "support_contract": support_contract,
        "source_provenance": source_provenance,
        "test_isolation": {
            "test_physically_excluded_from_payload": True,
            "payload_splits": ["train", "val"],
            "locked_test_count": 16,
            "locked_test_subject_ids": sorted(subject for subject, split in canonical.items() if split == "test"),
            "test_used_for_statistics": False,
            "test_used_for_training": False,
            "test_used_for_checkpoint_selection": False,
        },
    }
    full_path = output_dir / "step19b_multiscale_latents.pt"
    conditions_path = output_dir / "step19b_conditions_only.pt"
    atomic_torch_save(payload, full_path)
    atomic_torch_save(
        {
            "schema_version": SCHEMA_VERSION,
            "conditions_64": conditions64,
            "conditions_16": conditions16,
            "condition_channel_names": CONDITION_CHANNEL_NAMES,
            "metadata": enriched_metadata,
            "split_indices": split_indices,
            "support_contract": support_contract,
            "source_provenance": source_provenance,
            "test_isolation": payload["test_isolation"],
            "sampling_only": True,
        },
        conditions_path,
    )
    write_csv(output_dir / "case_contract_audit.csv", audit_rows)
    write_csv(output_dir / "metadata.csv", enriched_metadata)
    summary = {
        "status": "BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT",
        "schema_version": SCHEMA_VERSION,
        "num_cases": 66,
        "locked_test_cases": 16,
        "split_counts": {key: len(value) for key, value in split_indices.items()},
        "low_shape": list(low_targets.shape),
        "residual_shape": list(residual_targets.shape),
        "condition_16_shape": list(conditions16.shape),
        "condition_64_shape": list(conditions64.shape),
        "condition_channel_names": CONDITION_CHANNEL_NAMES,
        "train_condition_std_16": train_condition_std_16,
        "reconstruction_max_abs": reconstruction_max_abs,
        "residual_block_mean_max_abs": residual_block_mean_max_abs,
        "normalization": normalization,
        "oof_fold_counts": fold_counts,
        "source_provenance": source_provenance,
        "support_contract": support_contract,
        "decomposition_contract": decomposition_contract,
        "output_path": full_path,
        "conditions_only_path": conditions_path,
    }
    write_json(output_dir / "build_summary.json", summary)
    (output_dir / "BUILD_PASS.txt").write_text("BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT\n", encoding="utf-8")
    print("[done] Step19B build complete; independent audit is mandatory: %s" % output_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Build Step19B exact multiscale latent dataset.")
    result.add_argument(
        "--latent-path",
        type=Path,
        default=REPO_ROOT / "code/ultra/19b_external_anatomy_generation/integration/reencoded_train_val/reencoded_latents.pt",
    )
    result.add_argument(
        "--autoencoder-checkpoint",
        type=Path,
        default=REPO_ROOT / "code/ultra/19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt",
    )
    result.add_argument(
        "--autoencoder-implementation",
        type=Path,
        default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py",
    )
    result.add_argument(
        "--canonical-split",
        type=Path,
        default=REPO_ROOT / "code/ultra/18_downstream_validation/datasets/step18_split_final/holdout/subject_split.csv",
    )
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "code/ultra/19b_external_anatomy_generation/dataset",
    )
    result.add_argument("--support-threshold-fraction", type=float, default=SUPPORT_THRESHOLD_FRACTION)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    build(parser().parse_args())
