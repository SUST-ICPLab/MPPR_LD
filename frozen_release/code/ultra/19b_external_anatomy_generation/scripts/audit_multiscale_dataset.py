#!/usr/bin/env python3
"""Independent numeric and visual-ready audit for the Step19B dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from common import (
    ALGEBRA_TOLERANCE,
    ACTIVE_METADATA_FIELDS,
    CONDITION_CHANNEL_NAMES,
    CONDITIONS_ONLY_PAYLOAD_KEYS,
    DECOMPOSITION_FACTOR,
    EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256,
    EXPECTED_FULL_SHAPE,
    EXPECTED_FROZEN_AUTOENCODER_SHA256,
    EXPECTED_FROZEN_LATENT_SHA256,
    EXPECTED_INPUT_SHAPE,
    EXPECTED_LOW_SHAPE,
    FULL_PAYLOAD_KEYS,
    SUPPORT_BACKGROUND_HISTOGRAM_BINS,
    SUPPORT_FRACTION_LIMITS,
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


def read_canonical(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    subject_ids = [str(row.get("subject_id", "")).strip() for row in rows]
    if len(rows) != 82 or any(not value for value in subject_ids) or len(set(subject_ids)) != 82:
        raise RuntimeError("Canonical split must contain exactly 82 unique subjects.")
    result = {subject: str(row.get("split", "")).strip().lower() for subject, row in zip(subject_ids, rows)}
    counts = {split: sum(value == split for value in result.values()) for split in ("train", "val", "test")}
    if counts != {"train": 56, "val": 10, "test": 16}:
        raise RuntimeError("Canonical split count mismatch: %r" % counts)
    return result


def close(left: torch.Tensor, right: torch.Tensor, tolerance: float = 1e-6) -> bool:
    return bool(torch.allclose(left.float(), right.float(), atol=tolerance, rtol=tolerance))


def robust_display(array: np.ndarray) -> np.ndarray:
    finite = array[np.isfinite(array)]
    low, high = np.percentile(finite, [1, 99])
    if high <= low:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((np.nan_to_num(array, nan=low) - low) / (high - low), 0.0, 1.0).astype(np.float32)


def panel(
    display: np.ndarray,
    support: np.ndarray,
    lesion: np.ndarray,
    axis: int,
    index: int,
    label: str,
) -> Image.Image:
    gray = np.rot90(np.take(display, index, axis=axis))
    support_slice = np.rot90(np.take(support, index, axis=axis)) > 0
    lesion_slice = np.rot90(np.take(lesion, index, axis=axis)) > 0
    rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)
    rgb[support_slice] = (
        0.68 * rgb[support_slice] + 0.32 * np.asarray([25, 220, 70], dtype=np.float32)
    ).astype(np.uint8)
    rgb[lesion_slice] = (
        0.20 * rgb[lesion_slice] + 0.80 * np.asarray([255, 25, 25], dtype=np.float32)
    ).astype(np.uint8)
    image = Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (256, 282), "black")
    canvas.paste(image, (0, 26))
    ImageDraw.Draw(canvas).text((5, 6), label, fill="white")
    return canvas


def write_train_only_montage(
    output: Path,
    cases: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, float]],
) -> List[str]:
    ordered = sorted(cases, key=lambda item: (item[4], item[0]))
    positions = np.linspace(0, len(ordered) - 1, 6).round().astype(int).tolist()
    selected = [ordered[position] for position in positions]
    montage = Image.new("RGB", (256 * 3, 282 * len(selected)), "black")
    axes = ((0, "sag"), (1, "cor"), (2, "axi"))
    selected_ids = []
    for row_index, (subject, image, lesion, support, fraction) in enumerate(selected):
        selected_ids.append(subject)
        coordinates = np.argwhere(lesion > 0)
        location = (
            tuple(int(round(value)) for value in coordinates.mean(axis=0))
            if coordinates.size
            else tuple(int(round(value)) for value in np.argwhere(support > 0).mean(axis=0))
        )
        display = robust_display(image)
        for column, (axis, axis_name) in enumerate(axes):
            item = panel(
                display,
                support,
                lesion,
                axis,
                location[axis],
                "%s %s=%d support=%.3f" % (subject, axis_name, location[axis], fraction),
            )
            montage.paste(item, (column * 256, row_index * 282))
    output.parent.mkdir(parents=True, exist_ok=True)
    montage.save(output)
    return selected_ids


def audit(args: argparse.Namespace) -> None:
    flags: List[str] = []
    dataset = torch_load_compatible(args.dataset, "cpu")
    sampling_dataset = torch_load_compatible(args.conditions_only, "cpu")
    source = torch_load_compatible(args.latent_path, "cpu")
    if not isinstance(dataset, dict) or set(dataset) != FULL_PAYLOAD_KEYS:
        observed = set(dataset) if isinstance(dataset, dict) else {type(dataset).__name__}
        flags.append("full_payload_keys:%r" % sorted(observed, key=str))
    if not isinstance(sampling_dataset, dict) or set(sampling_dataset) != CONDITIONS_ONLY_PAYLOAD_KEYS:
        observed = set(sampling_dataset) if isinstance(sampling_dataset, dict) else {type(sampling_dataset).__name__}
        flags.append("conditions_only_payload_keys:%r" % sorted(observed, key=str))
    low = dataset.get("low_targets")
    residual = dataset.get("residual_targets")
    condition64 = dataset.get("conditions_64")
    condition16 = dataset.get("conditions_16")
    metadata = dataset.get("metadata") or []
    source_latents = source.get("latents")
    source_metadata = source.get("metadata") or []

    expected_shapes = {
        "low": (66, *EXPECTED_LOW_SHAPE),
        "residual": (66, *EXPECTED_FULL_SHAPE),
        "condition64": (66, 3, 64, 64, 64),
        "condition16": (66, 3, 16, 16, 16),
        "source_latents": (66, *EXPECTED_FULL_SHAPE),
    }
    tensors = {
        "low": low,
        "residual": residual,
        "condition64": condition64,
        "condition16": condition16,
        "source_latents": source_latents,
    }
    for name, expected in expected_shapes.items():
        value = tensors[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected:
            flags.append("%s_shape:%r" % (name, getattr(value, "shape", None)))
        elif name != "source_latents" and not torch.isfinite(value).all():
            flags.append("%s_nonfinite" % name)
    if flags:
        write_json(args.output_dir / "audit_summary.json", {"status": "FAIL", "flags": flags})
        raise SystemExit("Step19B basic tensor audit failed: %r" % flags)

    split_indices = validate_metadata(metadata, {"train": 56, "val": 10})
    source_indices = validate_metadata(source_metadata, {"train": 56, "val": 10})
    if dataset.get("split_indices") != split_indices:
        flags.append("stored_split_indices_mismatch")
    for active_index, row in enumerate(metadata):
        if set(row) != set(ACTIVE_METADATA_FIELDS):
            flags.append("active_metadata_fields:%s" % row.get("subject_id", active_index))
        try:
            stored_index = int(row.get("index", -1))
        except (TypeError, ValueError):
            stored_index = -1
        if stored_index != active_index:
            flags.append("active_metadata_index:%s" % row.get("subject_id", active_index))
    metadata_core = [
        {key: row.get(key) for key in ("subject_id", "dataset", "split", "image_path", "mask_path", "latent_source")}
        for row in metadata
    ]
    source_core = []
    for row in metadata:
        source_index = int(row.get("source_index", -1))
        if not 0 <= source_index < len(source_metadata):
            flags.append("invalid_source_index:%r" % source_index)
            source_core.append({})
            continue
        source_row = source_metadata[source_index]
        source_core.append(
            {key: source_row.get(key) for key in ("subject_id", "dataset", "split", "image_path", "mask_path", "latent_source")}
        )
    if metadata_core != source_core:
        flags.append("source_metadata_mismatch")
    valid_source_positions = [
        int(row["source_index"])
        for row in metadata
        if isinstance(row.get("source_index"), (int, np.integer))
        and 0 <= int(row["source_index"]) < len(source_metadata)
    ]
    if len(valid_source_positions) != 66 or not torch.isfinite(source_latents[valid_source_positions]).all():
        flags.append("active_source_latents_nonfinite_or_unmapped")
    canonical = read_canonical(args.canonical_split)
    actual_split = {str(row["subject_id"]): str(row["split"]).lower() for row in metadata}
    expected_active_split = {subject: split for subject, split in canonical.items() if split in {"train", "val"}}
    if actual_split != expected_active_split:
        flags.append("canonical_split_mismatch")
    if dataset.get("condition_channel_names") != CONDITION_CHANNEL_NAMES:
        flags.append("condition_channel_names")
    if dataset.get("schema_version") != "step19b_multiscale_v1":
        flags.append("schema_version")
    if sampling_dataset.get("schema_version") != dataset.get("schema_version"):
        flags.append("sampling_schema_version")
    if sampling_dataset.get("sampling_only") is not True:
        flags.append("sampling_only_marker")
    if sampling_dataset.get("condition_channel_names") != CONDITION_CHANNEL_NAMES:
        flags.append("sampling_condition_channel_names")
    if sampling_dataset.get("metadata") != metadata:
        flags.append("sampling_metadata")
    if sampling_dataset.get("split_indices") != split_indices:
        flags.append("sampling_split_indices")
    if sampling_dataset.get("source_provenance") != dataset.get("source_provenance"):
        flags.append("sampling_source_provenance")
    if sampling_dataset.get("test_isolation") != dataset.get("test_isolation"):
        flags.append("sampling_test_isolation")
    if dataset.get("support_contract") != expected_support_contract():
        flags.append("support_contract")
    if sampling_dataset.get("support_contract") != expected_support_contract():
        flags.append("sampling_support_contract")
    if dataset.get("decomposition_contract") != expected_decomposition_contract():
        flags.append("decomposition_contract")
    for key, expected in (("conditions_64", condition64), ("conditions_16", condition16)):
        observed = sampling_dataset.get(key)
        if not isinstance(observed, torch.Tensor) or not torch.equal(observed, expected):
            flags.append("sampling_%s" % key)
    isolation = dataset.get("test_isolation") or {}
    expected_locked_ids = sorted(subject for subject, split in canonical.items() if split == "test")
    required_isolation = {
        "test_physically_excluded_from_payload": True,
        "payload_splits": ["train", "val"],
        "locked_test_count": 16,
        "locked_test_subject_ids": expected_locked_ids,
        "test_used_for_statistics": False,
        "test_used_for_training": False,
        "test_used_for_checkpoint_selection": False,
    }
    if isolation != required_isolation:
        flags.append("test_isolation_contract")

    source_provenance = dataset.get("source_provenance") or {}
    observed_hashes = {
        "latent_sha256": sha256_file(args.latent_path),
        "autoencoder_sha256": sha256_file(args.autoencoder_checkpoint),
        "autoencoder_implementation_sha256": sha256_file(args.autoencoder_implementation),
        "canonical_split_sha256": sha256_file(args.canonical_split),
    }
    if observed_hashes["latent_sha256"] != EXPECTED_FROZEN_LATENT_SHA256:
        flags.append("unexpected_frozen_latent_identity")
    if observed_hashes["autoencoder_sha256"] != EXPECTED_FROZEN_AUTOENCODER_SHA256:
        flags.append("unexpected_frozen_autoencoder_identity")
    if observed_hashes["autoencoder_implementation_sha256"] != EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256:
        flags.append("unexpected_autoencoder_implementation_identity")
    for key, observed in observed_hashes.items():
        if source_provenance.get(key) != observed:
            flags.append("provenance_%s" % key)
    autoencoder_checkpoint = torch_load_compatible(args.autoencoder_checkpoint, "cpu")
    checkpoint_model_config = autoencoder_checkpoint.get("model_config") or {}
    embedded_autoencoder = source.get("autoencoder") or {}
    if source_provenance.get("latent_source") != "mu" or source.get("latent_source") != "mu":
        flags.append("latent_source")
    if source_provenance.get("autoencoder_model_config") != checkpoint_model_config:
        flags.append("provenance_autoencoder_model_config")
    if embedded_autoencoder.get("model_config") != checkpoint_model_config:
        flags.append("source_autoencoder_model_config")
    if int(embedded_autoencoder.get("epoch", -1)) != 98:
        flags.append("source_autoencoder_epoch")
    if not str(embedded_autoencoder.get("checkpoint", "")).replace("\\", "/").endswith(
        "19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt"
    ):
        flags.append("source_autoencoder_checkpoint")
    if source_provenance.get("source_file_manifest_split") != "train_and_validation_only":
        flags.append("source_file_manifest_split")
    if source_provenance.get("identity_binding") != (
        "Step19B integration-contract latent/checkpoint/decoder SHA256 plus embedded checkpoint path/epoch/model_config"
    ):
        flags.append("identity_binding")

    source_latents = source_latents.float()
    parent_mean, parent_std = verify_train_normalization(source, source_latents, source_indices["train"])
    normalization = dataset.get("normalization") or {}
    parent_norm = normalization.get("parent") or {}
    stored_low = normalization.get("low") or {}
    stored_residual = normalization.get("residual") or {}
    if set(normalization) != {"parent", "low", "residual"}:
        flags.append("normalization_keys")
    if set(parent_norm) != {"fit_split", "channel_mean", "channel_std"}:
        flags.append("parent_normalization_keys")
    if set(stored_low) != {"fit_split", "channel_mean", "channel_std"}:
        flags.append("low_normalization_keys")
    if set(stored_residual) != {
        "fit_split",
        "centering",
        "channel_rms_scale",
        "train_channel_mean_audit",
        "reason",
    }:
        flags.append("residual_normalization_keys")
    if parent_norm.get("fit_split") != "train":
        flags.append("parent_normalization_fit_split")
    if not close(torch.as_tensor(parent_norm.get("channel_mean")), parent_mean.flatten(), 1e-5):
        flags.append("parent_mean")
    if not close(torch.as_tensor(parent_norm.get("channel_std")), parent_std.flatten(), 1e-5):
        flags.append("parent_std")

    low_mean, low_std = channel_mean_std(low, split_indices["train"])
    if stored_low.get("fit_split") != "train":
        flags.append("low_normalization_fit_split")
    if not close(torch.as_tensor(stored_low.get("channel_mean")), low_mean, 1e-5):
        flags.append("low_mean")
    if not close(torch.as_tensor(stored_low.get("channel_std")), low_std, 1e-5):
        flags.append("low_std")

    residual_scale = channel_rms(residual, split_indices["train"])
    residual_train_mean = residual[split_indices["train"]].mean(dim=(0, 2, 3, 4))
    if stored_residual.get("fit_split") != "train" or stored_residual.get("centering") is not False:
        flags.append("residual_normalization_contract")
    if not close(torch.as_tensor(stored_residual.get("channel_rms_scale")), residual_scale, 1e-5):
        flags.append("residual_scale")
    if not close(
        torch.as_tensor(stored_residual.get("train_channel_mean_audit")),
        residual_train_mean,
        ALGEBRA_TOLERANCE,
    ):
        flags.append("residual_train_mean_audit")
    if float(residual_train_mean.abs().max()) >= ALGEBRA_TOLERANCE:
        flags.append("residual_train_mean_nonzero")

    reconstruction_max = 0.0
    residual_block_mean_max = 0.0
    low_recompute_max = 0.0
    for index, row in enumerate(metadata):
        source_index = int(row["source_index"])
        normalized = (source_latents[source_index : source_index + 1] - parent_mean) / parent_std
        # Reproduce the declared projector arithmetic exactly: normalization is
        # defined by the float32 parent payload, while D/U and the identity
        # check are evaluated in float64 before the stored targets are compared.
        # A float32 avg_pool3d audit can differ by one ULP above 1e-6 solely due
        # to accumulation order, which is not a decomposition-contract failure.
        normalized64 = normalized.double()
        expected_low = downsample_blocks(normalized64, DECOMPOSITION_FACTOR).float()
        reconstruction = upsample_blocks(
            low[index : index + 1].double(), DECOMPOSITION_FACTOR
        ) + residual[index : index + 1].double()
        low_recompute_max = max(low_recompute_max, float((expected_low - low[index : index + 1]).abs().max()))
        reconstruction_max = max(reconstruction_max, float((normalized64 - reconstruction).abs().max()))
        residual_block_mean_max = max(
            residual_block_mean_max,
            float(downsample_blocks(residual[index : index + 1], DECOMPOSITION_FACTOR).abs().max()),
        )
    if low_recompute_max >= ALGEBRA_TOLERANCE:
        flags.append("low_recompute_max:%.9g" % low_recompute_max)
    if reconstruction_max >= ALGEBRA_TOLERANCE:
        flags.append("reconstruction_max:%.9g" % reconstruction_max)
    if residual_block_mean_max >= ALGEBRA_TOLERANCE:
        flags.append("residual_block_mean_max:%.9g" % residual_block_mean_max)

    for name, tensor in (("condition64", condition64), ("condition16", condition16)):
        if float(tensor.min()) < 0 or float(tensor.max()) > 1:
            flags.append("%s_range" % name)
        train_std = tensor[split_indices["train"]].std(dim=(0, 2, 3, 4), unbiased=False)
        if (train_std < 1e-4).any():
            flags.append("%s_constant_channel:%r" % (name, train_std.tolist()))

    audit_rows: List[Dict[str, Any]] = []
    train_visual_cases: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = []
    condition64_recompute_max = 0.0
    condition16_recompute_max = 0.0
    support_low, support_high = SUPPORT_FRACTION_LIMITS
    recomputed_source_manifest: List[Dict[str, str]] = []
    recomputed_lesion_fractions: List[float] = []
    for index, row in enumerate(metadata):
        image_path = resolve_path(str(row.get("image_path", "")), args.data_root, REPO_ROOT)
        mask_path = resolve_path(str(row.get("mask_path", "")), args.data_root, REPO_ROOT)
        image_raw, image_geometry, image_sha256 = read_nifti_with_sha256(image_path)
        lesion_raw, lesion_geometry, mask_sha256 = read_nifti_with_sha256(mask_path)
        recomputed_source_manifest.append(
            {
                "subject_id": str(row["subject_id"]),
                "split": str(row["split"]),
                "image_sha256": image_sha256,
                "mask_sha256": mask_sha256,
            }
        )
        geometry_ok = geometry_matches(image_geometry, lesion_geometry)
        image = center_crop_or_pad(image_raw, EXPECTED_INPUT_SHAPE, fill=0.0)
        lesion = center_crop_or_pad((lesion_raw > 0).astype(np.float32), EXPECTED_INPUT_SHAPE, fill=0.0) > 0
        support, support_stats = build_anatomical_support(
            image,
            lesion,
            threshold_fraction=expected_support_contract()["threshold_fraction"],
            histogram_bins=SUPPORT_BACKGROUND_HISTOGRAM_BINS,
        )
        recomputed_lesion_fractions.append(float(lesion.mean()))
        expected64 = make_anatomy_conditions(lesion, support, 64)
        expected16 = make_anatomy_conditions(lesion, support, 16)
        difference64 = float((expected64 - condition64[index]).abs().max())
        difference16 = float((expected16 - condition16[index]).abs().max())
        condition64_recompute_max = max(condition64_recompute_max, difference64)
        condition16_recompute_max = max(condition16_recompute_max, difference16)
        fraction = float(support.mean())
        centroid_ok = all(
            0.15 <= float(support_stats[key]) <= 0.85
            for key in ("centroid_x_fraction", "centroid_y_fraction", "centroid_z_fraction")
        )
        lesion_contained = not bool(np.any(lesion & ~(support > 0)))
        case_flags = []
        if not geometry_ok:
            case_flags.append("geometry")
        if not support_low <= fraction <= support_high:
            case_flags.append("support_fraction")
        if not centroid_ok:
            case_flags.append("centroid")
        if not lesion_contained:
            case_flags.append("lesion_not_contained")
        if float(support_stats["lesion_added_fraction_of_lesion"]) > 0.01:
            case_flags.append("lesion_added_gt_1pct")
        if difference64 >= 1e-6 or difference16 >= 1e-6:
            case_flags.append("condition_recompute")
        if case_flags:
            flags.append("subject_%s:%s" % (row["subject_id"], "+".join(case_flags)))
        audit_rows.append(
            {
                "subject_id": str(row["subject_id"]),
                "split": str(row["split"]),
                "geometry_match": geometry_ok,
                "image_sha256": image_sha256,
                "mask_sha256": mask_sha256,
                "support_fraction_128": fraction,
                "support_candidate_fraction": support_stats["candidate_fraction"],
                "lesion_voxels": int(lesion.sum()),
                "lesion_added_voxels": support_stats["lesion_added_voxels"],
                "lesion_added_fraction_of_lesion": support_stats["lesion_added_fraction_of_lesion"],
                "centroid_x_fraction": support_stats["centroid_x_fraction"],
                "centroid_y_fraction": support_stats["centroid_y_fraction"],
                "centroid_z_fraction": support_stats["centroid_z_fraction"],
                "condition64_recompute_max_abs": difference64,
                "condition16_recompute_max_abs": difference16,
                "case_flags": ";".join(case_flags),
            }
        )
        if row["split"] == "train":
            train_visual_cases.append((str(row["subject_id"]), image, lesion, support, fraction))

    stored_manifest = source_provenance.get("source_file_manifest")
    expected_provenance_keys = {
        "latent_path",
        "latent_sha256",
        "autoencoder_checkpoint",
        "autoencoder_sha256",
        "autoencoder_implementation",
        "autoencoder_implementation_sha256",
        "canonical_split",
        "canonical_split_sha256",
        "latent_source",
        "autoencoder_model_config",
        "identity_binding",
        "source_file_manifest",
        "source_file_manifest_sha256",
        "source_file_manifest_split",
    }
    if set(source_provenance) != expected_provenance_keys:
        flags.append("source_provenance_keys")
    if not isinstance(stored_manifest, list) or any(
        not isinstance(item, dict)
        or set(item) != {"subject_id", "split", "image_sha256", "mask_sha256"}
        for item in (stored_manifest or [])
    ):
        flags.append("source_file_manifest_fields")
    if stored_manifest != recomputed_source_manifest:
        flags.append("source_file_manifest_mismatch")
    manifest_text = json.dumps(recomputed_source_manifest, sort_keys=True, separators=(",", ":"))
    manifest_sha256 = hashlib.sha256(manifest_text.encode("utf-8")).hexdigest().upper()
    if source_provenance.get("source_file_manifest_sha256") != manifest_sha256:
        flags.append("source_file_manifest_sha256")

    fold_assignment = dataset.get("oof_fold_assignment") or {}
    expected_train_subjects = {str(metadata[index]["subject_id"]) for index in split_indices["train"]}
    if set(fold_assignment) != expected_train_subjects:
        flags.append("oof_assignment_subjects")
    fold_counts = {fold: sum(int(value) == fold for value in fold_assignment.values()) for fold in range(5)}
    if sorted(fold_counts.values()) != [11, 11, 11, 11, 12]:
        flags.append("oof_fold_counts:%r" % fold_counts)
    recomputed_fold_assignment = stratified_train_folds(
        metadata,
        split_indices["train"],
        recomputed_lesion_fractions,
        folds=5,
    )
    if fold_assignment != recomputed_fold_assignment:
        flags.append("oof_assignment_recompute")
    for row in metadata:
        expected = fold_assignment.get(str(row["subject_id"])) if row["split"] == "train" else None
        if row.get("oof_fold") != expected:
            flags.append("metadata_oof_fold:%s" % row["subject_id"])

    selected_visual_ids = write_train_only_montage(
        args.output_dir / "anatomical_support_train_only_montage.png", train_visual_cases
    )
    montage_path = args.output_dir / "anatomical_support_train_only_montage.png"
    montage_sha256 = sha256_file(montage_path)
    write_csv(args.output_dir / "independent_case_audit.csv", audit_rows)
    train_val_rows = [row for row in audit_rows if row["split"] in {"train", "val"}]
    support_values = np.asarray([float(row["support_fraction_128"]) for row in train_val_rows])
    status = "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW" if not flags else "FAIL"
    summary = {
        "status": status,
        "flags": flags,
        "dataset": args.dataset,
        "dataset_sha256": sha256_file(args.dataset),
        "conditions_only": args.conditions_only,
        "conditions_only_sha256": sha256_file(args.conditions_only),
        "schema_version": dataset.get("schema_version"),
        "split_counts": {key: len(value) for key, value in split_indices.items()},
        "test_used_for_training": False,
        "test_physically_excluded_from_payload_and_report": True,
        "observed_source_hashes": observed_hashes,
        "source_file_manifest_sha256": manifest_sha256,
        "low_recompute_max_abs": low_recompute_max,
        "reconstruction_max_abs": reconstruction_max,
        "residual_block_mean_max_abs": residual_block_mean_max,
        "condition64_recompute_max_abs": condition64_recompute_max,
        "condition16_recompute_max_abs": condition16_recompute_max,
        "train_val_support_fraction": {
            "minimum": float(support_values.min()),
            "median": float(np.median(support_values)),
            "maximum": float(support_values.max()),
        },
        "condition16_train_channel_std": condition16[split_indices["train"]]
        .std(dim=(0, 2, 3, 4), unbiased=False),
        "condition64_train_channel_std": condition64[split_indices["train"]]
        .std(dim=(0, 2, 3, 4), unbiased=False),
        "low_train_mean": low_mean,
        "low_train_std": low_std,
        "residual_train_rms_scale": residual_scale,
        "residual_train_channel_mean": residual_train_mean,
        "oof_fold_counts": fold_counts,
        "visual_montage_split": "train_only",
        "visual_montage_subjects": selected_visual_ids,
        "visual_montage": montage_path,
        "visual_montage_sha256": montage_sha256,
        "visual_review_required_before_scale_audit_or_training": True,
    }
    write_json(args.output_dir / "audit_summary.json", summary)
    report = [
        "# Step19B Multiscale Dataset Independent Audit",
        "",
        "- Numeric status: **%s**" % status,
        "- Flags: `%r`" % flags,
        "- Payload split: `56 train / 10 validation`; 16 test cases are physically excluded and locked",
        "- Exact reconstruction max abs: `%.9g`" % reconstruction_max,
        "- Residual D(r) max abs: `%.9g`" % residual_block_mean_max,
        "- 64-condition recomputation max abs: `%.9g`" % condition64_recompute_max,
        "- 16-condition recomputation max abs: `%.9g`" % condition16_recompute_max,
        "- Train/validation support range: `%.6f / %.6f / %.6f` (min/median/max)"
        % (support_values.min(), np.median(support_values), support_values.max()),
        "- Visual montage uses train subjects only: `%s`" % ",".join(selected_visual_ids),
        "",
        "A numeric pass is not permission to train. The train-only anatomical-support montage must be reviewed and",
        "recorded as acceptable first. Test images are never shown in this audit report.",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "audit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    marker = "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW" if not flags else "FAIL"
    (args.output_dir / "AUDIT_STATUS.txt").write_text(marker + "\n", encoding="utf-8")
    print("[done] Step19B independent dataset audit: %s" % status, flush=True)
    if flags:
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Independently audit Step19B dataset and support condition.")
    result.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "code/ultra/19b_external_anatomy_generation/dataset/step19b_multiscale_latents.pt",
    )
    result.add_argument(
        "--conditions-only",
        type=Path,
        default=REPO_ROOT / "code/ultra/19b_external_anatomy_generation/dataset/step19b_conditions_only.pt",
    )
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
        default=REPO_ROOT / "code/ultra/19b_external_anatomy_generation/audit/dataset_contract",
    )
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
