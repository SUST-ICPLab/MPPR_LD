#!/usr/bin/env python
"""Build and audit fixed-split 2x64^3 latents with lesion/foreground conditions."""

from __future__ import annotations

import argparse
import gzip
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    CONDITION_CHANNEL_NAMES,
    EXPECTED_LATENT_SHAPE,
    EXPECTED_SPLIT_COUNTS,
    normalization_from_payload,
    torch_load_compatible,
    validate_metadata,
    write_csv,
    write_json,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
NIFTI_DTYPES = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 256: np.int8, 512: np.uint16, 768: np.uint32}


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Keep the previous valid payload until the replacement has been fully written."""
    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def read_nifti(path: Path) -> np.ndarray:
    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    if len(raw) < 352:
        raise ValueError(f"NIfTI is too small: {path}")
    little, big = struct.unpack("<i", raw[:4])[0], struct.unpack(">i", raw[:4])[0]
    endian = "<" if little == 348 else ">" if big == 348 else None
    if endian is None:
        raise ValueError(f"Invalid NIfTI header: {path}")
    dim = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(value) for value in dim[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
    offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    slope = struct.unpack(endian + "f", raw[112:116])[0]
    intercept = struct.unpack(endian + "f", raw[116:120])[0]
    if datatype not in NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI datatype {datatype}: {path}")
    dtype = np.dtype(NIFTI_DTYPES[datatype]).newbyteorder(endian)
    count = math.prod(shape)
    array = np.frombuffer(raw[offset : offset + count * (bitpix // 8)], dtype=dtype, count=count)
    array = array.reshape(shape, order="F").astype(np.float32)
    if slope not in (0.0, 1.0) and np.isfinite(slope):
        array = array * slope + intercept
    elif intercept != 0.0:
        array = array + intercept
    return array


def resolve_path(path_text: str, data_root: Path) -> Path:
    raw = Path(str(path_text).strip().strip('"').replace("\\", "/"))
    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend([Path.cwd() / raw, REPO_ROOT / raw, data_root / raw, data_root.parent / raw])
    lowered = str(raw).lower().replace("\\", "/")
    marker_index = lowered.find("data-new/")
    if marker_index >= 0:
        candidates.append(REPO_ROOT / str(raw).replace("\\", "/")[marker_index:])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve path: {path_text}")


def center_crop_or_pad(array: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    result = np.zeros(target_shape, dtype=array.dtype)
    source_slices, target_slices = [], []
    for source_size, target_size in zip(array.shape, target_shape):
        if source_size >= target_size:
            start = (source_size - target_size) // 2
            source_slices.append(slice(start, start + target_size))
            target_slices.append(slice(0, target_size))
        else:
            start = (target_size - source_size) // 2
            source_slices.append(slice(0, source_size))
            target_slices.append(slice(start, start + source_size))
    result[tuple(target_slices)] = array[tuple(source_slices)]
    return result


def robust_normalize(array: np.ndarray, low: float, high: float) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.zeros_like(array)
    lower, upper = np.percentile(finite, [low, high])
    if upper <= lower or not np.isfinite(upper - lower):
        return np.zeros_like(array)
    array = np.nan_to_num(array, nan=float(lower), posinf=float(upper), neginf=float(lower))
    return (np.clip(array, lower, upper) - lower) / (upper - lower) * 2.0 - 1.0


def downsample_conditions(
    lesion: np.ndarray, foreground: np.ndarray, latent_shape: tuple[int, int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    lesion_tensor = torch.from_numpy(lesion.astype(np.float32))[None, None]
    foreground_tensor = torch.from_numpy(foreground.astype(np.float32))[None, None]
    factors = tuple(source // target for source, target in zip(lesion.shape, latent_shape))
    if any(target * factor != source for source, target, factor in zip(lesion.shape, latent_shape, factors)):
        raise RuntimeError(f"Target latent shape {latent_shape} must evenly divide mask shape {lesion.shape}.")
    # Max pooling is deliberately used for lesion masks so small lesions are not erased.
    lesion_down = F.max_pool3d(lesion_tensor, kernel_size=factors, stride=factors)[0]
    foreground_down = F.avg_pool3d(foreground_tensor, kernel_size=factors, stride=factors)[0]
    foreground_down = (foreground_down >= 0.25).float()
    return lesion_down.clamp(0.0, 1.0), foreground_down


def build(args: argparse.Namespace) -> None:
    latent_payload = torch_load_compatible(args.latent_path, "cpu")
    autoencoder_checkpoint = torch_load_compatible(args.autoencoder_checkpoint, "cpu")
    checkpoint_model_config = autoencoder_checkpoint.get("model_config") or {}
    exported_autoencoder = latent_payload.get("autoencoder") or {}
    if exported_autoencoder.get("model_config") != checkpoint_model_config:
        raise RuntimeError("Latent payload and frozen autoencoder checkpoint have different model contracts.")
    checkpoint_config = autoencoder_checkpoint.get("config") or {}
    percentile_low = float(checkpoint_config.get("percentile_low", 1.0))
    percentile_high = float(checkpoint_config.get("percentile_high", 99.0))
    if not 0.0 <= percentile_low < percentile_high <= 100.0:
        raise RuntimeError(f"Invalid autoencoder percentile contract: {percentile_low}, {percentile_high}")
    expected_input_shape = tuple(int(value) for value in checkpoint_model_config.get("input_shape", ()))
    if expected_input_shape != (128, 128, 128) or tuple(args.target_shape) != expected_input_shape:
        raise RuntimeError(
            f"Step16B requires the frozen 128^3 autoencoder preprocessing contract; "
            f"checkpoint={expected_input_shape}, requested={tuple(args.target_shape)}."
        )
    latents = latent_payload.get("latents")
    metadata = latent_payload.get("metadata") or []
    if not isinstance(latents, torch.Tensor) or latents.ndim != 5:
        raise RuntimeError("Latent payload must contain a 5D 'latents' tensor.")
    latents = latents.float().contiguous()
    if tuple(latents.shape[1:]) != EXPECTED_LATENT_SHAPE:
        raise RuntimeError(f"Expected latent shape [N,{EXPECTED_LATENT_SHAPE}], got {tuple(latents.shape)}")
    if len(metadata) != latents.shape[0]:
        raise RuntimeError(f"Latent metadata count {len(metadata)} != tensor count {latents.shape[0]}.")
    if not torch.isfinite(latents).all():
        raise RuntimeError("Latents contain NaN or Inf.")
    split_indices = validate_metadata(metadata)
    train_mean, train_std = normalization_from_payload(latent_payload, latents, split_indices["train"])

    lesion_conditions, foreground_conditions, audit_rows = [], [], []
    target_shape = tuple(args.target_shape)
    spatial_shape = EXPECTED_LATENT_SHAPE[1:]
    for index, row in enumerate(metadata):
        image_path = resolve_path(str(row.get("image_path", "")), args.data_root)
        mask_path = resolve_path(str(row.get("mask_path", "")), args.data_root)
        raw_image = read_nifti(image_path)
        raw_mask = read_nifti(mask_path)
        if raw_image.shape != raw_mask.shape:
            raise RuntimeError(
                f"Image/mask shape mismatch for subject {row['subject_id']}: {raw_image.shape} vs {raw_mask.shape}"
            )
        image = center_crop_or_pad(robust_normalize(raw_image, percentile_low, percentile_high), target_shape)
        lesion = center_crop_or_pad((raw_mask > 0).astype(np.float32), target_shape)
        # This exactly matches Dataset3D in the frozen Step14D autoencoder pipeline.
        foreground = (image > -0.95).astype(np.float32)
        lesion_condition, foreground_condition = downsample_conditions(lesion, foreground, spatial_shape)
        lesion_conditions.append(lesion_condition)
        foreground_conditions.append(foreground_condition)
        lesion_voxels = int(lesion.sum())
        condition_voxels = int((lesion_condition > 0.5).sum())
        audit_rows.append({
            "index": index,
            "subject_id": str(row["subject_id"]),
            "split": str(row["split"]),
            "image_path": str(image_path).replace("\\", "/"),
            "mask_path": str(mask_path).replace("\\", "/"),
            "lesion_voxels_128": lesion_voxels,
            "lesion_voxels_64": condition_voxels,
            "lesion_fraction_128": float(lesion.mean()),
            "lesion_fraction_64": float(lesion_condition.mean()),
            "foreground_fraction_64": float(foreground_condition.mean()),
            "small_lesion_preserved": bool(lesion_voxels == 0 or condition_voxels > 0),
        })

    lesion_tensor = torch.stack(lesion_conditions).contiguous()
    foreground_tensor = torch.stack(foreground_conditions).contiguous()
    conditions = torch.cat([lesion_tensor, foreground_tensor], dim=1).contiguous()
    if tuple(conditions.shape) != (82, 2, 64, 64, 64):
        raise RuntimeError(f"Unexpected condition shape: {tuple(conditions.shape)}")
    if not torch.isfinite(conditions).all():
        raise RuntimeError("Conditions contain NaN or Inf.")
    lost_lesions = [row["subject_id"] for row in audit_rows if not row["small_lesion_preserved"]]
    if lost_lesions:
        raise RuntimeError(f"Lesions vanished during condition construction: {lost_lesions}")
    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Output exists: {output_dir}. Use --overwrite only for a deliberate rebuild.")
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "latents": latents,
        "conditions": conditions,
        "anatomy_conditions": conditions,
        "lesion_conditions": lesion_tensor,
        "foreground_conditions": foreground_tensor,
        "condition_channel_names": CONDITION_CHANNEL_NAMES,
        "metadata": metadata,
        "split_indices": split_indices,
        "normalization": {
            "fit_split": "train",
            "channel_mean": train_mean.flatten(),
            "channel_std": train_std.flatten(),
            "verified_against_latent_payload": True,
        },
        "latent_contract": latent_payload.get("latent_contract"),
        "autoencoder": latent_payload.get("autoencoder"),
        "ablation_gate": latent_payload.get("ablation_gate"),
        "condition_contract": {
            "source_shape": list(target_shape),
            "target_shape": list(spatial_shape),
            "lesion_resampling": "max_pool3d_factor_2_binary",
            "foreground_resampling": "avg_pool3d_factor_2_threshold_0.25",
            "foreground_source": "autoencoder_robust_normalized_image_gt_minus_0.95",
            "percentile_low": percentile_low,
            "percentile_high": percentile_high,
            "autoencoder_checkpoint": str(args.autoencoder_checkpoint).replace("\\", "/"),
        },
    }
    full_payload_path = output_dir / "step16b_conditioned_latents.pt"
    condition_only_path = output_dir / "step16b_conditions_only.pt"
    atomic_torch_save(payload, full_payload_path)
    condition_only_payload = {
        "conditions": conditions,
        "anatomy_conditions": conditions,
        "condition_channel_names": CONDITION_CHANNEL_NAMES,
        "metadata": metadata,
        "split_indices": split_indices,
        "condition_contract": payload["condition_contract"],
        "source_conditioned_dataset": str(full_payload_path).replace("\\", "/"),
        "sampling_only": True,
    }
    atomic_torch_save(condition_only_payload, condition_only_path)
    write_csv(output_dir / "condition_audit.csv", audit_rows)
    write_csv(output_dir / "conditioned_metadata.csv", metadata)
    summary = {
        "status": "PASS",
        "num_cases": int(latents.shape[0]),
        "split_counts": {split: len(indices) for split, indices in split_indices.items()},
        "latent_shape": list(latents.shape[1:]),
        "condition_shape": list(conditions.shape[1:]),
        "condition_channel_names": CONDITION_CHANNEL_NAMES,
        "normalization_fit_split": "train",
        "train_channel_mean": train_mean.flatten(),
        "train_channel_std": train_std.flatten(),
        "latent_finite": bool(torch.isfinite(latents).all()),
        "condition_finite": bool(torch.isfinite(conditions).all()),
        "lost_lesion_cases": lost_lesions,
        "condition_contract": payload["condition_contract"],
        "output_path": full_payload_path,
        "sampling_condition_only_path": condition_only_path,
    }
    write_json(output_dir / "conditioned_dataset_summary.json", summary)
    (output_dir / "AUDIT_PASS.txt").write_text("PASS\n", encoding="utf-8")
    print(f"[done] Step16B dataset PASS latents={tuple(latents.shape)} conditions={tuple(conditions.shape)}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Build fixed-split 2x64^3 conditioned latents for Step16B.")
    result.add_argument("--latent-path", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    result.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/16b_64_latent_diffusion/conditioned_dataset")
    result.add_argument("--target-shape", type=int, nargs=3, default=(128, 128, 128))
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    build(parser().parse_args())
