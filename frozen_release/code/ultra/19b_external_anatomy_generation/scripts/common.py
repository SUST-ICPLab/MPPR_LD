#!/usr/bin/env python3
"""Shared contracts for Step19B hierarchical latent generation.

Step19B deliberately separates the normalized 2x64^3 latent into an exact
blockwise-low-frequency component and a zero-block-mean residual.  The
projectors in this module are part of the scientific contract, not optional
preprocessing helpers.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import random
import struct
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


EXPECTED_SPLIT_COUNTS = {"train": 56, "val": 10, "test": 16}
EXPECTED_FULL_SHAPE = (2, 64, 64, 64)
EXPECTED_LOW_SHAPE = (2, 16, 16, 16)
EXPECTED_INPUT_SHAPE = (128, 128, 128)
DECOMPOSITION_FACTOR = 4
CONDITION_CHANNEL_NAMES = [
    "lesion_fraction",
    "lesion_presence",
    "anatomical_support_fraction",
]
SUPPORT_THRESHOLD_FRACTION = 0.01
SUPPORT_BACKGROUND_HISTOGRAM_BINS = 4096
SUPPORT_NONZERO_TOLERANCE_ABSOLUTE = 1e-8
SUPPORT_NONZERO_TOLERANCE_RANGE_FRACTION = 1e-8
SUPPORT_FRACTION_LIMITS = (0.10, 0.50)
ALGEBRA_TOLERANCE = 1e-6
_REPO_ROOT = Path(__file__).resolve().parents[4]
_IDENTITY_CONTRACT = Path(os.environ.get(
    "STEP19B_INTEGRATION_CONTRACT",
    _REPO_ROOT / "code/ultra/19b_external_anatomy_generation/integration/STEP19B_INTEGRATION_CONTRACT.json",
))
if not _IDENTITY_CONTRACT.is_file():
    raise RuntimeError("Step19B integration contract is missing; run run_prepare_integration.sh and latent export first.")
_IDENTITY = json.loads(_IDENTITY_CONTRACT.read_text(encoding="utf-8"))
if _IDENTITY.get("status") != "LATENT_EXPORT_PASS_REQUIRES_MULTISCALE_AUDIT" or _IDENTITY.get("test_used") is not False:
    raise RuntimeError("Step19B integration contract has not completed the train/val-only latent export.")
EXPECTED_FROZEN_AUTOENCODER_SHA256 = str(_IDENTITY.get("autoencoder_sha256", "")).upper()
EXPECTED_FROZEN_LATENT_SHA256 = str(_IDENTITY.get("latent_sha256", "")).upper()
EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256 = str(_IDENTITY.get("autoencoder_implementation_sha256", "")).upper()
if not all(len(value) == 64 for value in (
    EXPECTED_FROZEN_AUTOENCODER_SHA256,
    EXPECTED_FROZEN_LATENT_SHA256,
    EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256,
)):
    raise RuntimeError("Step19B integration contract contains incomplete SHA256 identities.")
SOURCE_METADATA_FIELDS = (
    "index",
    "subject_id",
    "dataset",
    "split",
    "image_path",
    "mask_path",
    "latent_source",
)
ACTIVE_METADATA_FIELDS = SOURCE_METADATA_FIELDS + ("source_index", "oof_fold")
FULL_PAYLOAD_KEYS = {
    "schema_version",
    "low_targets",
    "residual_targets",
    "conditions_64",
    "conditions_16",
    "condition_channel_names",
    "metadata",
    "split_indices",
    "oof_fold_assignment",
    "normalization",
    "decomposition_contract",
    "support_contract",
    "source_provenance",
    "test_isolation",
}
CONDITIONS_ONLY_PAYLOAD_KEYS = {
    "schema_version",
    "conditions_64",
    "conditions_16",
    "condition_channel_names",
    "metadata",
    "split_indices",
    "support_contract",
    "source_provenance",
    "test_isolation",
    "sampling_only",
}

NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    256: np.int8,
    512: np.uint16,
    768: np.uint32,
}


def torch_load_compatible(path: Path, map_location: Union[str, torch.device] = "cpu") -> Any:
    """Load checkpoints saved on Linux or Windows, including older PyTorch."""
    import pathlib

    original_posix_path = pathlib.PosixPath
    original_windows_path = pathlib.WindowsPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)
    finally:
        pathlib.PosixPath = original_posix_path
        pathlib.WindowsPath = original_windows_path


def json_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def validate_numeric_audit_summary(
    summary: Dict[str, Any],
    dataset_sha256: str,
    montage_sha256: Optional[str] = None,
    train_subject_ids: Optional[Iterable[str]] = None,
) -> None:
    """Reject a superficially edited or incomplete Phase-A numeric PASS."""
    errors: List[str] = []
    if not isinstance(summary, dict):
        raise RuntimeError("Numeric audit must be a JSON object.")
    if summary.get("status") != "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW":
        errors.append("status")
    if summary.get("flags") != []:
        errors.append("flags")
    if summary.get("dataset_sha256") != dataset_sha256:
        errors.append("dataset_sha256")
    if summary.get("schema_version") != "step19b_multiscale_v1":
        errors.append("schema_version")
    if summary.get("split_counts") != {"train": 56, "val": 10}:
        errors.append("split_counts")
    if summary.get("test_used_for_training") is not False:
        errors.append("test_used_for_training")
    if summary.get("test_physically_excluded_from_payload_and_report") is not True:
        errors.append("test_isolation")
    observed = summary.get("observed_source_hashes") or {}
    if observed.get("latent_sha256") != EXPECTED_FROZEN_LATENT_SHA256:
        errors.append("latent_sha256")
    if observed.get("autoencoder_sha256") != EXPECTED_FROZEN_AUTOENCODER_SHA256:
        errors.append("autoencoder_sha256")
    if observed.get("autoencoder_implementation_sha256") != EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256:
        errors.append("autoencoder_implementation_sha256")
    canonical_hash = str(observed.get("canonical_split_sha256", ""))
    if len(canonical_hash) != 64 or any(character not in "0123456789ABCDEF" for character in canonical_hash):
        errors.append("canonical_split_sha256")
    for key in (
        "low_recompute_max_abs",
        "reconstruction_max_abs",
        "residual_block_mean_max_abs",
        "condition64_recompute_max_abs",
        "condition16_recompute_max_abs",
    ):
        try:
            value = float(summary.get(key))
        except (TypeError, ValueError):
            errors.append(key)
            continue
        if not math.isfinite(value) or value >= ALGEBRA_TOLERANCE:
            errors.append(key)
    support = summary.get("train_val_support_fraction") or {}
    try:
        minimum = float(support.get("minimum"))
        median = float(support.get("median"))
        maximum = float(support.get("maximum"))
        if not (SUPPORT_FRACTION_LIMITS[0] <= minimum <= median <= maximum <= SUPPORT_FRACTION_LIMITS[1]):
            errors.append("support_fraction")
    except (TypeError, ValueError):
        errors.append("support_fraction")
    for key in ("condition16_train_channel_std", "condition64_train_channel_std"):
        try:
            values = [float(value) for value in summary.get(key, [])]
        except (TypeError, ValueError):
            values = []
        if len(values) != len(CONDITION_CHANNEL_NAMES) or any(
            not math.isfinite(value) or value < 1e-4 for value in values
        ):
            errors.append(key)
    fold_counts = summary.get("oof_fold_counts") or {}
    try:
        counts = sorted(int(value) for value in fold_counts.values())
    except (TypeError, ValueError):
        counts = []
    if counts != [11, 11, 11, 11, 12]:
        errors.append("oof_fold_counts")
    if summary.get("visual_montage_split") != "train_only":
        errors.append("visual_montage_split")
    if summary.get("visual_review_required_before_scale_audit_or_training") is not True:
        errors.append("visual_review_required")
    observed_montage_sha256 = str(summary.get("visual_montage_sha256", ""))
    if montage_sha256 is not None and observed_montage_sha256 != montage_sha256:
        errors.append("visual_montage_sha256")
    subjects = [str(value) for value in summary.get("visual_montage_subjects", [])]
    if len(subjects) != 6 or len(set(subjects)) != 6:
        errors.append("visual_montage_subjects")
    if train_subject_ids is not None and not set(subjects) <= {str(value) for value in train_subject_ids}:
        errors.append("visual_montage_not_train_only")
    if errors:
        raise RuntimeError("Numeric audit semantic contract failed: %s" % ",".join(sorted(set(errors))))


def validate_support_visual_gate(
    payload: Dict[str, Any],
    dataset_sha256: str,
    evidence_sha256: str,
    numeric_audit_sha256: str,
) -> None:
    expected_keys = {
        "gate",
        "status",
        "reviewer",
        "note",
        "recorded_utc",
        "dataset",
        "dataset_sha256",
        "evidence",
        "evidence_sha256",
        "numeric_audit",
        "numeric_audit_sha256",
        "manual_decision",
    }
    if not isinstance(payload, dict) or set(payload) != expected_keys:
        raise RuntimeError("Support visual gate schema mismatch.")
    if payload.get("gate") != "support_visual" or payload.get("status") != "PASS":
        raise RuntimeError("A PASS support_visual gate is required.")
    if payload.get("manual_decision") is not True:
        raise RuntimeError("Support visual gate is not marked as a manual decision.")
    if not str(payload.get("reviewer", "")).strip() or len(str(payload.get("note", "")).strip()) < 12:
        raise RuntimeError("Support visual gate reviewer/note is incomplete.")
    if payload.get("dataset_sha256") != dataset_sha256:
        raise RuntimeError("Support visual gate dataset SHA256 mismatch.")
    if payload.get("evidence_sha256") != evidence_sha256:
        raise RuntimeError("Support visual gate evidence SHA256 mismatch.")
    if payload.get("numeric_audit_sha256") != numeric_audit_sha256:
        raise RuntimeError("Support visual gate numeric-audit SHA256 mismatch.")


def atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    """Write, fsync, and atomically replace so interruption cannot truncate output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest().upper()


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def expected_support_contract() -> Dict[str, Any]:
    """Return the immutable Phase-A anatomical-support algorithm contract."""
    return {
        "name": "processed_image_anatomical_support_hist4096_v1",
        "algorithm_version": "histogram_mode_4096_v1",
        "clinical_brain_segmentation": False,
        "source": "processed_128cubed_image_and_lesion_mask",
        "background_estimator": "median_of_densest_bin_in_fixed_histogram_over_finite_minmax_range",
        "background_histogram_bins": SUPPORT_BACKGROUND_HISTOGRAM_BINS,
        "rule": "finite_and_abs_gt_tolerance_and_value_gt_background_plus_threshold_fraction_times_dynamic_range_then_union_lesion",
        "threshold_fraction": SUPPORT_THRESHOLD_FRACTION,
        "nonzero_tolerance_absolute": SUPPORT_NONZERO_TOLERANCE_ABSOLUTE,
        "nonzero_tolerance_dynamic_range_fraction": SUPPORT_NONZERO_TOLERANCE_RANGE_FRACTION,
        "support_fraction_limits": list(SUPPORT_FRACTION_LIMITS),
        "mandatory_visual_audit": True,
        "old_step16b_foreground_reused": False,
    }


def expected_decomposition_contract() -> Dict[str, Any]:
    """Return the immutable exact low/residual projector contract."""
    return {
        "parent_space": "Step14D_mu_normalized_with_56_train_channel_mean_std",
        "full_shape": list(EXPECTED_FULL_SHAPE),
        "low_shape": list(EXPECTED_LOW_SHAPE),
        "factor": DECOMPOSITION_FACTOR,
        "D": "avg_pool3d_kernel4_stride4_nonoverlapping",
        "U": "nearest_repeat_interleave_factor4",
        "P": "U(D(x))",
        "Q": "I-P",
        "identity": "x=U(low)+residual",
        "residual_constraint": "D(residual)=0",
        "algebra_tolerance_max_abs": ALGEBRA_TOLERANCE,
    }


def validate_metadata(
    metadata: List[Dict[str, Any]], expected_counts: Optional[Dict[str, int]] = None
) -> Dict[str, List[int]]:
    expected_counts = expected_counts or EXPECTED_SPLIT_COUNTS
    if not metadata:
        raise RuntimeError("Metadata is empty; the fixed subject split cannot be enforced.")
    subject_ids = [str(row.get("subject_id", "")).strip() for row in metadata]
    if any(not value for value in subject_ids):
        raise RuntimeError("At least one metadata row has an empty subject_id.")
    if len(set(subject_ids)) != len(subject_ids):
        raise RuntimeError("Duplicate subject IDs are forbidden.")
    result = {split: [] for split in expected_counts}
    for index, row in enumerate(metadata):
        split = str(row.get("split", "")).strip().lower()
        if split not in result:
            raise RuntimeError("Invalid split %r for subject %s." % (split, subject_ids[index]))
        result[split].append(index)
    counts = {split: len(indices) for split, indices in result.items()}
    if counts != expected_counts:
        raise RuntimeError("Expected fixed split %r; got %r." % (expected_counts, counts))
    return result


def channel_mean_std(values: torch.Tensor, indices: Iterable[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    selected = values[list(indices)].float()
    mean = selected.mean(dim=(0, 2, 3, 4))
    std = selected.std(dim=(0, 2, 3, 4), unbiased=False).clamp_min(1e-6)
    return mean, std


def channel_rms(values: torch.Tensor, indices: Iterable[int]) -> torch.Tensor:
    selected = values[list(indices)].float()
    return selected.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-6)


def verify_train_normalization(
    payload: Dict[str, Any], latents: torch.Tensor, train_indices: List[int], tolerance: float = 1e-4
) -> Tuple[torch.Tensor, torch.Tensor]:
    normalization = payload.get("normalization") or {}
    if normalization.get("fit_split") != "train":
        raise RuntimeError("Parent latent normalization must declare fit_split='train'.")
    mean = torch.as_tensor(normalization.get("channel_mean"), dtype=torch.float32).flatten()
    std = torch.as_tensor(normalization.get("channel_std"), dtype=torch.float32).flatten()
    actual_mean, actual_std = channel_mean_std(latents, train_indices)
    if mean.numel() != latents.shape[1] or std.numel() != latents.shape[1]:
        raise RuntimeError("Parent normalization channel count is invalid.")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise RuntimeError("Parent normalization is non-finite or has non-positive scale.")
    if not torch.allclose(mean, actual_mean, atol=tolerance, rtol=tolerance):
        raise RuntimeError("Stored parent mean differs from the 56-train recomputation.")
    if not torch.allclose(std, actual_std, atol=tolerance, rtol=tolerance):
        raise RuntimeError("Stored parent std differs from the 56-train recomputation.")
    return mean.view(1, -1, 1, 1, 1), std.view(1, -1, 1, 1, 1)


def downsample_blocks(value: torch.Tensor, factor: int = DECOMPOSITION_FACTOR) -> torch.Tensor:
    if value.ndim != 5:
        raise ValueError("Expected BCHWD tensor; got ndim=%d." % value.ndim)
    if any(size % factor for size in value.shape[2:]):
        raise ValueError("Spatial shape %r is not divisible by factor %d." % (tuple(value.shape[2:]), factor))
    return F.avg_pool3d(value, kernel_size=factor, stride=factor)


def upsample_blocks(value: torch.Tensor, factor: int = DECOMPOSITION_FACTOR) -> torch.Tensor:
    if value.ndim != 5:
        raise ValueError("Expected BCHWD tensor; got ndim=%d." % value.ndim)
    return value.repeat_interleave(factor, dim=2).repeat_interleave(factor, dim=3).repeat_interleave(factor, dim=4)


def highpass_project(value: torch.Tensor, factor: int = DECOMPOSITION_FACTOR) -> torch.Tensor:
    """Q=I-UD: remove every non-overlapping factor^3 block mean exactly."""
    return value - upsample_blocks(downsample_blocks(value, factor), factor)


def projected_unit_noise(reference: torch.Tensor, factor: int = DECOMPOSITION_FACTOR) -> torch.Tensor:
    """Gaussian noise in the Q subspace, rescaled to unit marginal variance."""
    block_voxels = factor ** 3
    correction = math.sqrt(float(block_voxels) / float(block_voxels - 1))
    return highpass_project(torch.randn_like(reference), factor) * correction


def stratified_train_folds(
    metadata: List[Dict[str, Any]], train_indices: List[int], lesion_fractions: Sequence[float], folds: int = 5
) -> Dict[str, int]:
    """Deterministic train-only rank stratification for later cross-fitting."""
    if len(lesion_fractions) != len(metadata):
        raise ValueError("Lesion burden vector must align with metadata.")
    ordered = sorted(
        train_indices,
        key=lambda index: (float(lesion_fractions[index]), str(metadata[index]["subject_id"])),
    )
    assignment: Dict[str, int] = {}
    for rank, index in enumerate(ordered):
        block, offset = divmod(rank, folds)
        fold = offset if block % 2 == 0 else folds - 1 - offset
        assignment[str(metadata[index]["subject_id"])] = int(fold)
    return assignment


def read_nifti_with_sha256(path: Path) -> Tuple[np.ndarray, Dict[str, Any], str]:
    """Parse exactly the same file bytes whose SHA256 is returned.

    Reading and hashing through separate file opens creates a time-of-check /
    time-of-use gap if a synchronizer replaces a NIfTI during dataset build.
    This function binds provenance to the exact compressed bytes used for
    parsing; for ``.nii.gz`` the already-hashed bytes are then decompressed in
    memory.
    """
    file_bytes = path.read_bytes()
    file_sha256 = hashlib.sha256(file_bytes).hexdigest().upper()
    raw = gzip.decompress(file_bytes) if path.suffix == ".gz" else file_bytes
    if len(raw) < 352:
        raise ValueError("NIfTI is too small: %s" % path)
    little = struct.unpack("<i", raw[:4])[0]
    big = struct.unpack(">i", raw[:4])[0]
    endian = "<" if little == 348 else ">" if big == 348 else None
    if endian is None:
        raise ValueError("Invalid NIfTI-1 header: %s" % path)
    dimensions = struct.unpack(endian + "8h", raw[40:56])
    shape = tuple(int(value) for value in dimensions[1:4])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    bitpix = struct.unpack(endian + "h", raw[72:74])[0]
    pixdim = struct.unpack(endian + "8f", raw[76:108])
    offset = int(round(struct.unpack(endian + "f", raw[108:112])[0]))
    slope = struct.unpack(endian + "f", raw[112:116])[0]
    intercept = struct.unpack(endian + "f", raw[116:120])[0]
    qform_code = struct.unpack(endian + "h", raw[252:254])[0]
    sform_code = struct.unpack(endian + "h", raw[254:256])[0]
    quaternion = struct.unpack(endian + "6f", raw[256:280])
    srow = struct.unpack(endian + "12f", raw[280:328])
    if datatype not in NIFTI_DTYPES:
        raise ValueError("Unsupported NIfTI datatype %d: %s" % (datatype, path))
    dtype = np.dtype(NIFTI_DTYPES[datatype]).newbyteorder(endian)
    count = math.prod(shape)
    required = offset + count * (bitpix // 8)
    if len(raw) < required:
        raise ValueError("Truncated NIfTI payload: %s" % path)
    array = np.frombuffer(raw[offset:required], dtype=dtype, count=count)
    array = array.reshape(shape, order="F").astype(np.float32)
    # NIfTI-1 defines scl_slope==0 as "no scaling"; in that case intercept
    # must not be applied independently.
    if slope != 0.0 and np.isfinite(slope) and (slope != 1.0 or intercept != 0.0):
        array = array * slope + intercept
    geometry = {
        "shape": shape,
        "spacing": tuple(float(value) for value in pixdim[1:4]),
        "qfac": float(pixdim[0]),
        "qform_code": int(qform_code),
        "sform_code": int(sform_code),
        "quaternion_and_offset": tuple(float(value) for value in quaternion),
        "srow": tuple(float(value) for value in srow),
    }
    return array, geometry, file_sha256


def read_nifti(path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    array, geometry, _ = read_nifti_with_sha256(path)
    return array, geometry


def geometry_matches(left: Dict[str, Any], right: Dict[str, Any], tolerance: float = 1e-4) -> bool:
    if tuple(left["shape"]) != tuple(right["shape"]):
        return False
    if not np.allclose(left["spacing"], right["spacing"], atol=tolerance, rtol=tolerance):
        return False
    if left["sform_code"] > 0 and right["sform_code"] > 0:
        return bool(np.allclose(left["srow"], right["srow"], atol=tolerance, rtol=tolerance))
    if left["qform_code"] > 0 and right["qform_code"] > 0:
        return bool(
            np.allclose(left["qfac"], right["qfac"], atol=tolerance, rtol=tolerance)
            and np.allclose(
                left["quaternion_and_offset"], right["quaternion_and_offset"], atol=tolerance, rtol=tolerance
            )
        )
    # Unknown orientation is not sufficient evidence of geometric alignment.
    return False


def resolve_path(path_text: str, data_root: Path, repo_root: Path) -> Path:
    raw = Path(str(path_text).strip().strip('"').replace("\\", "/"))
    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend([Path.cwd() / raw, repo_root / raw, data_root / raw, data_root.parent / raw])
    normalized = str(raw).replace("\\", "/")
    marker = normalized.lower().find("data-new/")
    if marker >= 0:
        candidates.append(repo_root / normalized[marker:])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError("Cannot resolve source path: %s" % path_text)


def center_crop_or_pad(array: np.ndarray, target_shape: Tuple[int, int, int], fill: float = 0.0) -> np.ndarray:
    result = np.full(target_shape, fill, dtype=array.dtype)
    source_slices = []
    target_slices = []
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


def build_anatomical_support(
    processed_image: np.ndarray,
    lesion: np.ndarray,
    threshold_fraction: float = SUPPORT_THRESHOLD_FRACTION,
    histogram_bins: int = SUPPORT_BACKGROUND_HISTOGRAM_BINS,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Derive a deterministic support mask from processed-image background.

    BONBID processed images contain two background plateaus: exact zero padding
    in some acquisitions and a subject-specific non-zero modal background.
    The old percentile/-0.95 rule included both as foreground.  This rule
    excludes exact zero and requires signal above the non-zero modal background
    by 1% of the per-case finite dynamic range.  Lesion voxels are then included
    explicitly.  This is an anatomical-support condition, not a manual brain
    segmentation, and it remains subject to the mandatory visual audit.
    """
    image = np.asarray(processed_image, dtype=np.float32)
    lesion_mask = np.asarray(lesion, dtype=bool)
    finite = np.isfinite(image)
    nonzero = image[finite & (image != 0)]
    if nonzero.size == 0:
        raise RuntimeError("Processed image contains no finite non-zero voxels.")
    finite_values = image[finite]
    dynamic_range = float(finite_values.max() - finite_values.min())
    if not math.isfinite(dynamic_range) or dynamic_range <= 0:
        raise RuntimeError("Processed image has invalid finite dynamic range.")
    if histogram_bins < 64:
        raise ValueError("Background histogram must use at least 64 bins.")
    # A fixed, high-resolution histogram remains well-defined when interpolated
    # floating-point backgrounds contain no exactly repeated value.  Using
    # np.unique/argmax would silently select the smallest value in that case.
    counts, edges = np.histogram(
        nonzero.astype(np.float64),
        bins=histogram_bins,
        range=(float(finite_values.min()), float(finite_values.max())),
    )
    mode_bin = int(np.argmax(counts))
    left, right = float(edges[mode_bin]), float(edges[mode_bin + 1])
    in_mode = nonzero[(nonzero >= left) & (nonzero <= right if mode_bin == histogram_bins - 1 else nonzero < right)]
    if in_mode.size == 0:
        raise RuntimeError("Unable to estimate the non-zero modal background.")
    background_level = float(np.median(in_mode))
    margin = threshold_fraction * dynamic_range
    nonzero_tolerance = max(
        SUPPORT_NONZERO_TOLERANCE_ABSOLUTE,
        dynamic_range * SUPPORT_NONZERO_TOLERANCE_RANGE_FRACTION,
    )
    candidate = finite & (np.abs(image) > nonzero_tolerance) & (image > background_level + margin)
    lesion_added = lesion_mask & ~candidate
    support = candidate | lesion_mask
    coordinates = np.argwhere(support)
    if coordinates.size == 0:
        raise RuntimeError("Anatomical support is empty.")
    centroid = coordinates.mean(axis=0) / np.asarray(image.shape, dtype=np.float64)
    stats = {
        "background_level": background_level,
        "background_histogram_bins": int(histogram_bins),
        "background_mode_bin_count": int(counts[mode_bin]),
        "dynamic_range": dynamic_range,
        "threshold_margin": margin,
        "nonzero_tolerance": nonzero_tolerance,
        "candidate_fraction": float(candidate.mean()),
        "support_fraction": float(support.mean()),
        "lesion_added_voxels": int(lesion_added.sum()),
        "lesion_added_fraction_of_lesion": float(lesion_added.sum() / max(int(lesion_mask.sum()), 1)),
        "centroid_x_fraction": float(centroid[0]),
        "centroid_y_fraction": float(centroid[1]),
        "centroid_z_fraction": float(centroid[2]),
    }
    return support.astype(np.float32), stats


def make_anatomy_conditions(
    lesion_128: np.ndarray, support_128: np.ndarray, target_size: int
) -> torch.Tensor:
    if lesion_128.shape != EXPECTED_INPUT_SHAPE or support_128.shape != EXPECTED_INPUT_SHAPE:
        raise RuntimeError("Condition sources must be 128^3.")
    if 128 % target_size:
        raise RuntimeError("Target size %d must divide 128." % target_size)
    factor = 128 // target_size
    lesion = torch.from_numpy(lesion_128.astype(np.float32))[None, None]
    support = torch.from_numpy(support_128.astype(np.float32))[None, None]
    lesion_fraction = F.avg_pool3d(lesion, kernel_size=factor, stride=factor)
    lesion_presence = F.max_pool3d(lesion, kernel_size=factor, stride=factor)
    support_fraction = F.avg_pool3d(support, kernel_size=factor, stride=factor)
    return torch.cat([lesion_fraction, lesion_presence, support_fraction], dim=1)[0].contiguous()
