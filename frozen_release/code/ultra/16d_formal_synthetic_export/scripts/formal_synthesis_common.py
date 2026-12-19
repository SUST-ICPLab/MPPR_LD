#!/usr/bin/env python3
"""Shared immutable contracts for the Step16D formal synthetic export."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[4]
STEP_ROOT = Path(__file__).resolve().parents[1]
STEP16C_ROOT = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
STEP16C_SCRIPTS = STEP16C_ROOT / "scripts"
AUTOENCODER_SCRIPTS = REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts"
for directory in (STEP16C_SCRIPTS, AUTOENCODER_SCRIPTS):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from common import (  # noqa: E402
    EXPECTED_INPUT_SHAPE,
    build_anatomical_support,
    center_crop_or_pad,
    downsample_blocks,
    make_anatomy_conditions,
    read_nifti_with_sha256,
    resolve_path,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
)
from audit_stage1_low16 import decode_parent_normalized, load_autoencoder  # noqa: E402
from sample_stage2_final_test import (  # noqa: E402
    load_stage1,
    load_stage2,
    sample_stage1_variant,
    sample_stage2_variant,
)
from stage1_common import low_normalization, normalize_low  # noqa: E402
from stage2_common import normalize_residual, residual_scale  # noqa: E402
from train_highres_autoencoder import read_nifti, write_nifti_float32  # noqa: E402


__all__ = [
    "EXPECTED_INPUT_SHAPE", "build_anatomical_support", "center_crop_or_pad",
    "downsample_blocks", "make_anatomy_conditions", "read_nifti_with_sha256",
    "resolve_path", "sha256_file", "torch_load_compatible", "upsample_blocks",
    "decode_parent_normalized", "load_autoencoder", "load_stage1", "load_stage2",
    "sample_stage1_variant", "sample_stage2_variant", "low_normalization",
    "normalize_low", "normalize_residual", "residual_scale", "read_nifti",
    "write_nifti_float32",
    "SCHEMA_VERSION", "BRANCH_LESION", "BRANCH_NULL", "EXPECTED_TRAIN_COUNT",
    "EXPECTED_VAL_COUNT", "EXPECTED_VARIANTS", "REPO_ROOT", "STEP_ROOT",
    "STEP16C_ROOT", "read_json", "sanitize", "write_json", "read_csv",
    "write_csv", "repo_path", "resolve_registered_path", "require_hash",
    "file_record", "verify_final_pass", "load_and_verify_protocol",
    "load_train_payload", "atomic_torch_save", "rms_distance_matrix",
    "gradient_energy", "soft_dice", "tensor_sha256", "ensure_empty_directory",
    "all_files",
]


SCHEMA_VERSION = "step16d_formal_synthetic_export_v1"
BRANCH_LESION = "lesion_conditioned"
BRANCH_NULL = "lesion_null"
EXPECTED_TRAIN_COUNT = 56
EXPECTED_VAL_COUNT = 10
EXPECTED_VARIANTS = 2


def read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected a JSON object: %s" % path)
    return value


def sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return repo_path(value)
    if isinstance(value, dict):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def write_json(path: Path, payload: Any, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise RuntimeError("Refusing to overwrite immutable file: %s" % path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError("Refusing to write an empty CSV: %s" % path)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def repo_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_registered_path(value: str) -> Path:
    raw = Path(str(value).replace("\\", "/"))
    return raw.resolve() if raw.is_absolute() else (REPO_ROOT / raw).resolve()


def require_hash(path: Path, expected: str, label: str) -> None:
    observed = sha256_file(path)
    if observed.upper() != str(expected).upper():
        raise RuntimeError("%s SHA256 mismatch: expected=%s observed=%s path=%s" % (label, expected, observed, path))


def file_record(path: Path) -> Dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": repo_path(path), "sha256": sha256_file(path)}


def verify_final_pass(gate_path: Path, final_protocol_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    gate = read_json(gate_path)
    if not (
        gate.get("status") == "PASS"
        and gate.get("final_test_complete") is True
        and gate.get("final_test_passed") is True
        and gate.get("rerun_authorized") is False
        and gate.get("test_driven_retuning_authorized") is False
    ):
        raise RuntimeError("Step16C final test is not a locked PASS.")
    require_hash(final_protocol_path, str(gate.get("protocol_sha256", "")), "Step16C final-test protocol")
    final_protocol = read_json(final_protocol_path)
    return gate, final_protocol


def load_and_verify_protocol(path: Path) -> Dict[str, Any]:
    protocol = read_json(path)
    if protocol.get("schema_version") != SCHEMA_VERSION or protocol.get("status") != "REGISTERED_BEFORE_FORMAL_SYNTHESIS":
        raise RuntimeError("Not a registered Step16D formal synthesis protocol: %s" % path)
    gate_path = resolve_registered_path(protocol["step16c_final_gate"]["path"])
    final_protocol_path = resolve_registered_path(protocol["step16c_final_protocol"]["path"])
    require_hash(gate_path, protocol["step16c_final_gate"]["sha256"], "registered final gate")
    require_hash(final_protocol_path, protocol["step16c_final_protocol"]["sha256"], "registered final protocol")
    gate, _ = verify_final_pass(gate_path, final_protocol_path)
    if gate.get("test_subject_count") != 16:
        raise RuntimeError("Locked final gate no longer reports exactly 16 test subjects.")
    for label in ("train_validation_payload", "autoencoder", "canonical_split", "autoencoder_implementation"):
        item = protocol[label]
        require_hash(resolve_registered_path(item["path"]), item["sha256"], label)
    for index, item in enumerate(protocol["stage1_models"]):
        require_hash(resolve_registered_path(item["path"]), item["sha256"], "Stage1 model %d" % index)
    item = protocol["stage2_model"]
    require_hash(resolve_registered_path(item["path"]), item["sha256"], "Stage2 model")
    for implementation_path, expected_hash in protocol.get("implementation_hashes", {}).items():
        require_hash(resolve_registered_path(implementation_path), expected_hash, "registered implementation")
    return protocol


def load_train_payload(protocol: Dict[str, Any]) -> Tuple[Dict[str, Any], List[int]]:
    path = resolve_registered_path(protocol["train_validation_payload"]["path"])
    payload = torch_load_compatible(path, "cpu")
    if payload.get("test_isolation", {}).get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("Step16C payload does not prove physical test exclusion.")
    split_indices = payload.get("split_indices") or {}
    train_indices = [int(value) for value in split_indices.get("train", [])]
    val_indices = [int(value) for value in split_indices.get("val", [])]
    metadata = payload.get("metadata") or []
    if len(train_indices) != EXPECTED_TRAIN_COUNT or len(val_indices) != EXPECTED_VAL_COUNT or len(metadata) != 66:
        raise RuntimeError("Expected exactly 56 train + 10 validation records and no test records.")
    train_subjects = [str(metadata[index].get("subject_id", "")) for index in train_indices]
    if any(not subject for subject in train_subjects) or len(set(train_subjects)) != EXPECTED_TRAIN_COUNT:
        raise RuntimeError("Training subject IDs are missing or duplicated.")
    if sorted(train_subjects) != sorted(str(value) for value in protocol["train_subject_ids"]):
        raise RuntimeError("Training subjects differ from the preregistered Step16D protocol.")
    if any(str(metadata[index].get("split", "")).lower() != "train" for index in train_indices):
        raise RuntimeError("A non-training record entered the formal synthesis source list.")
    return payload, train_indices


def atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def rms_distance_matrix(left: torch.Tensor, right: torch.Tensor, device: torch.device, batch: int = 4) -> torch.Tensor:
    left_flat = left.reshape(len(left), -1).float()
    right_flat = right.reshape(len(right), -1).float().to(device)
    scale = math.sqrt(left_flat.shape[1])
    rows: List[torch.Tensor] = []
    for start in range(0, len(left_flat), batch):
        rows.append(torch.cdist(left_flat[start:start + batch].to(device), right_flat).cpu() / scale)
    return torch.cat(rows)


def gradient_energy(array: np.ndarray) -> float:
    value = np.asarray(array, dtype=np.float32)
    return float(np.mean([np.mean(np.abs(np.diff(value, axis=axis))) for axis in range(3)]))


def soft_dice(left: torch.Tensor, right: torch.Tensor) -> float:
    numerator = 2.0 * float((left * right).sum())
    return numerator / max(float(left.sum() + right.sum()), 1e-8)


def tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest().upper()


def ensure_empty_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError("Output directory is non-empty; formal outputs are immutable: %s" % path)
    path.mkdir(parents=True, exist_ok=True)


def all_files(paths: Iterable[Path]) -> List[Dict[str, str]]:
    return [file_record(path) for path in paths]
