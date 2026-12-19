#!/usr/bin/env python3
"""Shared train/validation-only contracts for Step19C three-scale generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[4]
STEP_ROOT = REPO_ROOT / "code/ultra/19c_three_scale_anatomy_generation"
STEP19B_ROOT = REPO_ROOT / "code/ultra/19b_external_anatomy_generation"
STEP19B_SCRIPTS = STEP19B_ROOT / "scripts"
if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import sha256_file, torch_load_compatible  # noqa: E402


SCHEMA_VERSION = "step19c_three_scale_latents_v1"
EXPECTED_SOURCE_DATASET_SHA256 = "D8F5F7EA1050164728096252E5E894A02D6066EBB979EC2E2070430CD9266DED"
EXPECTED_SCALE_AUDIT_SHA256 = "76CC1A83496D4025BF3E43CF2A13A0CB02C0D9A99186CA2453142E0F21650954"
EXPECTED_SCALE_VISUAL_GATE_SHA256 = "49D402EC5F93614CC339A380F3294EEF212B85935DD05E7B7C37540C698B9D23"
EXPECTED_SUBJECT_COUNTS = {"train": 56, "val": 10}
EXPECTED_SHAPES = {
    "low16_targets": (66, 2, 16, 16, 16),
    "mid_residual32_targets": (66, 2, 32, 32, 32),
    "low32_targets": (66, 2, 32, 32, 32),
    "high_residual64_targets": (66, 2, 64, 64, 64),
    "conditions_16": (66, 3, 16, 16, 16),
    "conditions_32": (66, 3, 32, 32, 32),
    "conditions_64": (66, 3, 64, 64, 64),
}


def repo_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError("Missing %s: %s" % (label, path))
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError("%s SHA256 mismatch: observed=%s expected=%s" % (label, observed, expected))


def load_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected JSON object: %s" % path)
    return value


def validate_source(source_path: Path, scale_audit_path: Path, scale_gate_path: Path) -> Dict[str, Any]:
    require_hash(source_path, EXPECTED_SOURCE_DATASET_SHA256, "frozen Step19B train/validation payload")
    require_hash(scale_audit_path, EXPECTED_SCALE_AUDIT_SHA256, "pre-test train-only scale audit")
    require_hash(scale_gate_path, EXPECTED_SCALE_VISUAL_GATE_SHA256, "pre-test scale visual gate")
    scale_audit = load_json(scale_audit_path)
    scale_gate = load_json(scale_gate_path)
    if scale_audit.get("split_used") != "train_only" or int(scale_audit.get("num_cases", -1)) != 6:
        raise RuntimeError("Scale evidence is not the frozen train-only audit.")
    if scale_gate.get("status") != "PASS" or int(scale_gate.get("selected_low_size", -1)) != 16:
        raise RuntimeError("Step19B scale gate identity changed.")
    aggregate = scale_audit.get("aggregate") or {}
    low16_mae = float((aggregate.get("low16_mae_to_full") or {}).get("mean", float("nan")))
    low32_mae = float((aggregate.get("low32_mae_to_full") or {}).get("mean", float("nan")))
    low16_gradient = float((aggregate.get("low16_gradient_ratio_to_full") or {}).get("mean", float("nan")))
    low32_gradient = float((aggregate.get("low32_gradient_ratio_to_full") or {}).get("mean", float("nan")))
    if not (low32_mae < low16_mae and low32_gradient > low16_gradient):
        raise RuntimeError("Train-only scale evidence does not support a separate low32 experiment.")
    source = torch_load_compatible(source_path, "cpu")
    isolation = source.get("test_isolation") or {}
    required_isolation = {
        "test_physically_excluded_from_payload": True,
        "payload_splits": ["train", "val"],
        "locked_test_count": 16,
        "test_used_for_statistics": False,
        "test_used_for_training": False,
        "test_used_for_checkpoint_selection": False,
    }
    if any(isolation.get(key) != value for key, value in required_isolation.items()):
        raise RuntimeError("Source payload no longer proves physical test isolation.")
    split_indices = source.get("split_indices") or {}
    counts = {split: len(split_indices.get(split, ())) for split in EXPECTED_SUBJECT_COUNTS}
    if counts != EXPECTED_SUBJECT_COUNTS:
        raise RuntimeError("Source split count mismatch: %r" % counts)
    return source


def condition32_from_condition64(condition64: torch.Tensor) -> torch.Tensor:
    if tuple(condition64.shape[1:]) != (3, 64, 64, 64):
        raise RuntimeError("Expected condition64 shape [N,3,64,64,64].")
    lesion_fraction = F.avg_pool3d(condition64[:, 0:1], 2, 2)
    lesion_presence = F.max_pool3d(condition64[:, 1:2], 2, 2)
    support_fraction = F.avg_pool3d(condition64[:, 2:3], 2, 2)
    return torch.cat([lesion_fraction, lesion_presence, support_fraction], dim=1).contiguous()


def condition16_from_condition64(condition64: torch.Tensor) -> torch.Tensor:
    lesion_fraction = F.avg_pool3d(condition64[:, 0:1], 4, 4)
    lesion_presence = F.max_pool3d(condition64[:, 1:2], 4, 4)
    support_fraction = F.avg_pool3d(condition64[:, 2:3], 4, 4)
    return torch.cat([lesion_fraction, lesion_presence, support_fraction], dim=1).contiguous()


def channel_rms(value: torch.Tensor) -> torch.Tensor:
    return value.float().square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-6)


def three_scale_contract() -> Dict[str, Any]:
    return {
        "parent_shape": [2, 64, 64, 64],
        "low16_shape": [2, 16, 16, 16],
        "mid_residual32_shape": [2, 32, 32, 32],
        "low32_shape": [2, 32, 32, 32],
        "high_residual64_shape": [2, 64, 64, 64],
        "mid_factor": 2,
        "high_factor": 2,
        "mid_constraint": "D2(mid_residual32)=0",
        "high_constraint": "D2(high_residual64)=0",
        "exact_reconstruction": "z64=U2(U2(low16)+mid_residual32)+high_residual64",
    }
