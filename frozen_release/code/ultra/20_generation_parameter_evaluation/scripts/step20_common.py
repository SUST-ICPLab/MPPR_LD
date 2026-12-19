#!/usr/bin/env python3
"""Shared contracts and sampling helpers for the post-closure Step20 branch."""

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
STEP16D_ROOT = REPO_ROOT / "code/ultra/16d_formal_synthetic_export"
STEP16D_SCRIPTS = STEP16D_ROOT / "scripts"
STEP16C_SCRIPTS = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion/scripts"
for directory in (STEP16D_SCRIPTS, STEP16C_SCRIPTS):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from formal_synthesis_common import (  # noqa: E402
    BRANCH_LESION,
    BRANCH_NULL,
    EXPECTED_INPUT_SHAPE,
    atomic_torch_save,
    build_anatomical_support,
    center_crop_or_pad,
    decode_parent_normalized,
    downsample_blocks,
    ensure_empty_directory,
    gradient_energy,
    load_and_verify_protocol,
    load_autoencoder,
    load_stage1,
    load_stage2,
    load_train_payload,
    low_normalization,
    make_anatomy_conditions,
    normalize_low,
    normalize_residual,
    read_nifti,
    read_nifti_with_sha256,
    require_hash,
    residual_scale,
    rms_distance_matrix,
    soft_dice,
    tensor_sha256,
    torch_load_compatible,
    upsample_blocks,
    write_nifti_float32,
)
from stage1_common import ddim_v_sample, denormalize_low  # noqa: E402
from stage2_common import denormalize_residual, residual_ddim_v_sample  # noqa: E402


SCHEMA_VERSION = "step20_generation_parameter_evaluation_v1"
PARAMETER_FIELDS = (
    "stage1_ddim_steps",
    "stage1_guidance_scale",
    "stage2_ddim_steps",
    "stage2_guidance_scale",
)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected a JSON object: %s" % path)
    return value


def write_json(path: Path, value: Any, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise RuntimeError("Refusing to overwrite immutable file: %s" % path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(sanitize(value), indent=2, ensure_ascii=False), encoding="utf-8")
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def repo_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_path(value: str) -> Path:
    path = Path(str(value).replace("\\", "/"))
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def file_record(path: Path) -> Dict[str, Any]:
    return {"path": repo_path(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def validate_parameters(candidate: Dict[str, Any]) -> None:
    if not str(candidate.get("candidate_id", "")):
        raise ValueError("Every parameter candidate needs a candidate_id.")
    for field in ("stage1_ddim_steps", "stage2_ddim_steps"):
        if int(candidate.get(field, 0)) < 2:
            raise ValueError("%s must be at least 2." % field)
    for field in ("stage1_guidance_scale", "stage2_guidance_scale"):
        value = float(candidate.get(field, -1.0))
        if not math.isfinite(value) or value < 0.0 or value > 4.0:
            raise ValueError("%s must be finite and in [0, 4]." % field)


def load_study_protocol(path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    protocol = read_json(path)
    if protocol.get("schema_version") != SCHEMA_VERSION or protocol.get("status") != "REGISTERED_BEFORE_PARAMETER_STUDY":
        raise RuntimeError("Not a registered Step20 parameter protocol: %s" % path)
    parent_path = resolve_path(protocol["parent_step16d_protocol"]["path"])
    require_hash(parent_path, protocol["parent_step16d_protocol"]["sha256"], "Step20 parent Step16D protocol")
    parent = load_and_verify_protocol(parent_path)
    gate_path = resolve_path(protocol["parent_step16d_gate"]["path"])
    require_hash(gate_path, protocol["parent_step16d_gate"]["sha256"], "Step20 parent Step16D gate")
    gate = read_json(gate_path)
    if gate.get("status") != "PASS" or gate.get("test_used") is not False:
        raise RuntimeError("Step16D parent gate is not a test-isolated PASS.")
    closure_path = resolve_path(protocol["step18_mainline_closure"]["path"])
    require_hash(closure_path, protocol["step18_mainline_closure"]["sha256"], "Step18 closure")
    closure = read_json(closure_path)
    if closure.get("status") != "PASS_MAINLINE_CLOSED" or closure.get("test_driven_retuning_authorized") is not False:
        raise RuntimeError("Step18 mainline is not closed and frozen.")
    for implementation, expected in protocol.get("implementation_hashes", {}).items():
        require_hash(resolve_path(implementation), expected, "Step20 implementation")
    candidates = protocol.get("parameter_candidates") or []
    if len(candidates) < 2 or len({item.get("candidate_id") for item in candidates}) != len(candidates):
        raise RuntimeError("Parameter candidates are missing or duplicated.")
    for candidate in candidates:
        validate_parameters(candidate)
    return protocol, parent


@torch.inference_mode()
def sample_stage1(
    model: torch.nn.Module,
    schedule: Any,
    condition: torch.Tensor,
    seed: int,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    device: torch.device,
    batch_size: int,
    ddim_steps: int,
    guidance_scale: float,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    initial = torch.randn((len(condition), 2, 16, 16, 16), generator=generator, dtype=torch.float32)
    output: List[torch.Tensor] = []
    for start in range(0, len(condition), batch_size):
        stop = min(start + batch_size, len(condition))
        normalized = ddim_v_sample(
            model,
            schedule,
            condition[start:stop].to(device),
            initial[start:stop].to(device),
            int(ddim_steps),
            float(guidance_scale),
            False,
        )
        output.append(normalized.cpu())
    return denormalize_low(torch.cat(output), low_mean.cpu(), low_std.cpu())


@torch.inference_mode()
def sample_stage2(
    model: torch.nn.Module,
    schedule: Any,
    low: torch.Tensor,
    condition: torch.Tensor,
    seed: int,
    low_mean: torch.Tensor,
    low_std: torch.Tensor,
    residual_rms: torch.Tensor,
    device: torch.device,
    batch_size: int,
    ddim_steps: int,
    guidance_scale: float,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn((len(low), 2, 64, 64, 64), generator=generator, dtype=torch.float32)
    output: List[torch.Tensor] = []
    for start in range(0, len(low), batch_size):
        stop = min(start + batch_size, len(low))
        normalized_low = (low[start:stop].to(device) - low_mean) / low_std
        generated = residual_ddim_v_sample(
            model,
            schedule,
            normalized_low,
            condition[start:stop].to(device),
            noise[start:stop].to(device),
            int(ddim_steps),
            float(guidance_scale),
            False,
        )
        output.append(generated.cpu())
    return denormalize_residual(torch.cat(output), residual_rms.cpu())


def candidate_by_id(protocol: Dict[str, Any], candidate_id: str) -> Dict[str, Any]:
    matches = [item for item in protocol["parameter_candidates"] if item["candidate_id"] == candidate_id]
    if len(matches) != 1:
        raise RuntimeError("Unknown or duplicated candidate_id: %s" % candidate_id)
    return matches[0]


def null_conditions(condition: torch.Tensor) -> torch.Tensor:
    result = condition.clone()
    result[:, 0:2] = 0
    return result


def parent_from_parts(low: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return upsample_blocks(low) + residual


def all_files(directory: Path) -> List[Path]:
    return sorted(path for path in directory.rglob("*") if path.is_file())


__all__ = [name for name in globals() if not name.startswith("_")]
