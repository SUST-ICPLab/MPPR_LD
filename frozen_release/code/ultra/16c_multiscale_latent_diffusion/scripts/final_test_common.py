#!/usr/bin/env python3
"""Immutable contracts shared by the one-time Step16C final-test pipeline."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from common import sha256_file
from common import EXPECTED_FROZEN_AUTOENCODER_SHA256


REPO_ROOT = Path(__file__).resolve().parents[4]
STEP_ROOT = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
PROTOCOL_SCHEMA = "step16c_stage2_one_time_final_test_v1"
FINAL_TEST_STAGE = "step16c_stage2_final_test_v1"

EXPECTED_STAGE1_PROMOTION_SHA256 = "CB12D3A7F6180CF981BE09C5BA1FE81D448EEB413FF1E6947BC22669223A009E"
EXPECTED_STAGE2_PROMOTION_SHA256 = "813D9D6BB2C9D36797EFB24D558A0C38D4005F03E4CC0E2B5B4640A515B9670F"
EXPECTED_SOURCE_LATENT_SHA256 = "16F07AA7F0543BA5EFC03194CA94AC7FFA21A4E776423F5FA7032BFDD2FAFEA1"
EXPECTED_STAGE1_CHECKPOINTS = (
    (20260724, "C2EB3EB1C1E4DB34900E949FD257CD8C9C5415DE5E4C1F8FC33E49F3A925BC89"),
    (20260725, "18CDA79964B6D3AE47A6C4BBE8BF4097775E98216008C4A3F9D532D50236EE06"),
)
EXPECTED_STAGE2_CHECKPOINT = (
    20260727,
    "D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD",
)
STAGE1_SAMPLE_SEEDS = (20261001, 20261002, 20261003, 20261004)
STAGE2_ORACLE_SAMPLE_SEEDS = (20261001, 20261002)
STAGE2_E2E_SAMPLE_SEEDS = (20261001, 20261002, 20261003, 20261004)

FROZEN_THRESHOLDS = {
    "q_residual_D_max_abs_exclusive": 1e-5,
    "parent_low_preservation_max_abs_exclusive": 1e-5,
    "manifold_rms_nn_train_max": 2.1002501249313354,
    "manifold_fraction_min": 0.90,
    "memorization_rms_nn_train_min": 0.02514990568161011,
    "diversity_rms_interval_inclusive": [0.06726378202438354, 2.2402807474136353],
    "normalized_channel_abs_mean_max": 1.0,
    "normalized_channel_std_interval_inclusive": [0.25, 2.0],
    "condition_response_ratio_median_min": 1.05,
    "condition_response_fraction_gt_1_min": 0.60,
    "decoded_gradient_interval_inclusive": [0.015964132081717253, 0.044941943138837814],
    "decoded_support_mae_max": 0.6081826686859131,
    "own_support_mae_must_be_lower_than_shifted": True,
}


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError("Expected a JSON object: %s" % path)
    return value


def repo_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def resolve_registered_path(text: str) -> Path:
    path = Path(str(text))
    return path if path.is_absolute() else REPO_ROOT / path


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError("Missing %s: %s" % (label, path))
    observed = sha256_file(path)
    if observed != expected:
        raise RuntimeError("%s SHA256 mismatch: observed=%s expected=%s" % (label, observed, expected))


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def build_test_manifest(metadata_csv: Path, canonical_split_csv: Path) -> List[Dict[str, Any]]:
    """Build the test identity manifest from metadata only; no NIfTI/PT is opened."""
    metadata = read_csv(metadata_csv)
    split_rows = read_csv(canonical_split_csv)
    if len(metadata) != 82 or len(split_rows) != 82:
        raise RuntimeError("Metadata and canonical split must each contain exactly 82 rows.")
    split_map = {str(row.get("subject_id", "")).strip(): str(row.get("split", "")).strip().lower() for row in split_rows}
    counts = {split: sum(value == split for value in split_map.values()) for split in ("train", "val", "test")}
    if len(split_map) != 82 or counts != {"train": 56, "val": 10, "test": 16}:
        raise RuntimeError("Canonical split has duplicate subjects or invalid split labels.")
    rows: List[Dict[str, Any]] = []
    seen = set()
    for position, row in enumerate(metadata):
        subject = str(row.get("subject_id", "")).strip()
        split = str(row.get("split", "")).strip().lower()
        if not subject or subject in seen or split_map.get(subject) != split:
            raise RuntimeError("Latent metadata and canonical split disagree at subject %r." % subject)
        seen.add(subject)
        if split == "test":
            if int(row.get("index", -1)) != position or row.get("latent_source") != "mu":
                raise RuntimeError("Test metadata index/latent-source contract changed for %s." % subject)
            rows.append({
                "source_index": position,
                "subject_id": subject,
                "dataset": str(row.get("dataset", "")),
                "split": "test",
                "image_path": str(row.get("image_path", "")),
                "mask_path": str(row.get("mask_path", "")),
                "latent_source": "mu",
            })
    if len(rows) != 16 or len({row["subject_id"] for row in rows}) != 16:
        raise RuntimeError("The immutable final test must contain exactly 16 unique subjects.")
    return rows


def write_csv_exclusive(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError("Refusing to overwrite immutable file: %s" % path)
    fields = ["source_index", "subject_id", "dataset", "split", "image_path", "mask_path", "latent_source"]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def write_json_exclusive(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def implementation_paths() -> Dict[str, Path]:
    here = Path(__file__).resolve().parent
    return {
        "common_sha256": here / "common.py",
        "stage1_common_sha256": here / "stage1_common.py",
        "stage2_common_sha256": here / "stage2_common.py",
        "train_stage1_low16_sha256": here / "train_stage1_low16.py",
        "train_stage2_residual_sha256": here / "train_stage2_residual.py",
        "audit_stage1_low16_sha256": here / "audit_stage1_low16.py",
        "audit_stage2_validation_sha256": here / "audit_stage2_validation.py",
        "final_test_common_sha256": here / "final_test_common.py",
        "register_stage2_final_test_protocol_sha256": here / "register_stage2_final_test_protocol.py",
        "sample_stage2_final_test_sha256": here / "sample_stage2_final_test.py",
        "audit_stage2_final_test_sha256": here / "audit_stage2_final_test.py",
        "record_stage2_final_test_gate_sha256": here / "record_stage2_final_test_gate.py",
    }


def current_implementation_hashes() -> Dict[str, str]:
    return {name: sha256_file(path) for name, path in implementation_paths().items()}


def validate_protocol(protocol_path: Path, require_implementations: bool = True) -> Dict[str, Any]:
    protocol = load_json(protocol_path)
    required = {
        "schema_version": PROTOCOL_SCHEMA,
        "status": "REGISTERED_BEFORE_TEST_ACCESS",
        "test_access_authorized": True,
        "test_used_at_registration": False,
        "one_time_execution": True,
        "test_driven_retuning_forbidden": True,
        "random_generated_to_real_paired_metrics_forbidden": True,
    }
    if any(protocol.get(key) != value for key, value in required.items()):
        raise RuntimeError("Final-test protocol is missing an immutable authorization contract.")
    if protocol.get("thresholds") != FROZEN_THRESHOLDS:
        raise RuntimeError("Final-test thresholds differ from the preregistered validation values.")
    sampling = protocol.get("sampling") or {}
    expected_sampling = {
        "stage1_ddim_steps": 100,
        "stage1_guidance_scale": 1.5,
        "stage2_ddim_steps": 100,
        "stage2_guidance_scale": 1.0,
        "precision": "fp32",
        "stage1_sample_seeds": list(STAGE1_SAMPLE_SEEDS),
        "stage2_oracle_sample_seeds": list(STAGE2_ORACLE_SAMPLE_SEEDS),
        "stage2_end_to_end_sample_seeds": list(STAGE2_E2E_SAMPLE_SEEDS),
        "stage1_generated_low_variants_per_subject": 4,
        "stage2_oracle_samples_per_subject": 2,
        "stage2_end_to_end_samples_per_subject": 4,
        "stage2_lesion_null_samples_per_subject": 1,
    }
    if sampling != expected_sampling:
        raise RuntimeError("Final-test sampling settings differ from the frozen protocol.")
    stage1_promotion = protocol.get("stage1_promotion") or {}
    stage2_promotion = protocol.get("stage2_promotion") or {}
    if stage1_promotion.get("sha256") != EXPECTED_STAGE1_PROMOTION_SHA256:
        raise RuntimeError("Registered Stage1 promotion identity changed.")
    if stage2_promotion.get("sha256") != EXPECTED_STAGE2_PROMOTION_SHA256:
        raise RuntimeError("Registered Stage2 promotion identity changed.")
    require_hash(resolve_registered_path(stage1_promotion["path"]), EXPECTED_STAGE1_PROMOTION_SHA256, "Stage1 promotion")
    require_hash(resolve_registered_path(stage2_promotion["path"]), EXPECTED_STAGE2_PROMOTION_SHA256, "Stage2 promotion")
    models = protocol.get("stage1_models") or []
    if len(models) != 2:
        raise RuntimeError("Protocol must freeze exactly two Stage1 checkpoints.")
    for model, (expected_seed, expected_hash) in zip(models, EXPECTED_STAGE1_CHECKPOINTS):
        if model.get("training_seed") != expected_seed or model.get("sha256") != expected_hash:
            raise RuntimeError("Registered Stage1 model identity changed.")
        require_hash(resolve_registered_path(model["path"]), expected_hash, "Stage1 checkpoint")
    stage2 = protocol.get("stage2_model") or {}
    if (stage2.get("training_seed"), stage2.get("sha256")) != EXPECTED_STAGE2_CHECKPOINT:
        raise RuntimeError("Registered Stage2 model identity changed.")
    require_hash(resolve_registered_path(stage2["path"]), EXPECTED_STAGE2_CHECKPOINT[1], "Stage2 checkpoint")
    autoencoder = protocol.get("autoencoder") or {}
    if autoencoder.get("sha256") != EXPECTED_FROZEN_AUTOENCODER_SHA256:
        raise RuntimeError("Registered autoencoder identity changed.")
    require_hash(resolve_registered_path(autoencoder["path"]), EXPECTED_FROZEN_AUTOENCODER_SHA256, "autoencoder")
    source_latents = protocol.get("source_latents") or {}
    if source_latents.get("sha256") != EXPECTED_SOURCE_LATENT_SHA256 or source_latents.get("content_opened_at_registration") is not False:
        raise RuntimeError("Registered source-latent identity/access declaration changed.")
    outputs = protocol.get("registered_outputs") or {}
    expected_outputs = {
        "sample_output_dir": "code/ultra/16c_multiscale_latent_diffusion/final_test/samples/step16c_stage2_final_test",
        "sample_payload": "code/ultra/16c_multiscale_latent_diffusion/final_test/samples/step16c_stage2_final_test/stage2_final_test_samples.pt",
        "run_receipt": "code/ultra/16c_multiscale_latent_diffusion/final_test/samples/step16c_stage2_final_test/RUN_RECEIPT.json",
        "audit_output_dir": "code/ultra/16c_multiscale_latent_diffusion/final_test/evaluation/step16c_stage2_final_test_gate",
        "audit_summary": "code/ultra/16c_multiscale_latent_diffusion/final_test/evaluation/step16c_stage2_final_test_gate/stage2_final_test_audit_summary.json",
        "final_gate": "code/ultra/16c_multiscale_latent_diffusion/final_test/evaluation/step16c_stage2_final_test_gate/STAGE2_FINAL_TEST_GATE.json",
    }
    if outputs != expected_outputs:
        raise RuntimeError("Registered final-test output paths changed.")
    if require_implementations and protocol.get("implementation_hashes") != current_implementation_hashes():
        raise RuntimeError("Final-test implementation changed after protocol registration.")
    manifest_path = resolve_registered_path(protocol["test_manifest"]["path"])
    require_hash(manifest_path, protocol["test_manifest"]["sha256"], "test manifest")
    rows = read_csv(manifest_path)
    if len(rows) != 16 or any(row.get("split") != "test" for row in rows):
        raise RuntimeError("Registered test manifest no longer contains exactly 16 test subjects.")
    return protocol
