#!/usr/bin/env python3
"""Immutable contracts for the one-time Step19B final test."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from common import EXPECTED_FROZEN_AUTOENCODER_SHA256, sha256_file


REPO_ROOT = Path(__file__).resolve().parents[4]
STEP_ROOT = REPO_ROOT / "code/ultra/19b_external_anatomy_generation"
PROTOCOL_SCHEMA = "step19b_stage2_one_time_final_test_v1"
FINAL_TEST_STAGE = "step19b_stage2_final_test_v1"

EXPECTED_STAGE1_PROMOTION_SHA256 = "4D317CC5492C534548278A52B34F2E25280AAB3C038DA4048DF1D5C2C107B2F9"
EXPECTED_STAGE2_PROMOTION_SHA256 = "D115E02DFA9C839ED3A2171358E37F0CEA979C428E71E19A6577C46B3995BBA9"
EXPECTED_TRAIN_VAL_LATENT_SHA256 = "B7CD44E5E781B34DB7E07B2E946CAE2DF8698842491785C80CD5B264B92469F2"
EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256 = "87945CA54BABC85E59EFC2A8409C2FCEB46F7EB4C89646A6B24DB9C6ECE46434"
EXPECTED_STAGE1_CHECKPOINTS = (
    (20260730, "165740BC79BBBDD824AA9BDB3949F58685EF602FE7286B921BE2ECD9F44210D3"),
    (20260731, "B347C69E6BA2D99EA9D687369E84B42E1DD53005E8004AAE7259DE8D8C1FD6FB"),
)
EXPECTED_STAGE2_CHECKPOINT = (
    20260732,
    "1AA833B4984B8DC40C7BFEF277E5D6779F6038532E43C9D321931F507C03A078",
)
STAGE1_SAMPLE_SEEDS = (20261001, 20261002, 20261003, 20261004)
STAGE2_ORACLE_SAMPLE_SEEDS = (20261001, 20261002)
STAGE2_E2E_SAMPLE_SEEDS = (20261001, 20261002, 20261003, 20261004)

FROZEN_THRESHOLDS = {
    "q_residual_D_max_abs_exclusive": 1e-5,
    "parent_low_preservation_max_abs_exclusive": 1e-5,
    "manifold_rms_nn_train_max": 2.008244812488556,
    "manifold_fraction_min": 0.90,
    "memorization_rms_nn_train_min": 0.022590477466583252,
    "diversity_rms_interval_inclusive": [0.06497383117675781, 2.176494061946869],
    "normalized_channel_abs_mean_max": 1.0,
    "normalized_channel_std_interval_inclusive": [0.25, 2.0],
    "condition_response_ratio_median_min": 1.05,
    "condition_response_fraction_gt_1_min": 0.60,
    "decoded_gradient_interval_inclusive": [0.016968884970992804, 0.052176497876644135],
    "decoded_support_mae_max": 0.6319141387939453,
    "own_support_mae_must_be_lower_than_shifted": True,
}


def load_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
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
    """Build test identities from CSV metadata only; never open MRI, mask or PT data."""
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
        if not subject or subject in seen or subject not in split_map:
            raise RuntimeError("Metadata contains a missing, duplicate or unknown subject.")
        seen.add(subject)
        if split_map[subject] == "test":
            rows.append({
                "metadata_index": position,
                "subject_id": subject,
                "dataset": str(row.get("dataset", "BONBID_HIE")),
                "split": "test",
                "image_path": str(row.get("image_path", "")),
                "mask_path": str(row.get("mask_path", "")),
                "latent_source": "deterministic_mu_encoded_after_authorization",
            })
    rows.sort(key=lambda row: row["subject_id"])
    if len(rows) != 16 or len({row["subject_id"] for row in rows}) != 16:
        raise RuntimeError("The immutable final test must contain exactly 16 unique subjects.")
    return rows


def write_csv_exclusive(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["metadata_index", "subject_id", "dataset", "split", "image_path", "mask_path", "latent_source"]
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
        "autoencoder_implementation_sha256": STEP_ROOT.parent / "14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py",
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
        raise RuntimeError("Final-test protocol lacks the immutable authorization contract.")
    if protocol.get("thresholds") != FROZEN_THRESHOLDS:
        raise RuntimeError("Final-test thresholds differ from the frozen validation values.")
    expected_sampling = {
        "stage1_ddim_steps": 100, "stage1_guidance_scale": 1.5,
        "stage2_ddim_steps": 100, "stage2_guidance_scale": 1.0,
        "precision": "fp32", "stage1_sample_seeds": list(STAGE1_SAMPLE_SEEDS),
        "stage2_oracle_sample_seeds": list(STAGE2_ORACLE_SAMPLE_SEEDS),
        "stage2_end_to_end_sample_seeds": list(STAGE2_E2E_SAMPLE_SEEDS),
        "stage1_generated_low_variants_per_subject": 4,
        "stage2_oracle_samples_per_subject": 2,
        "stage2_end_to_end_samples_per_subject": 4,
        "stage2_lesion_null_samples_per_subject": 1,
    }
    if protocol.get("sampling") != expected_sampling:
        raise RuntimeError("Final-test sampling settings changed.")
    for key, expected, label in (
        ("stage1_promotion", EXPECTED_STAGE1_PROMOTION_SHA256, "Stage1 promotion"),
        ("stage2_promotion", EXPECTED_STAGE2_PROMOTION_SHA256, "Stage2 promotion"),
    ):
        item = protocol.get(key) or {}
        if item.get("sha256") != expected:
            raise RuntimeError("Registered %s identity changed." % label)
        require_hash(resolve_registered_path(item["path"]), expected, label)
    models = protocol.get("stage1_models") or []
    if len(models) != 2:
        raise RuntimeError("Protocol must freeze exactly two Stage1 checkpoints.")
    for model, expected in zip(models, EXPECTED_STAGE1_CHECKPOINTS):
        if (model.get("training_seed"), model.get("sha256")) != expected:
            raise RuntimeError("Registered Stage1 checkpoint identity changed.")
        require_hash(resolve_registered_path(model["path"]), expected[1], "Stage1 checkpoint")
    stage2 = protocol.get("stage2_model") or {}
    if (stage2.get("training_seed"), stage2.get("sha256")) != EXPECTED_STAGE2_CHECKPOINT:
        raise RuntimeError("Registered Stage2 checkpoint identity changed.")
    require_hash(resolve_registered_path(stage2["path"]), EXPECTED_STAGE2_CHECKPOINT[1], "Stage2 checkpoint")
    autoencoder = protocol.get("autoencoder") or {}
    if autoencoder.get("sha256") != EXPECTED_FROZEN_AUTOENCODER_SHA256:
        raise RuntimeError("Registered autoencoder identity changed.")
    require_hash(resolve_registered_path(autoencoder["path"]), EXPECTED_FROZEN_AUTOENCODER_SHA256, "autoencoder")
    source = protocol.get("train_validation_latents") or {}
    if source.get("sha256") != EXPECTED_TRAIN_VAL_LATENT_SHA256 or source.get("test_physically_excluded") is not True:
        raise RuntimeError("Train/validation latent identity or isolation declaration changed.")
    require_hash(resolve_registered_path(source["path"]), EXPECTED_TRAIN_VAL_LATENT_SHA256, "train/validation latents")
    expected_outputs = {
        "sample_output_dir": "code/ultra/19b_external_anatomy_generation/final_test/samples/step19b_stage2_final_test",
        "sample_payload": "code/ultra/19b_external_anatomy_generation/final_test/samples/step19b_stage2_final_test/stage2_final_test_samples.pt",
        "run_receipt": "code/ultra/19b_external_anatomy_generation/final_test/samples/step19b_stage2_final_test/RUN_RECEIPT.json",
        "audit_output_dir": "code/ultra/19b_external_anatomy_generation/final_test/evaluation/step19b_stage2_final_test_gate",
        "audit_summary": "code/ultra/19b_external_anatomy_generation/final_test/evaluation/step19b_stage2_final_test_gate/stage2_final_test_audit_summary.json",
        "final_gate": "code/ultra/19b_external_anatomy_generation/final_test/evaluation/step19b_stage2_final_test_gate/STAGE2_FINAL_TEST_GATE.json",
    }
    if protocol.get("registered_outputs") != expected_outputs:
        raise RuntimeError("Registered final-test output paths changed.")
    if require_implementations and protocol.get("implementation_hashes") != current_implementation_hashes():
        raise RuntimeError("Final-test implementation changed after protocol registration.")
    manifest = resolve_registered_path(protocol["test_manifest"]["path"])
    require_hash(manifest, protocol["test_manifest"]["sha256"], "test manifest")
    rows = read_csv(manifest)
    if len(rows) != 16 or any(row.get("split") != "test" for row in rows):
        raise RuntimeError("Registered manifest no longer contains exactly 16 test subjects.")
    return protocol
