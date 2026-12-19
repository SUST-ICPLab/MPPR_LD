#!/usr/bin/env python3
"""Preregister the immutable Step16D train-only synthesis protocol."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from formal_synthesis_common import (
    EXPECTED_TRAIN_COUNT,
    SCHEMA_VERSION,
    STEP16C_ROOT,
    STEP_ROOT,
    file_record,
    read_csv,
    repo_path,
    resolve_registered_path,
    sha256_file,
    torch_load_compatible,
    verify_final_pass,
    write_json,
)


HERE = Path(__file__).resolve().parent


def register(args: argparse.Namespace) -> None:
    if args.protocol.exists():
        raise RuntimeError("Formal protocol already exists and is immutable: %s" % args.protocol)
    gate, final_protocol = verify_final_pass(args.final_gate, args.final_protocol)
    payload_info = final_protocol["train_validation_payload"]
    payload_path = resolve_registered_path(payload_info["path"])
    if sha256_file(payload_path) != payload_info["sha256"]:
        raise RuntimeError("Train/validation payload differs from the final-test registration.")
    payload = torch_load_compatible(payload_path, "cpu")
    split_indices = payload.get("split_indices") or {}
    train_indices = [int(value) for value in split_indices.get("train", [])]
    val_indices = [int(value) for value in split_indices.get("val", [])]
    metadata = payload.get("metadata") or []
    if len(train_indices) != 56 or len(val_indices) != 10 or len(metadata) != 66:
        raise RuntimeError("Formal synthesis requires the frozen 56 train + 10 val payload.")
    if payload.get("test_isolation", {}).get("test_physically_excluded_from_payload") is not True:
        raise RuntimeError("Test subjects are not physically excluded from the synthesis payload.")
    train_subjects = [str(metadata[index]["subject_id"]) for index in train_indices]
    if len(set(train_subjects)) != EXPECTED_TRAIN_COUNT:
        raise RuntimeError("Training subject IDs are duplicated.")

    split_rows = read_csv(args.canonical_split)
    split_map = {str(row["subject_id"]): str(row["split"]).lower() for row in split_rows}
    if set(train_subjects) != {subject for subject, split in split_map.items() if split == "train"}:
        raise RuntimeError("Step16C payload train subjects differ from the canonical Step18 train split.")
    if len([value for value in split_map.values() if value == "val"]) != 10 or len([value for value in split_map.values() if value == "test"]) != 16:
        raise RuntimeError("Canonical split is not 56/10/16.")

    expected_models = final_protocol["stage1_models"]
    if len(expected_models) != 2:
        raise RuntimeError("Formal export requires both promoted Stage1 checkpoints.")
    output_dir = args.output_dir
    implementation_files = [
        HERE / "formal_synthesis_common.py",
        HERE / "register_formal_synthesis_protocol.py",
        HERE / "generate_formal_synthetic_set.py",
        HERE / "audit_formal_synthetic_set.py",
        HERE / "record_formal_synthetic_gate.py",
        STEP16C_ROOT / "scripts/common.py",
        STEP16C_ROOT / "scripts/stage1_common.py",
        STEP16C_ROOT / "scripts/stage2_common.py",
        STEP16C_ROOT / "scripts/sample_stage2_final_test.py",
    ]
    for path in implementation_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    protocol = {
        "schema_version": SCHEMA_VERSION,
        "status": "REGISTERED_BEFORE_FORMAL_SYNTHESIS",
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_role": "frozen train-only synthetic export after locked Step16C final-test PASS",
        "step16c_final_gate": file_record(args.final_gate),
        "step16c_final_protocol": file_record(args.final_protocol),
        "locked_final_test_conclusion": {
            "status": gate["status"],
            "test_subject_count": gate["test_subject_count"],
            "rerun_authorized": False,
            "test_driven_retuning_authorized": False,
        },
        "train_validation_payload": file_record(payload_path),
        "canonical_split": file_record(args.canonical_split),
        "autoencoder": final_protocol["autoencoder"],
        "autoencoder_implementation": file_record(args.autoencoder_implementation),
        "stage1_models": expected_models,
        "stage2_model": final_protocol["stage2_model"],
        "train_subject_ids": train_subjects,
        "source_boundary": {
            "allowed": "all 56 canonical training conditions",
            "validation_as_source_forbidden": True,
            "test_as_source_forbidden": True,
            "test_payload_read_forbidden": True,
        },
        "sampling": {
            "branches": ["lesion_conditioned", "lesion_null"],
            "stage1_variants": 2,
            "stage1_checkpoint_policy": "one variant from each promoted checkpoint",
            "stage1_sample_seeds": [20261101, 20261102],
            "stage2_sample_seeds": [20261201, 20261202],
            "paired_noise_between_lesion_and_null": True,
            "stage1_ddim_steps": 100,
            "stage1_guidance_scale": 1.5,
            "stage2_ddim_steps": 100,
            "stage2_guidance_scale": 1.0,
            "precision": "fp32",
            "sample_batch_size": 1,
            "samples_per_branch": 112,
            "total_samples": 224,
        },
        "downstream_policy": {
            "primary_step18_branch": "lesion_conditioned",
            "lesion_null_role": "generation capability and prespecified ablation only",
            "lesion_null_in_primary_segmentation_augmentation": False,
            "selection": "balanced deterministic cap before Step18 training; never select using Step18 performance",
            "required_distinct_train_sources": 56,
        },
        "thresholds": final_protocol["thresholds"],
        "formal_qc": {
            "require_all_finite": True,
            "require_q_subspace": True,
            "require_low_preservation": True,
            "require_no_near_training_copy": True,
            "require_distributional_manifold": True,
            "require_condition_response": True,
            "require_anatomical_support_consistency": True,
            "require_all_lesion_sources_represented": True,
            "require_three_plane_human_review": True,
            "distance_batch_size": 4,
            "stage1_low_manifold_threshold": "1.5 * maximum validation-to-train NN RMS in train-normalized low space",
            "stage1_low_memorization_floor": "0.02 * median validation-to-train NN RMS in train-normalized low space",
            "threshold_derivation_uses": "frozen 56 train + 10 validation payload only; never final-test data",
        },
        "registered_outputs": {
            "output_dir": repo_path(output_dir),
            "latent_payload": repo_path(output_dir / "formal_synthetic_latents.pt"),
            "sampling_config": repo_path(output_dir / "sampling_config.json"),
            "generated_qc": repo_path(output_dir / "generated_qc.csv"),
            "run_receipt": repo_path(output_dir / "RUN_RECEIPT.json"),
            "audit_dir": repo_path(args.audit_dir),
            "audit_summary": repo_path(args.audit_dir / "formal_synthetic_audit_summary.json"),
            "formal_gate": repo_path(args.audit_dir / "FORMAL_SYNTHETIC_GATE.json"),
        },
        "implementation_hashes": {repo_path(path): sha256_file(path) for path in implementation_files},
        "test_used_for_generation": False,
        "test_used_for_qc_or_selection": False,
    }
    write_json(args.protocol, protocol, exclusive=True)
    print("[registered] %s" % args.protocol, flush=True)
    print("[protocol_sha256] %s" % sha256_file(args.protocol), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Register frozen train-only formal synthesis.")
    result.add_argument("--final-gate", type=Path, default=STEP16C_ROOT / "final_test/evaluation/step16c_stage2_final_test_gate/STAGE2_FINAL_TEST_GATE.json")
    result.add_argument("--final-protocol", type=Path, default=STEP16C_ROOT / "final_test/STAGE2_FINAL_TEST_PROTOCOL.json")
    result.add_argument("--canonical-split", type=Path, default=Path("code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv"))
    result.add_argument("--autoencoder-implementation", type=Path, default=Path("code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py"))
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/FORMAL_SYNTHESIS_PROTOCOL.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs/step16d_formal_train56_v1")
    result.add_argument("--audit-dir", type=Path, default=STEP_ROOT / "evaluation/step16d_formal_train56_v1_gate")
    return result


if __name__ == "__main__":
    register(parser().parse_args())
