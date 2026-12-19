#!/usr/bin/env python3
"""Register the immutable Step16C final-test protocol without opening test data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from common import EXPECTED_FROZEN_AUTOENCODER_SHA256, sha256_file
from final_test_common import (
    EXPECTED_SOURCE_LATENT_SHA256,
    EXPECTED_STAGE1_CHECKPOINTS,
    EXPECTED_STAGE1_PROMOTION_SHA256,
    EXPECTED_STAGE2_CHECKPOINT,
    EXPECTED_STAGE2_PROMOTION_SHA256,
    FROZEN_THRESHOLDS,
    PROTOCOL_SCHEMA,
    STAGE1_SAMPLE_SEEDS,
    STAGE2_E2E_SAMPLE_SEEDS,
    STAGE2_ORACLE_SAMPLE_SEEDS,
    STEP_ROOT,
    build_test_manifest,
    current_implementation_hashes,
    load_json,
    repo_path,
    require_hash,
    write_csv_exclusive,
    write_json_exclusive,
)


def register(args: argparse.Namespace) -> None:
    if args.protocol.exists() or args.manifest_output.exists():
        raise RuntimeError("Protocol/manifest already exists; final-test registration is immutable.")
    if args.sample_output_dir.exists() and any(args.sample_output_dir.iterdir()):
        raise RuntimeError("Registered sample output directory is already non-empty.")
    if args.audit_output_dir.exists() and any(args.audit_output_dir.iterdir()):
        raise RuntimeError("Registered audit output directory is already non-empty.")

    require_hash(args.stage1_promotion, EXPECTED_STAGE1_PROMOTION_SHA256, "Stage1 promotion")
    require_hash(args.stage2_promotion, EXPECTED_STAGE2_PROMOTION_SHA256, "Stage2 promotion")
    stage1_promotion = load_json(args.stage1_promotion)
    stage2_promotion = load_json(args.stage2_promotion)
    if stage1_promotion.get("status") != "PASS" or stage1_promotion.get("test_used") is not False:
        raise RuntimeError("Stage1 two-seed promotion is not a test-isolated PASS.")
    if tuple(stage1_promotion.get("checkpoint_sha256", ())) != tuple(value[1] for value in EXPECTED_STAGE1_CHECKPOINTS):
        raise RuntimeError("Stage1 promotion checkpoint identities changed.")
    required_stage2 = {
        "status": "PASS",
        "stage2_validation_complete": True,
        "final_test_protocol_registration_required": True,
        "test_access_authorized": False,
        "test_used": False,
    }
    if any(stage2_promotion.get(key) != value for key, value in required_stage2.items()):
        raise RuntimeError("Stage2 two-seed promotion does not authorize protocol registration.")
    implementation_hashes = current_implementation_hashes()
    expected_stage2_training = {
        "stage2_common_sha256": implementation_hashes["stage2_common_sha256"],
        "train_stage2_residual_sha256": implementation_hashes["train_stage2_residual_sha256"],
    }
    if stage2_promotion.get("training_implementation_hashes") != expected_stage2_training:
        raise RuntimeError("Current Stage2 implementation differs from the promoted training implementation.")

    stage1_models = []
    for (seed, expected_hash), checkpoint in zip(EXPECTED_STAGE1_CHECKPOINTS, args.stage1_checkpoints):
        require_hash(checkpoint, expected_hash, "Stage1 seed %d checkpoint" % seed)
        stage1_models.append({"training_seed": seed, "path": repo_path(checkpoint), "sha256": expected_hash})
    stage2_seed, stage2_hash = EXPECTED_STAGE2_CHECKPOINT
    require_hash(args.stage2_checkpoint, stage2_hash, "selected Stage2 checkpoint")
    if stage2_promotion.get("selected_training_seed") != stage2_seed or stage2_promotion.get("selected_checkpoint_sha256") != stage2_hash:
        raise RuntimeError("Selected Stage2 model differs from the frozen promotion.")
    require_hash(args.autoencoder_checkpoint, EXPECTED_FROZEN_AUTOENCODER_SHA256, "frozen autoencoder")

    # This is intentionally metadata-only. The latent PT and NIfTI files remain unopened.
    manifest_rows = build_test_manifest(args.latent_metadata, args.canonical_split)
    write_csv_exclusive(args.manifest_output, manifest_rows)
    protocol = {
        "schema_version": PROTOCOL_SCHEMA,
        "status": "REGISTERED_BEFORE_TEST_ACCESS",
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "scientific_role": "single immutable final evaluation after all model selection",
        "stage1_promotion": {"path": repo_path(args.stage1_promotion), "sha256": EXPECTED_STAGE1_PROMOTION_SHA256},
        "stage2_promotion": {"path": repo_path(args.stage2_promotion), "sha256": EXPECTED_STAGE2_PROMOTION_SHA256},
        "stage1_models": stage1_models,
        "stage2_model": {"training_seed": stage2_seed, "path": repo_path(args.stage2_checkpoint), "sha256": stage2_hash},
        "autoencoder": {"path": repo_path(args.autoencoder_checkpoint), "sha256": EXPECTED_FROZEN_AUTOENCODER_SHA256},
        "source_latents": {"path": repo_path(args.source_latents), "sha256": EXPECTED_SOURCE_LATENT_SHA256, "content_opened_at_registration": False},
        "train_validation_payload": {"path": repo_path(args.dataset), "sha256": sha256_file(args.dataset)},
        "latent_metadata": {"path": repo_path(args.latent_metadata), "sha256": sha256_file(args.latent_metadata), "metadata_only": True},
        "canonical_split": {"path": repo_path(args.canonical_split), "sha256": sha256_file(args.canonical_split)},
        "test_manifest": {"path": repo_path(args.manifest_output), "sha256": sha256_file(args.manifest_output), "subject_count": 16},
        "sampling": {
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
        },
        "thresholds": FROZEN_THRESHOLDS,
        "registered_outputs": {
            "sample_output_dir": repo_path(args.sample_output_dir),
            "sample_payload": repo_path(args.sample_output_dir / "stage2_final_test_samples.pt"),
            "run_receipt": repo_path(args.sample_output_dir / "RUN_RECEIPT.json"),
            "audit_output_dir": repo_path(args.audit_output_dir),
            "audit_summary": repo_path(args.audit_output_dir / "stage2_final_test_audit_summary.json"),
            "final_gate": repo_path(args.audit_output_dir / "STAGE2_FINAL_TEST_GATE.json"),
        },
        "implementation_hashes": implementation_hashes,
        "test_access_authorized": True,
        "test_used_at_registration": False,
        "one_time_execution": True,
        "rerun_after_fail_forbidden": True,
        "test_driven_retuning_forbidden": True,
        "random_generated_to_real_paired_metrics_forbidden": True,
        "allowed_test_metrics": "distributional, structural, conditional-response and human visual assessment only",
    }
    write_json_exclusive(args.protocol, protocol)
    print("[registered] immutable protocol -> %s" % args.protocol, flush=True)
    print("[locked] test data were not opened during registration", flush=True)


def parser() -> argparse.ArgumentParser:
    root = STEP_ROOT
    result = argparse.ArgumentParser(description="Register the one-time Step16C final-test protocol.")
    result.add_argument("--protocol", type=Path, default=root / "final_test/STAGE2_FINAL_TEST_PROTOCOL.json")
    result.add_argument("--manifest-output", type=Path, default=root / "final_test/TEST_SUBJECT_MANIFEST.csv")
    result.add_argument("--stage1-promotion", type=Path, default=root / "evaluation/STAGE1_TWO_SEED_PROMOTION.json")
    result.add_argument("--stage2-promotion", type=Path, default=root / "evaluation/STAGE2_TWO_SEED_PROMOTION.json")
    result.add_argument("--stage1-checkpoints", type=Path, nargs=2, default=[
        root / "outputs/step16c_stage1_low16_seed20260724/checkpoints/best.pt",
        root / "outputs/step16c_stage1_low16_seed20260725/checkpoints/best.pt",
    ])
    result.add_argument("--stage2-checkpoint", type=Path, default=root / "outputs/step16c_stage2_qres64_bc40_seed20260727/checkpoints/best.pt")
    result.add_argument("--autoencoder-checkpoint", type=Path, default=STEP_ROOT.parent / "14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--source-latents", type=Path, default=STEP_ROOT.parent / "14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    result.add_argument("--latent-metadata", type=Path, default=STEP_ROOT.parent / "14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latent_metadata.csv")
    result.add_argument("--canonical-split", type=Path, default=STEP_ROOT.parent / "18_downstream_validation/datasets/step18_final/holdout/subject_split.csv")
    result.add_argument("--dataset", type=Path, default=root / "dataset/step16c_multiscale_latents.pt")
    result.add_argument("--sample-output-dir", type=Path, default=root / "final_test/samples/step16c_stage2_final_test")
    result.add_argument("--audit-output-dir", type=Path, default=root / "final_test/evaluation/step16c_stage2_final_test_gate")
    return result


if __name__ == "__main__":
    register(parser().parse_args())
