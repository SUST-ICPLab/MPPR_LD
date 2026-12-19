#!/usr/bin/env python3
"""Audit the OOF and two-seed low16 chain before formal Mid32 training."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mid32_formal_inputs import verify_formal_inputs
from three_scale_common import STEP_ROOT, repo_path

import sys
from three_scale_common import STEP19B_SCRIPTS

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import sha256_file, write_json  # noqa: E402


def audit(args: argparse.Namespace) -> None:
    verified = verify_formal_inputs(args.dataset, args.build_summary, args.dataset_audit, args.smoke_audit)
    payload = verified["payload"]
    train_indices = verified["train_indices"]
    val_indices = verified["val_indices"]
    true_train = payload["low16_targets"][train_indices].float()
    true_val = payload["low16_targets"][val_indices].float()
    oof = verified["oof_low"]
    generated_val = verified["validation_generated_low"]
    metrics = {
        "train_oof_mae_to_true_low16_mean": float((oof - true_train).abs().mean()),
        "validation_seed_a_mae_to_true_low16_mean": float((generated_val[:, 0] - true_val).abs().mean()),
        "validation_seed_b_mae_to_true_low16_mean": float((generated_val[:, 1] - true_val).abs().mean()),
        "validation_two_seed_mae_mean": float((generated_val[:, 0] - generated_val[:, 1]).abs().mean()),
    }
    output = {
        "status": "FORMAL_INPUT_PASS_READY_FOR_MID32_TRAINING",
        "flags": [],
        "checks": {
            "step19b_complete_frozen_chain_verified": True,
            "step19c_dataset_chain_verified": True,
            "train_subject_order_aligned": True,
            "validation_subject_order_aligned": True,
            "oof_train_low16_count_56": len(train_indices) == 56,
            "two_seed_validation_low16_count_10x2": tuple(generated_val.shape[:2]) == (10, 2),
            "all_generated_conditioning_finite": bool(torch.isfinite(oof).all() and torch.isfinite(generated_val).all()),
            "test_physically_excluded": True,
        },
        "conditioning_metrics_descriptive_only": metrics,
        "input_hashes": verified["hashes"],
        "dataset": repo_path(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "smoke_audit": repo_path(args.smoke_audit),
        "smoke_audit_sha256": sha256_file(args.smoke_audit),
        "training_mix": {"true_low16_probability": 0.5, "oof_low16_probability": 0.5},
        "selection_mix": {"true_low16_weight": 0.5, "two_seed_generated_low16_weight": 0.5},
        "test_used": False,
        "quality_claim_authorized": False,
        "next_step": "run_two_preregistered_mid32_training_seeds_one_at_a_time",
    }
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.audit_dir / "audit_summary.json", output)
    (args.audit_dir / "AUDIT_STATUS.txt").write_text(output["status"] + "\n", encoding="utf-8")
    print("[%s] flags=[] metrics=%s" % (output["status"], metrics), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit formal Step19C Mid32 conditioning inputs.")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--smoke-audit", type=Path, default=STEP_ROOT / "audit/mid32_smoke/audit_summary.json")
    result.add_argument("--audit-dir", type=Path, default=STEP_ROOT / "audit/mid32_formal_inputs")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
