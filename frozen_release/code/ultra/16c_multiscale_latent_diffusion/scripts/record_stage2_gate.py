#!/usr/bin/env python3
"""Record a provenance-bound manual PASS/FAIL for one Stage 2 training seed."""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path

from common import sha256_file, torch_load_compatible, write_json
from stage2_common import STAGE2_NAME, STAGE2_TRAINING_SEEDS, load_json


HERE = Path(__file__).resolve().parent


def record(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("Stage 2 gate already exists: %s" % args.output)
    decision = args.decision.upper()
    if decision not in {"PASS", "FAIL"}:
        raise ValueError("decision must be PASS or FAIL.")
    if not args.reviewer.strip() or len(args.note.strip()) < 60:
        raise ValueError("Reviewer identity and a substantive Stage 2 visual note are required.")
    checkpoint = torch_load_compatible(args.checkpoint, "cpu")
    if checkpoint.get("stage") != STAGE2_NAME or checkpoint.get("test_used") is not False:
        raise RuntimeError("Checkpoint is not a test-isolated Stage 2 candidate.")
    contract = checkpoint.get("run_contract") or {}
    seed = int(contract.get("training", {}).get("seed", -1))
    if contract.get("formal") is not True or seed not in STAGE2_TRAINING_SEEDS:
        raise RuntimeError("Stage 2 gate requires a formal registered training seed.")
    samples = torch_load_compatible(args.sample_payload, "cpu")
    if samples.get("stage") != STAGE2_NAME or samples.get("test_used") is not False:
        raise RuntimeError("Sample payload is not formal Stage 2 validation evidence.")
    if samples.get("checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError("Sample payload checkpoint hash mismatch.")
    audit = load_json(args.audit_summary)
    if audit.get("stage") != STAGE2_NAME or audit.get("test_used") is not False:
        raise RuntimeError("Audit is not test-isolated Stage 2 validation evidence.")
    if audit.get("checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError("Audit checkpoint hash mismatch.")
    if audit.get("sample_payload_sha256") != sha256_file(args.sample_payload):
        raise RuntimeError("Audit sample payload hash mismatch.")
    if audit.get("input_hashes") != contract.get("input_hashes"):
        raise RuntimeError("Audit and checkpoint Stage 2 input identities differ.")
    expected_implementations = {
        "stage2_common_sha256": sha256_file(HERE / "stage2_common.py"),
        "train_stage2_residual_sha256": sha256_file(HERE / "train_stage2_residual.py"),
        "sample_stage2_validation_sha256": sha256_file(HERE / "sample_stage2_validation.py"),
        "audit_stage2_validation_sha256": sha256_file(HERE / "audit_stage2_validation.py"),
    }
    if audit.get("implementation_hashes") != expected_implementations:
        raise RuntimeError("Stage 2 implementation changed after the independent audit.")
    if decision == "PASS":
        if audit.get("status") != "NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW" or audit.get("flags") != []:
            raise RuntimeError("Cannot record Stage 2 PASS when numeric audit failed.")
    montage_paths = {
        "sagittal": args.montage_sagittal,
        "coronal": args.montage_coronal,
        "axial": args.montage_axial,
    }
    montage_hashes = {name: sha256_file(path) for name, path in montage_paths.items()}
    if audit.get("montage_sha256") != montage_hashes:
        raise RuntimeError("Stage 2 montage hashes differ from the audited images.")
    selection_score = float(checkpoint.get("best_val", math.nan))
    if not math.isfinite(selection_score):
        raise RuntimeError("Stage 2 checkpoint lacks a finite preregistered selection score.")
    write_json(args.output, {
        "gate": "step16c_stage2_oracle_and_end_to_end_visual",
        "status": decision, "manual_decision": True,
        "reviewer": args.reviewer.strip(), "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "training_seed": seed,
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "selection_score": selection_score,
        "sample_payload": str(args.sample_payload).replace("\\", "/"),
        "sample_payload_sha256": sha256_file(args.sample_payload),
        "audit_summary": str(args.audit_summary).replace("\\", "/"),
        "audit_summary_sha256": sha256_file(args.audit_summary),
        "audit_status": audit.get("status"), "montage_sha256": montage_hashes,
        "input_hashes": contract.get("input_hashes"),
        "training_implementation_hashes": contract.get("implementation_hashes"),
        "validation_implementation_hashes": expected_implementations,
        "stage2_seed_validated": decision == "PASS",
        "two_seed_promotion_required": True,
        "test_access_authorized": False, "test_used": False,
        "next_authorized_stage": "second_stage2_seed_or_two_seed_promotion" if decision == "PASS" else None,
        "interpretation": "PASS validates oracle and generated-low Stage 2 validation quality for this seed only; it does not authorize test access.",
    })
    print("[done] Stage 2 seed %d visual gate %s -> %s" % (seed, decision, args.output), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record one Stage 2 validation visual gate.")
    result.add_argument("--decision", required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--sample-payload", type=Path, required=True)
    result.add_argument("--audit-summary", type=Path, required=True)
    result.add_argument("--montage-sagittal", type=Path, required=True)
    result.add_argument("--montage-coronal", type=Path, required=True)
    result.add_argument("--montage-axial", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    record(parser().parse_args())
