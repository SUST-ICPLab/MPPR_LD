#!/usr/bin/env python3
"""Record the sole provenance-bound human conclusion for Step16C final test."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from common import sha256_file
from final_test_common import (
    FINAL_TEST_STAGE,
    STEP_ROOT,
    current_implementation_hashes,
    load_json,
    repo_path,
    resolve_registered_path,
    validate_protocol,
    write_json_exclusive,
)


def record(args: argparse.Namespace) -> None:
    protocol = validate_protocol(args.protocol)
    registered_gate = resolve_registered_path(protocol["registered_outputs"]["final_gate"])
    registered_summary = resolve_registered_path(protocol["registered_outputs"]["audit_summary"])
    if args.output.resolve() != registered_gate.resolve() or args.audit_summary.resolve() != registered_summary.resolve():
        raise RuntimeError("Gate/audit path differs from the preregistered path.")
    if args.output.exists():
        raise RuntimeError("Final-test conclusion already exists; overwrite is forbidden.")
    decision = args.decision.strip().upper()
    if decision not in {"PASS", "FAIL"}:
        raise ValueError("decision must be PASS or FAIL.")
    if not args.reviewer.strip() or len(args.note.strip()) < 80:
        raise ValueError("Reviewer identity and a substantive visual note of at least 80 characters are required.")
    audit = load_json(args.audit_summary)
    if audit.get("stage") != FINAL_TEST_STAGE or audit.get("test_used") is not True:
        raise RuntimeError("Audit is not the authorized one-time final test.")
    if audit.get("protocol_sha256") != sha256_file(args.protocol):
        raise RuntimeError("Audit protocol hash mismatch.")
    if audit.get("implementation_hashes") != current_implementation_hashes():
        raise RuntimeError("Implementation changed after final-test audit.")
    montage_paths = {
        "sagittal": args.montage_sagittal,
        "coronal": args.montage_coronal,
        "axial": args.montage_axial,
    }
    montage_hashes = {name: sha256_file(path) for name, path in montage_paths.items()}
    if audit.get("montage_sha256") != montage_hashes:
        raise RuntimeError("Reviewed montage hashes differ from the audited evidence.")
    numeric_pass = audit.get("status") == "NUMERIC_PASS_REQUIRES_FINAL_VISUAL_REVIEW" and audit.get("flags") == []
    if decision == "PASS" and not numeric_pass:
        raise RuntimeError("Cannot record PASS because the immutable numeric final-test result failed.")
    write_json_exclusive(args.output, {
        "gate": "step16c_stage2_one_time_final_test",
        "status": decision, "manual_decision": True,
        "reviewer": args.reviewer.strip(), "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": repo_path(args.protocol), "protocol_sha256": sha256_file(args.protocol),
        "audit_summary": repo_path(args.audit_summary), "audit_summary_sha256": sha256_file(args.audit_summary),
        "numeric_status": audit.get("status"), "numeric_flags": audit.get("flags"),
        "montage_sha256": montage_hashes,
        "test_subject_count": 16, "test_access_authorized": True, "test_used": True,
        "final_test_complete": True, "final_test_passed": decision == "PASS",
        "rerun_authorized": False, "test_driven_retuning_authorized": False,
        "random_generated_to_real_paired_metrics_computed": False,
        "interpretation": "This is the sole locked Step16C final-test conclusion; PASS requires both the frozen numeric checks and human review.",
    })
    print("[final] Step16C one-time test %s -> %s" % (decision, args.output), flush=True)


def parser() -> argparse.ArgumentParser:
    root = STEP_ROOT / "final_test/evaluation/step16c_stage2_final_test_gate"
    result = argparse.ArgumentParser(description="Record the one-time Step16C final-test visual conclusion.")
    result.add_argument("--decision", required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "final_test/STAGE2_FINAL_TEST_PROTOCOL.json")
    result.add_argument("--audit-summary", type=Path, default=root / "stage2_final_test_audit_summary.json")
    result.add_argument("--montage-sagittal", type=Path, default=root / "stage2_final_test_sagittal.png")
    result.add_argument("--montage-coronal", type=Path, default=root / "stage2_final_test_coronal.png")
    result.add_argument("--montage-axial", type=Path, default=root / "stage2_final_test_axial.png")
    result.add_argument("--output", type=Path, default=root / "STAGE2_FINAL_TEST_GATE.json")
    return result


if __name__ == "__main__":
    record(parser().parse_args())
