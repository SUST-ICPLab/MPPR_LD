#!/usr/bin/env python3
"""Record the manual OOF visual gate and authorize Stage 2 only after numeric PASS."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from common import sha256_file, write_json
from crossfit_common import CROSSFIT_STAGE, load_json


def record(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("OOF gate already exists: %s" % args.output)
    decision = args.decision.upper()
    if decision not in {"PASS", "FAIL"}:
        raise ValueError("decision must be PASS or FAIL.")
    if not args.reviewer.strip() or len(args.note.strip()) < 40:
        raise ValueError("Reviewer identity and a substantive visual note are required.")
    summary = load_json(args.audit_summary)
    if summary.get("stage") != CROSSFIT_STAGE:
        raise RuntimeError("Audit is not the Stage 1 cross-fit OOF audit.")
    if summary.get("status") != "NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW" or summary.get("flags") != []:
        if decision == "PASS":
            raise RuntimeError("Cannot record PASS when OOF numeric audit failed.")
    expected_montages = {name: sha256_file(path) for name, path in {
        "sagittal": args.montage_sagittal, "coronal": args.montage_coronal, "axial": args.montage_axial,
    }.items()}
    if summary.get("montage_sha256") != expected_montages:
        raise RuntimeError("OOF montage hashes differ from the audited images.")
    if summary.get("oof_payload_sha256") != sha256_file(args.oof_payload):
        raise RuntimeError("OOF payload changed after audit.")
    if summary.get("promotion_sha256") != sha256_file(args.promotion):
        raise RuntimeError("Stage 1 promotion changed after audit.")
    write_json(args.output, {
        "gate": "step16c_stage1_crossfit_oof_visual",
        "status": decision,
        "manual_decision": True,
        "reviewer": args.reviewer.strip(), "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "oof_payload": str(args.oof_payload).replace("\\", "/"),
        "oof_payload_sha256": sha256_file(args.oof_payload),
        "audit_summary": str(args.audit_summary).replace("\\", "/"),
        "audit_summary_sha256": sha256_file(args.audit_summary),
        "audit_status": summary.get("status"),
        "montage_sha256": expected_montages,
        "promotion_sha256": sha256_file(args.promotion),
        "stage2_authorized": decision == "PASS",
        "test_access_authorized": False, "test_used": False,
        "next_authorized_stage": "stage2_residual_implementation_and_validation" if decision == "PASS" else None,
        "interpretation": "PASS validates leakage-free OOF low conditions for Stage 2 training; it does not validate Stage 2 or authorize test access.",
    })
    print("[done] OOF visual gate %s -> %s" % (decision, args.output), flush=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record the manual Stage 1 OOF visual gate.")
    p.add_argument("--decision", required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--note", required=True)
    p.add_argument("--oof-payload", type=Path, required=True)
    p.add_argument("--audit-summary", type=Path, required=True)
    p.add_argument("--montage-sagittal", type=Path, required=True)
    p.add_argument("--montage-coronal", type=Path, required=True)
    p.add_argument("--montage-axial", type=Path, required=True)
    p.add_argument("--promotion", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    return p


if __name__ == "__main__":
    record(parser().parse_args())
