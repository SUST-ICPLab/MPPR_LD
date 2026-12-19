#!/usr/bin/env python3
"""Record the manual Mid32 OOF visual gate after independent numeric PASS."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from audit_mid32_oof import AUDIT_STATUS
from mid32_crossfit_common import MID32_CROSSFIT_STAGE
from three_scale_common import load_json, repo_path

from common import sha256_file, write_json


def record(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("Mid32 OOF visual gate already exists: %s" % args.output)
    decision = args.decision.upper()
    if decision not in {"PASS", "FAIL"}:
        raise ValueError("decision must be PASS or FAIL.")
    if not args.reviewer.strip() or len(args.note.strip()) < 40:
        raise ValueError("Reviewer identity and a substantive visual note are required.")
    summary = load_json(args.audit_summary)
    if summary.get("stage") != MID32_CROSSFIT_STAGE:
        raise RuntimeError("Audit is not the Mid32 cross-fit OOF audit.")
    if decision == "PASS" and (summary.get("status") != AUDIT_STATUS or summary.get("flags") != []):
        raise RuntimeError("Cannot record PASS when the Mid32 OOF numeric audit failed.")
    montage_paths = {
        "sagittal": args.montage_sagittal,
        "coronal": args.montage_coronal,
        "axial": args.montage_axial,
    }
    montage_hashes = {name: sha256_file(path) for name, path in montage_paths.items()}
    if summary.get("montage_sha256") != montage_hashes:
        raise RuntimeError("Mid32 OOF montage hashes differ from the audit.")
    if summary.get("oof_payload_sha256") != sha256_file(args.oof_payload):
        raise RuntimeError("Mid32 OOF payload changed after audit.")
    write_json(args.output, {
        "gate": "step19c_mid32_crossfit_oof_visual",
        "status": decision, "manual_decision": True,
        "reviewer": args.reviewer.strip(), "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "oof_payload": repo_path(args.oof_payload), "oof_payload_sha256": sha256_file(args.oof_payload),
        "audit_summary": repo_path(args.audit_summary), "audit_summary_sha256": sha256_file(args.audit_summary),
        "audit_status": summary.get("status"), "montage_sha256": montage_hashes,
        "high64_formal_training_authorized": decision == "PASS",
        "official_validation_used": False, "test_access_authorized": False, "test_used": False,
        "next_authorized_stage": "high64_formal_training_implementation" if decision == "PASS" else "investigate_mid32_oof_failure",
        "interpretation": "PASS validates leakage-free generated-low32 OOF inputs for High64 training; it does not validate High64 or final MRI quality.",
    })
    print("[done] Mid32 OOF visual gate %s -> %s" % (decision, args.output), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record the Mid32 OOF visual gate.")
    result.add_argument("--decision", required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--oof-payload", type=Path, required=True)
    result.add_argument("--audit-summary", type=Path, required=True)
    result.add_argument("--montage-sagittal", type=Path, required=True)
    result.add_argument("--montage-coronal", type=Path, required=True)
    result.add_argument("--montage-axial", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    record(parser().parse_args())
