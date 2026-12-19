#!/usr/bin/env python3
"""Record the single human Step16D visual gate and unlock QC-passed samples."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from formal_synthesis_common import (
    STEP_ROOT,
    load_and_verify_protocol,
    read_csv,
    read_json,
    repo_path,
    require_hash,
    resolve_registered_path,
    sha256_file,
    write_csv,
    write_json,
)


def record(args: argparse.Namespace) -> None:
    protocol = load_and_verify_protocol(args.protocol)
    registered_gate = resolve_registered_path(protocol["registered_outputs"]["formal_gate"])
    if args.output.resolve() != registered_gate:
        raise RuntimeError("Gate path differs from the preregistered path.")
    if args.output.exists():
        raise RuntimeError("Formal gate is immutable and already exists: %s" % args.output)
    summary = read_json(args.audit_summary)
    if summary.get("protocol_sha256") != sha256_file(args.protocol):
        raise RuntimeError("Audit summary belongs to another protocol.")
    require_hash(resolve_registered_path(summary["sampling_config"]), summary["sampling_config_sha256"], "audited sampling config")
    require_hash(resolve_registered_path(summary["latent_payload"]), summary["latent_payload_sha256"], "audited latent payload")
    qc_path = resolve_registered_path(summary["numeric_qc"])
    require_hash(qc_path, summary["numeric_qc_sha256"], "numeric QC table")
    montage_hashes: Dict[str, str] = summary.get("montage_sha256") or {}
    if len(montage_hashes) != 21:
        raise RuntimeError("Expected 21 exhaustive montage pages (7 pages x 3 planes).")
    for path_text, expected_hash in montage_hashes.items():
        require_hash(resolve_registered_path(path_text), expected_hash, "registered montage")

    decision = args.decision.upper()
    if decision not in {"PASS", "FAIL"}:
        raise ValueError("decision must be PASS or FAIL")
    numeric_pass = summary.get("status") == "NUMERIC_PASS_REQUIRES_VISUAL_REVIEW" and not summary.get("flags")
    if decision == "PASS" and not numeric_pass:
        raise RuntimeError("Human PASS cannot override a failed numeric gate.")
    rows = read_csv(qc_path)
    if len(rows) != 224:
        raise RuntimeError("QC table must contain all 224 samples.")
    eligible_lesion_sources = set()
    for row in rows:
        numeric = str(row.get("numeric_qc_pass", "0")).lower() in {"1", "true", "yes"}
        accepted = decision == "PASS" and numeric
        row["manual_gate_pass"] = "1" if decision == "PASS" else "0"
        row["qc_pass"] = "1" if accepted else "0"
        row["status"] = "QC_PASS" if accepted else ("MANUAL_FAIL" if decision == "FAIL" else "NUMERIC_FAIL")
        if accepted and row.get("branch") == "lesion_conditioned":
            eligible_lesion_sources.add(str(row.get("subject_id")))
    if decision == "PASS" and len(eligible_lesion_sources) != 56:
        raise RuntimeError("PASS requires at least one eligible lesion sample from every train subject.")
    write_csv(qc_path, rows)
    gate: Dict[str, Any] = {
        "gate": "step16d_formal_synthetic_export",
        "status": decision,
        "manual_decision": True,
        "reviewer": args.reviewer,
        "note": args.note,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": repo_path(args.protocol), "protocol_sha256": sha256_file(args.protocol),
        "audit_summary": repo_path(args.audit_summary), "audit_summary_sha256": sha256_file(args.audit_summary),
        "sampling_config": summary["sampling_config"], "sampling_config_sha256": summary["sampling_config_sha256"],
        "final_qc": repo_path(qc_path), "final_qc_sha256": sha256_file(qc_path),
        "numeric_status": summary["status"], "numeric_flags": summary.get("flags", []),
        "montage_sha256": montage_hashes,
        "eligible_lesion_source_count": len(eligible_lesion_sources),
        "primary_step18_branch": "lesion_conditioned",
        "lesion_null_in_primary_segmentation_augmentation": False,
        "step18_authorized": decision == "PASS",
        "test_used": False,
        "interpretation": "Only numeric-QC-passed lesion-conditioned samples may enter the primary Step18 augmentation group.",
    }
    write_json(args.output, gate, exclusive=True)
    print("[%s] formal gate -> %s" % (decision, args.output), flush=True)
    if decision == "PASS":
        print("[authorized] build frozen Step18 manifests; do not use lesion-null in the primary group", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record one human PASS/FAIL for Step16D formal synthesis.")
    result.add_argument("--protocol", type=Path, default=STEP_ROOT / "protocol/FORMAL_SYNTHESIS_PROTOCOL.json")
    result.add_argument("--audit-summary", type=Path, default=STEP_ROOT / "evaluation/step16d_formal_train56_v1_gate/formal_synthetic_audit_summary.json")
    result.add_argument("--output", type=Path, default=STEP_ROOT / "evaluation/step16d_formal_train56_v1_gate/FORMAL_SYNTHETIC_GATE.json")
    result.add_argument("--decision", required=True, choices=("PASS", "FAIL", "pass", "fail"))
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    return result


if __name__ == "__main__":
    record(parser().parse_args())
