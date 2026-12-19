#!/usr/bin/env python3
"""Record a provenance-bound manual visual decision for one Stage 1 training seed."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from common import sha256_file, torch_load_compatible, write_json
from stage1_common import STAGE1_NAME, reject_step16b_checkpoint


def load_json(path: Path) -> Dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected JSON object: %s" % path)
    return value


def main(args: argparse.Namespace) -> None:
    required = [args.checkpoint, args.sample_payload, args.audit_summary, *args.montages.values()]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("Stage 1 gate already exists: %s" % args.output)
    if not args.reviewer.strip() or len(args.note.strip()) < 20:
        raise ValueError("Reviewer is required and note must contain at least 20 characters.")

    checkpoint = torch_load_compatible(args.checkpoint, "cpu")
    reject_step16b_checkpoint(checkpoint, args.checkpoint)
    contract = checkpoint.get("run_contract") or {}
    if contract.get("stage") != STAGE1_NAME:
        raise RuntimeError("Checkpoint is not Stage 1.")
    audit = load_json(args.audit_summary)
    if audit.get("stage") != STAGE1_NAME:
        raise RuntimeError("Audit is not Stage 1.")
    if args.decision == "PASS" and audit.get("status") != "NUMERIC_PASS_REQUIRES_STAGE1_VISUAL_REVIEW":
        raise RuntimeError("Manual PASS is forbidden because the independent numeric audit did not pass.")
    if audit.get("checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError("Audit belongs to another checkpoint.")
    if audit.get("sample_payload_sha256") != sha256_file(args.sample_payload):
        raise RuntimeError("Audit belongs to another sample payload.")
    montage_hashes = {name: sha256_file(path) for name, path in args.montages.items()}
    if audit.get("montage_sha256") != montage_hashes:
        raise RuntimeError("One or more visual audit montages changed.")
    sample = torch_load_compatible(args.sample_payload, "cpu")
    if sample.get("checkpoint_sha256") != sha256_file(args.checkpoint) or sample.get("test_used") is not False:
        raise RuntimeError("Sample provenance/test-isolation contract mismatch.")
    if sample.get("phase_a_hashes") != contract.get("phase_a_hashes"):
        raise RuntimeError("Checkpoint and sample use different Phase-A evidence.")

    payload = {
        "gate": "step19b_stage1_low16_visual",
        "status": args.decision,
        "reviewer": args.reviewer.strip(),
        "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "manual_decision": True,
        "training_seed": int(contract["training"]["seed"]),
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "sample_payload": str(args.sample_payload).replace("\\", "/"),
        "sample_payload_sha256": sha256_file(args.sample_payload),
        "audit_summary": str(args.audit_summary).replace("\\", "/"),
        "audit_summary_sha256": sha256_file(args.audit_summary),
        "audit_status": audit.get("status"),
        "montage_sha256": montage_hashes,
        "phase_a_hashes": contract.get("phase_a_hashes"),
        "test_used": False,
        "interpretation": (
            "PASS establishes Stage 1 generation quality for this training seed only. "
            "Two independent PASS seeds are required before cross-fitting; this does not authorize Stage 2 or test access."
        ),
    }
    write_json(args.output, payload)
    print("[done] Stage 1 visual gate=%s seed=%s -> %s" % (
        args.decision, payload["training_seed"], args.output
    ), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record one immutable Stage 1 visual gate.")
    result.add_argument("--decision", choices=("PASS", "FAIL"), required=True)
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
    args = result.parse_args()
    args.montages = {
        "sagittal": args.montage_sagittal,
        "coronal": args.montage_coronal,
        "axial": args.montage_axial,
    }
    return args


if __name__ == "__main__":
    main(parser())
