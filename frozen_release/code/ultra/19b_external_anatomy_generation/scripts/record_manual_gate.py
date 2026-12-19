#!/usr/bin/env python3
"""Record an explicit, provenance-bound manual visual gate decision."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from common import (
    sha256_file,
    torch_load_compatible,
    validate_metadata,
    validate_numeric_audit_summary,
    validate_support_visual_gate,
    write_json,
)


def main(args: argparse.Namespace) -> None:
    if not args.dataset.exists():
        raise FileNotFoundError(args.dataset)
    if not args.evidence.exists():
        raise FileNotFoundError(args.evidence)
    if not args.numeric_audit.exists():
        raise FileNotFoundError(args.numeric_audit)
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("Gate record already exists: %s. Use --overwrite only to correct a documented mistake." % args.output)
    if not args.reviewer.strip():
        raise ValueError("Reviewer must be non-empty.")
    if len(args.note.strip()) < 12:
        raise ValueError("A substantive audit note (at least 12 characters) is required.")
    numeric = json.loads(args.numeric_audit.read_text(encoding="utf-8"))
    dataset_sha256 = sha256_file(args.dataset)
    evidence_sha256 = sha256_file(args.evidence)
    dataset = torch_load_compatible(args.dataset, "cpu")
    metadata = dataset.get("metadata") or []
    split_indices = validate_metadata(metadata, {"train": 56, "val": 10})
    train_subjects = [str(metadata[index]["subject_id"]) for index in split_indices["train"]]
    validate_numeric_audit_summary(
        numeric,
        dataset_sha256,
        montage_sha256=evidence_sha256,
        train_subject_ids=train_subjects,
    )
    payload = {
        "gate": args.gate,
        "status": args.decision,
        "reviewer": args.reviewer.strip(),
        "note": args.note.strip(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset).replace("\\", "/"),
        "dataset_sha256": dataset_sha256,
        "evidence": str(args.evidence).replace("\\", "/"),
        "evidence_sha256": evidence_sha256,
        "numeric_audit": str(args.numeric_audit).replace("\\", "/"),
        "numeric_audit_sha256": sha256_file(args.numeric_audit),
        "manual_decision": True,
    }
    if args.decision == "PASS":
        validate_support_visual_gate(
            payload,
            dataset_sha256,
            evidence_sha256,
            sha256_file(args.numeric_audit),
        )
    write_json(args.output, payload)
    print("[done] manual gate %s: %s -> %s" % (args.gate, args.decision, args.output), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record Step19B manual visual gate with immutable hashes.")
    result.add_argument("--gate", choices=("support_visual",), required=True)
    result.add_argument("--decision", choices=("PASS", "FAIL"), required=True)
    result.add_argument("--dataset", type=Path, required=True)
    result.add_argument("--evidence", type=Path, required=True)
    result.add_argument("--numeric-audit", type=Path, required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    main(parser().parse_args())
