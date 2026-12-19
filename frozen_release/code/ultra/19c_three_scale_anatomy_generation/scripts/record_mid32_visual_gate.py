#!/usr/bin/env python3
"""Record a human decision for one numeric-passing Mid32 validation panel."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

from three_scale_common import STEP_ROOT, load_json, repo_path

import sys
from three_scale_common import STEP19B_SCRIPTS

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import sha256_file, write_json  # noqa: E402


def record(args: argparse.Namespace) -> None:
    summary = load_json(args.audit_summary)
    if summary.get("status") != "NUMERIC_PASS_REQUIRES_MID32_VISUAL_REVIEW" or summary.get("flags") != []:
        raise RuntimeError("A visual gate requires the independent numeric PASS.")
    if summary.get("test_used") is not False or summary.get("official_validation_used") is not True:
        raise RuntimeError("Visual gate evidence is not validation-only.")
    if args.decision not in ("PASS", "FAIL"):
        raise ValueError("decision must be PASS or FAIL")
    note = str(args.note).strip()
    reviewer = str(args.reviewer).strip()
    if len(reviewer) < 2 or len(note) < 40:
        raise ValueError("Reviewer and note must be substantive.")
    montage_paths = {"sagittal": args.sagittal, "coronal": args.coronal, "axial": args.axial}
    for name, path in montage_paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
    output = {
        "gate": "step19c_mid32_visual",
        "status": args.decision,
        "manual_decision": True,
        "reviewer": reviewer,
        "note": note,
        "training_seed": args.training_seed,
        "audit_summary": repo_path(args.audit_summary),
        "audit_summary_sha256": sha256_file(args.audit_summary),
        "montage_sha256": {name: sha256_file(path) for name, path in montage_paths.items()},
        "numeric_status": summary["status"],
        "test_access_authorized": False,
        "test_used": False,
        "quality_claim_authorized": False,
        "next_authorized_stage": "sample_next_seed_after_manual_pass" if args.decision == "PASS" else "investigate_mid32_visual_failure",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "MID32_VISUAL_GATE.json", output)
    (args.output_dir / "MID32_VISUAL_GATE_STATUS.txt").write_text(args.decision + "\n", encoding="utf-8")
    print("[MID32_VISUAL_GATE_%s] %s" % (args.decision, args.output_dir), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record a human Mid32 visual gate decision.")
    result.add_argument("--training-seed", type=int, required=True)
    result.add_argument("--audit-summary", type=Path, required=True)
    result.add_argument("--sagittal", type=Path, required=True)
    result.add_argument("--coronal", type=Path, required=True)
    result.add_argument("--axial", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--decision", choices=("PASS", "FAIL"), required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    return result


if __name__ == "__main__": record(parser().parse_args())
