#!/usr/bin/env python3
"""Record an auditable human visual decision for one Step19 paired audit."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from common import sha256_file, write_json


def run(args: argparse.Namespace) -> None:
    numeric_path = args.evaluation_dir / "numeric_audit.json"
    if not numeric_path.exists():
        raise FileNotFoundError(numeric_path)
    numeric = json.loads(numeric_path.read_text(encoding="utf-8"))
    if numeric.get("status") != "NUMERIC_COMPLETE_REQUIRES_VISUAL_GATE":
        raise RuntimeError("Numeric audit is not ready for visual review")
    if numeric.get("test_used") is not False:
        raise RuntimeError("Numeric audit indicates test access")
    expected_montages = numeric.get("montage_sha256", {})
    if set(expected_montages) != {"paired_axial.png", "paired_coronal.png", "paired_sagittal.png"}:
        raise RuntimeError("Incomplete montage evidence")
    for name, expected_hash in expected_montages.items():
        path = args.evaluation_dir / name
        if not path.exists() or sha256_file(path) != expected_hash:
            raise RuntimeError("Montage missing or changed: %s" % path)
    checklist = {
        "brain_contour_continuity": args.brain_contour,
        "ventricular_cortical_structure": args.internal_structure,
        "lesion_boundary_and_adc_contrast": args.lesion_fidelity,
        "no_new_systematic_artifact": args.artifact_check,
    }
    if args.decision == "PASS" and any(value != "pass" for value in checklist.values()):
        raise RuntimeError("PASS requires every visual checklist item to be pass")
    if not args.reviewer.strip() or not args.note.strip():
        raise ValueError("A named reviewer and non-empty scientific note are required")
    gate_path = args.evaluation_dir / "TRANSFER_VISUAL_GATE.json"
    if gate_path.exists() and not args.overwrite:
        raise RuntimeError("Gate exists: %s" % gate_path)
    write_json(
        gate_path,
        {
            "schema_version": "step19_external_anatomy_v1",
            "gate": "paired_transfer_visual_review",
            "status": "VISUAL_%s" % args.decision,
            "decision": args.decision,
            "reviewer": args.reviewer.strip(),
            "note": args.note.strip(),
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
            "checklist": checklist,
            "numeric_audit": str(numeric_path),
            "numeric_audit_sha256": sha256_file(numeric_path),
            "montage_sha256": expected_montages,
            "finetune_seed": numeric["finetune_seed"],
            "manifest_sha256": numeric["manifest_sha256"],
            "test_used": False,
            "automatic_winner_declared": False,
            "next_required_step": "second_controlled_seed" if args.decision == "PASS" else "stop_and_diagnose",
        },
    )
    print("[done] visual gate: %s" % gate_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Record Step19 paired human visual gate.")
    result.add_argument("--evaluation-dir", type=Path, required=True)
    result.add_argument("--decision", choices=("PASS", "FAIL"), required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    result.add_argument("--brain-contour", choices=("pass", "fail"), required=True)
    result.add_argument("--internal-structure", choices=("pass", "fail"), required=True)
    result.add_argument("--lesion-fidelity", choices=("pass", "fail"), required=True)
    result.add_argument("--artifact-check", choices=("pass", "fail"), required=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())

