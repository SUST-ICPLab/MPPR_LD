#!/usr/bin/env python3
"""Record the human Step19D versus Step16C non-degradation decision."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

from refiner_common import load_json, repo_path

import sys

STEP19B_SCRIPTS = Path(__file__).resolve().parents[2] / "19b_external_anatomy_generation/scripts"
if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import sha256_file, write_json  # noqa: E402


def record(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise RuntimeError("Step19D visual gate already exists: %s" % args.output)
    decision = args.decision.upper()
    if decision not in {"PASS", "FAIL"}:
        raise ValueError("decision must be PASS or FAIL.")
    if not args.reviewer.strip() or len(args.note.strip()) < 80:
        raise ValueError("A named reviewer and at least 80 characters of substantive review are required.")
    audit = load_json(args.audit_summary)
    numeric_pass = audit.get("status") == "NUMERIC_PASS_REQUIRES_STEP16C_NONDEGRADATION_VISUAL_REVIEW" and audit.get("flags") == []
    if decision == "PASS" and not numeric_pass:
        raise RuntimeError("PASS is forbidden because the Step16C non-degradation numeric gate failed.")
    panel_dir = args.audit_summary.parent / "per_subject"
    panels = sorted(panel_dir.glob("*.png"))
    if len(panels) != 30:
        raise RuntimeError("Expected 30 per-subject three-view panels, found %d." % len(panels))
    panel_hashes = {repo_path(path): sha256_file(path) for path in panels}
    if panel_hashes != audit.get("panel_sha256"):
        raise RuntimeError("Step19D visual panels changed after numeric audit.")
    write_json(
        args.output,
        {
            "gate": "step19d_deterministic_oracle_non_degradation_visual",
            "status": decision,
            "manual_decision": True,
            "reviewer": args.reviewer.strip(),
            "note": args.note.strip(),
            "recorded_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "audit_summary": repo_path(args.audit_summary),
            "audit_summary_sha256": sha256_file(args.audit_summary),
            "numeric_status": audit.get("status"),
            "numeric_flags": audit.get("flags"),
            "panel_count": len(panels),
            "panel_sha256": panel_hashes,
            "step16c_non_degradation_visual_passed": decision == "PASS",
            "quality_claim_authorized": False,
            "second_seed_authorized": decision == "PASS",
            "generated_low32_oof_authorized": False,
            "additional_step19c_high64_epochs_authorized": False,
            "next_step": (
                "train_second_independent_step19d_oracle_seed"
                if decision == "PASS"
                else "retain_frozen_step16c_and_close_or_redesign_step19d"
            ),
            "test_access_authorized": False,
            "test_used": False,
            "implementation_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    print("[done] Step19D oracle visual gate %s -> %s" % (decision, args.output), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--audit-summary", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--decision", required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    return result


if __name__ == "__main__":
    record(parser().parse_args())
