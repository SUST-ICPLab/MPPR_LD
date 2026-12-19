#!/usr/bin/env python3
"""Record the manual Step19E oracle non-degradation decision."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
NUMERIC_PASS = "NUMERIC_PASS_REQUIRES_STEP16C_NONDEGRADATION_VISUAL_REVIEW"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def repo_path(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.write("\n")
    temporary.replace(path)


def record(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise RuntimeError(f"Step19E visual gate already exists: {args.output}")
    decision = args.decision.upper()
    if decision not in {"PASS", "FAIL"}:
        raise ValueError("decision must be PASS or FAIL")
    if not args.reviewer.strip() or len(args.note.strip()) < 80:
        raise ValueError("A named reviewer and at least 80 characters of review are required")

    audit = load_json(args.audit_summary)
    numeric_pass = audit.get("status") == NUMERIC_PASS and audit.get("flags") == []
    if decision == "PASS" and not numeric_pass:
        raise RuntimeError("PASS is forbidden because the numeric non-degradation gate failed")
    if audit.get("test_used") is not False or audit.get("test_access_authorized") is not False:
        raise RuntimeError("Step19E audit violated the validation-only contract")

    panels = sorted((args.audit_summary.parent / "per_subject").glob("*.png"))
    if len(panels) != 30:
        raise RuntimeError(f"Expected 30 three-view panels, found {len(panels)}")
    panel_hashes = {repo_path(path): sha256_file(path) for path in panels}
    if panel_hashes != audit.get("panel_sha256"):
        raise RuntimeError("Step19E panels changed after the numeric audit")

    write_json(
        args.output,
        {
            "gate": "step19e_decoded_edge_guided_oracle_non_degradation_visual",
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
            "oracle_high64_refiner_promoted": decision == "PASS",
            "full_chain_quality_claim_authorized": False,
            "quality_claim_authorized": False,
            "second_seed_authorized": False,
            "generated_low32_validation_authorized": decision == "PASS",
            "additional_training_epochs_authorized": False,
            "next_step": (
                "sample_frozen_step19e_on_generated_low32_validation"
                if decision == "PASS"
                else "retain_frozen_step16c_and_redesign_step19e"
            ),
            "test_access_authorized": False,
            "test_used": False,
            "implementation_sha256": sha256_file(Path(__file__).resolve()),
        },
    )
    print(f"[done] Step19E oracle visual gate {decision} -> {args.output}", flush=True)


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
