#!/usr/bin/env python3
"""Record the failed Step19E generated-low32 full-chain validation gate."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
EXPECTED_STATUS = "NUMERIC_FAIL_RETAIN_STEP16C_AND_REDESIGN_LOW_FREQUENCY"
EXPECTED_FLAGS = ["support_dice_not_materially_worse_than_low32_only"]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return value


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
        raise RuntimeError(f"Step19E generated full-chain gate already exists: {args.output}")
    if not args.reviewer.strip() or len(args.note.strip()) < 100:
        raise ValueError("A named reviewer and at least 100 characters of review are required")
    audit = load_json(args.audit_summary)
    if audit.get("status") != EXPECTED_STATUS or audit.get("flags") != EXPECTED_FLAGS:
        raise RuntimeError("Step19E generated full-chain failure contract changed")
    if audit.get("test_used") is not False or audit.get("quality_claim_authorized") is not False:
        raise RuntimeError("Step19E generated full-chain audit overstepped authorization")
    panels = sorted((args.audit_summary.parent / "per_subject").glob("*.png"))
    if len(panels) != 30:
        raise RuntimeError(f"Expected 30 full-chain panels, found {len(panels)}")
    panel_hashes = {repo_path(path): sha256_file(path) for path in panels}
    if panel_hashes != audit.get("panel_sha256"):
        raise RuntimeError("Step19E generated full-chain panels changed after audit")

    write_json(args.output, {
        "gate": "step19e_generated_low32_full_chain_non_degradation",
        "status": "FAIL",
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
        "oracle_high64_module_passed": True,
        "generated_full_chain_promoted": False,
        "step16c_production_floor_retained": True,
        "visual_diagnostic_review_completed": True,
        "second_seed_authorized": False,
        "additional_training_epochs_authorized": False,
        "train_only_oof_gain_calibration_authorized": True,
        "validation_tuning_authorized": False,
        "quality_claim_authorized": False,
        "next_stage_authorized": "step19f_train_only_oof_high_frequency_gain_calibration",
        "test_access_authorized": False,
        "test_used": False,
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    })
    print(f"[done] Step19E generated full-chain FAIL gate -> {args.output}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--audit-summary", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--reviewer", required=True)
    result.add_argument("--note", required=True)
    return result


if __name__ == "__main__":
    record(parser().parse_args())
