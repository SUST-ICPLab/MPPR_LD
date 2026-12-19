#!/usr/bin/env python3
"""Freeze Stage 1 only after two independent training seeds have manual PASS gates."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from common import sha256_file, write_json


def load_gate(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected JSON object: %s" % path)
    required = {
        "gate": "step16c_stage1_low16_visual",
        "status": "PASS",
        "manual_decision": True,
        "test_used": False,
    }
    if any(value.get(key) != expected for key, expected in required.items()):
        raise RuntimeError("Stage 1 gate is not an immutable PASS: %s" % path)
    if value.get("audit_status") != "NUMERIC_PASS_REQUIRES_STAGE1_VISUAL_REVIEW":
        raise RuntimeError("Stage 1 gate lacks a numeric PASS: %s" % path)
    return value


def main(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("Promotion record already exists: %s" % args.output)
    first = load_gate(args.gate_a)
    second = load_gate(args.gate_b)
    seeds = [int(first["training_seed"]), int(second["training_seed"])]
    if seeds[0] == seeds[1]:
        raise RuntimeError("Stage 1 promotion requires two independent training seeds.")
    if first.get("checkpoint_sha256") == second.get("checkpoint_sha256"):
        raise RuntimeError("Two gates point to the same checkpoint.")
    if first.get("phase_a_hashes") != second.get("phase_a_hashes"):
        raise RuntimeError("Two training seeds do not share the same frozen Phase-A evidence chain.")
    payload = {
        "gate": "step16c_stage1_low16_two_seed_promotion",
        "status": "PASS",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "training_seeds": seeds,
        "gate_a": str(args.gate_a).replace("\\", "/"),
        "gate_a_sha256": sha256_file(args.gate_a),
        "gate_b": str(args.gate_b).replace("\\", "/"),
        "gate_b_sha256": sha256_file(args.gate_b),
        "checkpoint_sha256": [first["checkpoint_sha256"], second["checkpoint_sha256"]],
        "phase_a_hashes": first["phase_a_hashes"],
        "test_used": False,
        "next_authorized_stage": "five_fold_train_only_stage1_cross_fitting_for_oof_low",
        "stage2_authorized": False,
        "test_access_authorized": False,
    }
    write_json(args.output, payload)
    print("[done] Stage 1 two-seed promotion PASS -> %s" % args.output, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Promote Stage 1 after two independent PASS seeds.")
    result.add_argument("--gate-a", type=Path, required=True)
    result.add_argument("--gate-b", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    main(parser().parse_args())
