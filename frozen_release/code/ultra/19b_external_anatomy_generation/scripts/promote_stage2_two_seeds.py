#!/usr/bin/env python3
"""Freeze two independent Stage 2 validation PASS gates without opening test."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from common import sha256_file, write_json
from stage2_common import STAGE2_TRAINING_SEEDS, load_json


def validate_gate(path: Path) -> Dict[str, Any]:
    gate = load_json(path)
    required = {
        "gate": "step19b_stage2_oracle_and_end_to_end_visual",
        "status": "PASS", "manual_decision": True,
        "stage2_seed_validated": True, "two_seed_promotion_required": True,
        "test_access_authorized": False, "test_used": False,
    }
    if any(gate.get(key) != value for key, value in required.items()):
        raise RuntimeError("Stage 2 gate is incomplete or over-authorized: %s" % path)
    if int(gate.get("training_seed", -1)) not in STAGE2_TRAINING_SEEDS:
        raise RuntimeError("Unexpected Stage 2 training seed: %s" % path)
    if not str(gate.get("reviewer", "")).strip() or len(str(gate.get("note", "")).strip()) < 60:
        raise RuntimeError("Stage 2 gate lacks substantive manual review: %s" % path)
    return gate


def promote(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise RuntimeError("Stage 2 promotion already exists: %s" % args.output)
    gate_paths = [args.gate_a, args.gate_b]
    gates = [validate_gate(path) for path in gate_paths]
    seeds = [int(gate["training_seed"]) for gate in gates]
    if sorted(seeds) != sorted(STAGE2_TRAINING_SEEDS):
        raise RuntimeError("Promotion requires exactly the two preregistered Stage 2 seeds.")
    if len({gate["checkpoint_sha256"] for gate in gates}) != 2:
        raise RuntimeError("Stage 2 gates do not bind independent checkpoints.")
    if gates[0].get("input_hashes") != gates[1].get("input_hashes"):
        raise RuntimeError("Stage 2 gates use different frozen input evidence.")
    if gates[0].get("training_implementation_hashes") != gates[1].get("training_implementation_hashes"):
        raise RuntimeError("Stage 2 training implementation changed between seeds.")
    if gates[0].get("validation_implementation_hashes") != gates[1].get("validation_implementation_hashes"):
        raise RuntimeError("Stage 2 sampling/audit implementation changed between seeds.")
    selected_index = min(range(2), key=lambda index: (float(gates[index]["selection_score"]), seeds[index]))
    selected = gates[selected_index]
    write_json(args.output, {
        "gate": "step19b_stage2_two_seed_promotion",
        "status": "PASS", "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "training_seeds": seeds,
        "gate_paths": [str(path).replace("\\", "/") for path in gate_paths],
        "gate_sha256": [sha256_file(path) for path in gate_paths],
        "checkpoint_sha256": [gate["checkpoint_sha256"] for gate in gates],
        "selection_scores": [float(gate["selection_score"]) for gate in gates],
        "selection_rule": "lower preregistered mixed true-low/generated-low validation denoising score among two independently gated seeds",
        "selected_training_seed": int(selected["training_seed"]),
        "selected_checkpoint": selected["checkpoint"],
        "selected_checkpoint_sha256": selected["checkpoint_sha256"],
        "selected_sample_payload_sha256": selected["sample_payload_sha256"],
        "selected_audit_summary_sha256": selected["audit_summary_sha256"],
        "input_hashes": selected["input_hashes"],
        "training_implementation_hashes": selected["training_implementation_hashes"],
        "validation_implementation_hashes": selected["validation_implementation_hashes"],
        "stage2_validation_complete": True,
        "final_test_protocol_registration_required": True,
        "test_access_authorized": False, "test_used": False,
        "next_authorized_stage": "freeze_thresholds_and_register_one_time_final_test_protocol",
        "interpretation": "Two-seed Stage 2 validation is complete. Test remains locked until a separate immutable one-time test protocol is registered.",
    })
    print("[done] Stage 2 two-seed promotion; selected seed=%d -> %s" % (selected["training_seed"], args.output), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Promote two independent Stage 2 PASS seeds.")
    result.add_argument("--gate-a", type=Path, required=True)
    result.add_argument("--gate-b", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    promote(parser().parse_args())
