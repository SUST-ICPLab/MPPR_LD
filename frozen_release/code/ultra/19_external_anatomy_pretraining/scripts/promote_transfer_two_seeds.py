#!/usr/bin/env python3
"""Promote Step19 Phase A only after two controlled paired seeds pass."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from common import sha256_file, write_json


LESION_METRICS = ("lesion_l1", "lesion_boundary_l1", "lesion_contrast_l1")


def load_evidence(directory: Path) -> Dict[str, Any]:
    numeric_path = directory / "numeric_audit.json"
    gate_path = directory / "TRANSFER_VISUAL_GATE.json"
    if not numeric_path.exists() or not gate_path.exists():
        raise FileNotFoundError("Missing numeric audit or visual gate in %s" % directory)
    numeric = json.loads(numeric_path.read_text(encoding="utf-8"))
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if numeric.get("status") != "NUMERIC_COMPLETE_REQUIRES_VISUAL_GATE":
        raise RuntimeError("Invalid numeric audit status: %s" % directory)
    if gate.get("status") != "VISUAL_PASS" or gate.get("decision") != "PASS":
        raise RuntimeError("Visual gate did not pass: %s" % directory)
    if gate.get("numeric_audit_sha256") != sha256_file(numeric_path):
        raise RuntimeError("Visual gate is not bound to the current numeric audit")
    if numeric.get("test_used") is not False or gate.get("test_used") is not False:
        raise RuntimeError("Evidence indicates test access")
    return {"directory": directory, "numeric_path": numeric_path, "gate_path": gate_path, "numeric": numeric, "gate": gate}


def delta_mean(evidence: Dict[str, Any], metric: str) -> float:
    return float(evidence["numeric"]["metrics"][metric]["delta_transfer_minus_scratch"]["mean"])


def run(args: argparse.Namespace) -> None:
    evidence = [load_evidence(args.seed_a_dir), load_evidence(args.seed_b_dir)]
    seeds = [int(item["numeric"]["finetune_seed"]) for item in evidence]
    if len(set(seeds)) != 2:
        raise RuntimeError("Promotion requires two distinct fine-tuning seeds")
    if evidence[0]["numeric"]["manifest_sha256"] != evidence[1]["numeric"]["manifest_sha256"]:
        raise RuntimeError("Seeds used different canonical manifests")
    if evidence[0]["numeric"]["subjects"] != evidence[1]["numeric"]["subjects"]:
        raise RuntimeError("Seeds used different validation subjects")
    if evidence[0]["numeric"]["external_pretrain_checkpoint_sha256"] != evidence[1]["numeric"]["external_pretrain_checkpoint_sha256"]:
        raise RuntimeError("Phase A requires the same frozen external-pretraining checkpoint across fine-tune seeds")

    checks: List[Dict[str, Any]] = []
    for item in evidence:
        numeric = item["numeric"]
        seed = int(numeric["finetune_seed"])
        lesion_improvements = sum(delta_mean(item, metric) < 0.0 for metric in LESION_METRICS)
        global_values = numeric["metrics"]["global_l1"]
        global_relative = float(global_values["delta_transfer_minus_scratch"]["mean"]) / max(float(global_values["scratch_mean"]), 1e-12)
        support_delta = delta_mean(item, "support_dice")
        seed_checks = {
            "seed": seed,
            "primary_lesion_l1_improved": delta_mean(item, "lesion_l1") < 0.0,
            "lesion_endpoints_improved_count": lesion_improvements,
            "at_least_two_of_three_lesion_endpoints_improved": lesion_improvements >= 2,
            "global_l1_relative_change": global_relative,
            "global_l1_degradation_at_most_2_percent": global_relative <= 0.02,
            "support_dice_change": support_delta,
            "support_dice_decrease_at_most_0_02": support_delta >= -0.02,
            "visual_gate_pass": True,
        }
        seed_checks["pass"] = all(
            seed_checks[key]
            for key in (
                "primary_lesion_l1_improved",
                "at_least_two_of_three_lesion_endpoints_improved",
                "global_l1_degradation_at_most_2_percent",
                "support_dice_decrease_at_most_0_02",
                "visual_gate_pass",
            )
        )
        checks.append(seed_checks)
    promoted = all(item["pass"] for item in checks)
    output_path = args.output_path
    if output_path.exists() and not args.overwrite:
        raise RuntimeError("Promotion file exists: %s" % output_path)
    write_json(
        output_path,
        {
            "schema_version": "step19_external_anatomy_v1",
            "status": "PROMOTED" if promoted else "NOT_PROMOTED",
            "decision": "external_anatomy_pretraining_supported" if promoted else "effect_not_replicated_under_preregistered_criteria",
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
            "fine_tune_seeds": seeds,
            "fixed_external_pretrain_checkpoint_sha256": evidence[0]["numeric"]["external_pretrain_checkpoint_sha256"],
            "manifest_sha256": evidence[0]["numeric"]["manifest_sha256"],
            "criteria": {
                "primary": "transfer lesion_l1 lower than scratch in both seeds",
                "lesion_guardrail": "at least 2/3 lesion endpoints improve in each seed",
                "global_guardrail": "global_l1 degradation <= 2% in each seed",
                "anatomy_guardrail": "support_dice decrease <= 0.02 in each seed",
                "visual_guardrail": "both paired visual gates PASS",
            },
            "seed_checks": checks,
            "evidence": [
                {
                    "numeric_audit": str(item["numeric_path"]),
                    "numeric_audit_sha256": sha256_file(item["numeric_path"]),
                    "visual_gate": str(item["gate_path"]),
                    "visual_gate_sha256": sha256_file(item["gate_path"]),
                }
                for item in evidence
            ],
            "test_used": False,
            "next_authorized_step": "design_generative_integration_without_test_access" if promoted else "stop_branch_or_redesign",
        },
    )
    print("[done] status=%s path=%s" % ("PROMOTED" if promoted else "NOT_PROMOTED", output_path), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Promote Step19 transfer after two controlled seeds.")
    result.add_argument("--seed-a-dir", type=Path, required=True)
    result.add_argument("--seed-b-dir", type=Path, required=True)
    result.add_argument("--output-path", type=Path, required=True)
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())

