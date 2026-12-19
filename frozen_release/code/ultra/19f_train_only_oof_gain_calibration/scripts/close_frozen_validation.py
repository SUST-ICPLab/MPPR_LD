#!/usr/bin/env python3
"""Close Step19F when the selected gain exactly matches existing validation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
STEP_ROOT = HERE.parent
ULTRA_ROOT = STEP_ROOT.parent
REPO_ROOT = Path(__file__).resolve().parents[4]

CALIBRATION_PASS = "CALIBRATION_PASS_READY_FOR_FROZEN_VALIDATION"
CLOSURE_STATUS = "FROZEN_VALIDATION_FAIL_SELECTED_GAIN_EQUIVALENT_TO_STEP19E"
EXPECTED_GAIN = 1.0


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError("Expected a JSON object: %s" % path)
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def repo_path(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_effects(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def close(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Step19F closure output is non-empty: %s" % args.output_dir)

    selected = load_json(args.selected_gain)
    calibration = load_json(args.calibration_summary)
    gate = load_json(args.full_chain_gate)
    audit = load_json(args.full_chain_audit)
    sampling = load_json(args.sampling_summary)

    require(selected.get("status") == CALIBRATION_PASS, "Step19F selection is not PASS")
    require(float(selected.get("selected_gain")) == EXPECTED_GAIN, "Selected gain is not exactly 1.0")
    require(selected.get("split") == "train_only_crossfit_oof", "Selection did not use train-only OOF")
    require(selected.get("official_validation_used") is False, "Validation influenced gain selection")
    require(selected.get("validation_tuning_authorized") is False, "Validation tuning was authorized")
    require(selected.get("test_used") is False, "Selection used test")

    require(
        selected.get("selection_summary_sha256") == sha256_file(args.calibration_summary),
        "SELECTED_GAIN/calibration summary hash mismatch",
    )
    require(calibration.get("status") == CALIBRATION_PASS, "Calibration summary is not PASS")
    require(float(calibration.get("selected_gain")) == EXPECTED_GAIN, "Calibration gain differs")
    require(calibration.get("official_validation_used") is False, "Calibration used validation")
    require(calibration.get("frozen_validation_authorized") is True, "Frozen validation was not authorized")
    require(calibration.get("test_used") is False, "Calibration used test")
    require(
        calibration.get("implementation_sha256") == sha256_file(args.calibration_implementation),
        "Calibration implementation changed",
    )
    require(
        calibration.get("step19e_full_chain_fail_gate_sha256") == sha256_file(args.full_chain_gate),
        "Calibration/full-chain gate binding changed",
    )

    expected_gate = {
        "gate": "step19e_generated_low32_full_chain_non_degradation",
        "status": "FAIL",
        "manual_decision": True,
        "generated_full_chain_promoted": False,
        "step16c_production_floor_retained": True,
        "validation_tuning_authorized": False,
        "quality_claim_authorized": False,
        "test_used": False,
    }
    require(all(gate.get(key) == value for key, value in expected_gate.items()), "Step19E gate contract changed")
    require(gate.get("numeric_flags") == ["support_dice_not_materially_worse_than_low32_only"], "Unexpected gate flags")
    require(gate.get("audit_summary_sha256") == sha256_file(args.full_chain_audit), "Gate/audit hash mismatch")
    require(gate.get("panel_count") == 30 and len(gate.get("panel_sha256", {})) == 30, "Panel evidence changed")

    require(audit.get("status") == "NUMERIC_FAIL_RETAIN_STEP16C_AND_REDESIGN_LOW_FREQUENCY", "Audit status changed")
    require(audit.get("flags") == ["support_dice_not_materially_worse_than_low32_only"], "Audit flags changed")
    require(audit.get("checks", {}).get("support_dice_not_materially_worse_than_low32_only") is False, "Expected support failure missing")
    require(audit.get("test_used") is False, "Existing frozen validation used test")
    require(
        audit.get("implementation_sha256") == sha256_file(args.audit_implementation),
        "Frozen validation audit implementation changed",
    )
    require(audit.get("sample_payload_sha256") == sha256_file(args.sample_payload), "Audit/sample hash mismatch")
    require(sampling.get("sample_payload_sha256") == sha256_file(args.sample_payload), "Sampling/sample hash mismatch")
    require(sampling.get("deterministic_given_low32") is True, "Existing sample is not deterministic")
    require(sampling.get("new_randomness_introduced") is False, "Existing sample introduced randomness")
    require(sampling.get("test_used") is False, "Existing sampling used test")

    effects = read_effects(args.calibration_effects)
    selected_effects = [row for row in effects if float(row["gain"]) == EXPECTED_GAIN]
    require(len(selected_effects) == 56, "Expected 56 selected-gain OOF effects")
    require(len({row["subject_id"] for row in selected_effects}) == 56, "OOF subject identities are not unique")
    require(all(row["gradient_distance_improved"] == "1" for row in selected_effects), "OOF gradient improvement changed")

    groups = audit["groups"]
    low_dice = float(groups["generated_low32_only"]["support_soft_dice_median"])
    selected_dice = float(groups["generated_step19e"]["support_soft_dice_median"])
    support_dice_drop = low_dice - selected_dice
    require(support_dice_drop > 0.01, "Existing frozen validation no longer reproduces the registered failure")

    output = {
        "gate": "step19f_selected_gain_frozen_validation_closure",
        "status": CLOSURE_STATUS,
        "selected_gain": EXPECTED_GAIN,
        "equivalence": {
            "existing_step19e_formula": "generated_parent + predicted_high_residual64",
            "step19f_formula": "generated_parent + selected_gain * predicted_high_residual64",
            "exact_equivalence_at_selected_gain": True,
            "new_inference_executed": False,
            "validation_recomputed": False,
            "reason": "The selected gain is exactly 1.0, so the frozen Step19F output is identical to the existing deterministic Step19E validation output.",
        },
        "train_only_calibration": {
            "status": calibration["status"],
            "subject_count": calibration["subject_count"],
            "split": calibration["split"],
            "gradient_distance_improved_fraction": calibration["eligibility"]["gain_1.00"]["gradient_distance_improved_fraction"],
            "support_mae_change_median": calibration["eligibility"]["gain_1.00"]["support_mae_change_median"],
            "support_dice_change_median": calibration["eligibility"]["gain_1.00"]["support_dice_change_median"],
            "official_validation_used": False,
        },
        "frozen_validation_result": {
            "inherited_status": gate["status"],
            "numeric_status": gate["numeric_status"],
            "numeric_flags": gate["numeric_flags"],
            "generated_low32_support_dice_median": low_dice,
            "selected_gain_support_dice_median": selected_dice,
            "support_dice_drop": support_dice_drop,
            "registered_tolerance": 0.01,
            "panel_count": gate["panel_count"],
            "manual_review_reused": True,
            "generated_full_chain_promoted": False,
            "step16c_production_floor_retained": True,
        },
        "evidence_sha256": {
            "selected_gain": sha256_file(args.selected_gain),
            "calibration_summary": sha256_file(args.calibration_summary),
            "calibration_effects": sha256_file(args.calibration_effects),
            "step19e_full_chain_gate": sha256_file(args.full_chain_gate),
            "step19e_full_chain_audit": sha256_file(args.full_chain_audit),
            "step19e_sampling_summary": sha256_file(args.sampling_summary),
            "step19e_sample_payload": sha256_file(args.sample_payload),
            "calibration_implementation": sha256_file(args.calibration_implementation),
            "step19e_audit_implementation": sha256_file(args.audit_implementation),
        },
        "quality_claim_authorized": False,
        "second_seed_authorized": False,
        "additional_training_epochs_authorized": False,
        "validation_tuning_authorized": False,
        "test_access_authorized": False,
        "test_used": False,
        "next_stage": "redesign_mid32_low_frequency_anatomy_generation",
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    output_path = args.output_dir / "FROZEN_VALIDATION_CLOSURE.json"
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("[%s] %s" % (CLOSURE_STATUS, output_path), flush=True)


def parser() -> argparse.ArgumentParser:
    calibration_dir = STEP_ROOT / "calibration/step19f_oof_gain_calibration_v1"
    full_eval = ULTRA_ROOT / "19e_decoded_edge_guided_refiner/evaluation/step19e_edge_generated_low32_seed20260740_val_gate"
    sample_dir = ULTRA_ROOT / "19e_decoded_edge_guided_refiner/samples/step19e_edge_generated_low32_seed20260740_val"
    result = argparse.ArgumentParser()
    result.add_argument("--selected-gain", type=Path, default=calibration_dir / "SELECTED_GAIN.json")
    result.add_argument("--calibration-summary", type=Path, default=calibration_dir / "step19f_oof_gain_calibration_summary.json")
    result.add_argument("--calibration-effects", type=Path, default=calibration_dir / "step19f_oof_gain_effects.csv")
    result.add_argument("--calibration-implementation", type=Path, default=STEP_ROOT / "scripts/calibrate_oof_gain.py")
    result.add_argument("--full-chain-gate", type=Path, default=full_eval / "GENERATED_FULL_CHAIN_GATE.json")
    result.add_argument("--full-chain-audit", type=Path, default=full_eval / "step19e_generated_full_chain_audit_summary.json")
    result.add_argument("--sampling-summary", type=Path, default=sample_dir / "sampling_summary.json")
    result.add_argument("--sample-payload", type=Path, default=sample_dir / "step19e_generated_low32_validation.pt")
    result.add_argument("--audit-implementation", type=Path, default=ULTRA_ROOT / "19e_decoded_edge_guided_refiner/scripts/audit_edge_generated_validation.py")
    result.add_argument("--output-dir", type=Path, required=True)
    return result


if __name__ == "__main__":
    close(parser().parse_args())
