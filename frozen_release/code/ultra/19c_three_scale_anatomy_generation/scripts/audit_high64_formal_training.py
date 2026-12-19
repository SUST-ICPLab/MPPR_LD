#!/usr/bin/env python3
"""Independently audit a completed formal Step19C High64 training run."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch

from high64_common import HIGH64_STAGE, build_model
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json, repo_path

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import sha256_file, torch_load_compatible, write_json  # noqa: E402


PASS_STATUS = "HIGH64_FORMAL_TRAINING_AUDIT_PASS_READY_FOR_SECOND_SEED"
EXPECTED_MODEL_CONFIG = {
    "architecture": "High64ResidualUNet",
    "target_channels": 2,
    "low_condition_channels": 2,
    "spatial_condition_channels": 3,
    "target_shape": [2, 64, 64, 64],
    "low_shape": [2, 32, 32, 32],
    "base_channels": 24,
    "time_dim": 128,
    "dropout": 0.1,
    "attention_heads": 4,
}


def load_json_list(path: Path) -> List[Dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise RuntimeError("Expected JSON array of objects: %s" % path)
    return value


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def checkpoint_checks(
    checkpoint: Dict[str, Any],
    contract: Dict[str, Any],
    expected_epoch: int,
) -> Dict[str, bool]:
    return {
        "stage_identity": checkpoint.get("stage") == contract.get("stage") == HIGH64_STAGE,
        "formal_checkpoint_status": checkpoint.get("status") == "FORMAL_CHECKPOINT",
        "epoch_matches_history": checkpoint.get("epoch") == expected_epoch,
        "model_config_bound": checkpoint.get("model_config") == contract.get("model_config") == EXPECTED_MODEL_CONFIG,
        "dataset_hash_bound": checkpoint.get("dataset_sha256") == contract.get("dataset_sha256"),
        "mid32_oof_hash_bound": checkpoint.get("mid32_oof_sha256") == contract.get("mid32_oof_sha256"),
        "mid32_oof_gate_hash_bound": checkpoint.get("mid32_oof_gate_sha256") == contract.get("mid32_oof_gate_sha256"),
        "test_unused": checkpoint.get("test_used") is False,
    }


def state_load_checks(checkpoint: Dict[str, Any]) -> Dict[str, bool]:
    checks: Dict[str, bool] = {}
    for state_name in ("model_state", "ema_model_state"):
        try:
            model = build_model(checkpoint.get("model_config") or {}).eval()
            model.load_state_dict(checkpoint[state_name], strict=True)
            checks["%s_loads_strictly" % state_name] = True
        except Exception:
            checks["%s_loads_strictly" % state_name] = False
    return checks


def audit(args: argparse.Namespace) -> None:
    run_dir = args.output_dir / args.run_name
    contract_path = run_dir / "run_contract.json"
    summary_path = run_dir / "training_summary.json"
    history_path = run_dir / "training_history.json"
    best_path = run_dir / "checkpoints/best.pt"
    final_path = run_dir / "checkpoints/final.pt"
    implementation_path = Path(__file__).resolve().parent / "train_high64_formal.py"
    entry_path = Path(__file__).resolve().parent / "train_high64_formal_entry.py"
    required = [
        contract_path, summary_path, history_path, best_path, final_path,
        args.dataset, args.mid32_oof, args.mid32_oof_gate,
        implementation_path, entry_path,
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.audit_dir.exists() and any(args.audit_dir.iterdir()) and not args.overwrite:
        raise RuntimeError("Audit output directory is non-empty: %s" % args.audit_dir)

    contract = load_json(contract_path)
    summary = load_json(summary_path)
    history = load_json_list(history_path)
    best_checkpoint = torch_load_compatible(best_path, "cpu")
    final_checkpoint = torch_load_compatible(final_path, "cpu")
    actual_hashes = {
        "best_checkpoint_sha256": sha256_file(best_path),
        "final_checkpoint_sha256": sha256_file(final_path),
        "dataset_sha256": sha256_file(args.dataset),
        "mid32_oof_sha256": sha256_file(args.mid32_oof),
        "mid32_oof_gate_sha256": sha256_file(args.mid32_oof_gate),
        "train_high64_formal_sha256": sha256_file(implementation_path),
        "train_high64_formal_entry_sha256": sha256_file(entry_path),
    }
    implementation_hashes = contract.get("implementation_hashes") or {}
    epochs = [row.get("epoch") for row in history]
    finite_history = bool(history) and all(
        finite_number(row.get("train_weighted_projected_v_mse"))
        and finite_number(row.get("val_weighted_projected_v_mse"))
        for row in history
    )
    best_row = min(history, key=lambda row: float(row.get("val_weighted_projected_v_mse", math.inf))) if finite_history else {}
    best_epoch = int(best_row.get("epoch", -1))
    final_epoch = int(history[-1].get("epoch", -1)) if history else -1
    best_value = float(best_row.get("val_weighted_projected_v_mse", math.nan))

    checks: Dict[str, bool] = {
        "formal_contract_identity": contract.get("formal") is True and contract.get("stage") == HIGH64_STAGE,
        "run_identity": contract.get("run_name") == args.run_name and contract.get("seed") == args.expected_seed,
        "fixed_training_configuration": contract.get("model_config") == EXPECTED_MODEL_CONFIG
        and contract.get("batch_size") == 1
        and contract.get("gradient_accumulation_steps") == 4
        and contract.get("epochs_requested") == 400,
        "training_condition_disclosed": contract.get("training_condition") == "50_percent_true_low32_plus_50_percent_generated_low32_oof"
        and contract.get("generated_low32_fraction_per_epoch") == 0.5,
        "validation_semantics_bound": contract.get("validation_condition") == "true_low32_only_paired_checkpoint_metric"
        and contract.get("validation_used_for_checkpoint_selection") is True
        and contract.get("generated_validation_not_scored_as_paired") is True,
        "contract_test_unused": contract.get("test_used") is False,
        "dataset_actual_hash_matches_contract": actual_hashes["dataset_sha256"] == contract.get("dataset_sha256"),
        "mid32_oof_actual_hash_matches_contract": actual_hashes["mid32_oof_sha256"] == contract.get("mid32_oof_sha256"),
        "mid32_oof_gate_actual_hash_matches_contract": actual_hashes["mid32_oof_gate_sha256"] == contract.get("mid32_oof_gate_sha256"),
        "implementation_actual_hash_matches_contract": actual_hashes["train_high64_formal_sha256"] == implementation_hashes.get("train_high64_formal_sha256"),
        "entry_actual_hash_matches_contract": actual_hashes["train_high64_formal_entry_sha256"] == implementation_hashes.get("train_high64_formal_entry_sha256"),
        "history_has_214_epochs": len(history) == 214,
        "history_epochs_consecutive": epochs == list(range(1, len(history) + 1)),
        "history_losses_finite": finite_history,
        "history_exact_28_generated_28_true": bool(history) and all(
            row.get("generated_low32_count") == 28 and row.get("true_low32_count") == 28 for row in history
        ),
        "history_best_epoch_194": best_epoch == 194,
        "early_stop_after_20_stale_epochs": final_epoch == best_epoch + 20 == 214,
        "summary_status_requires_audit": summary.get("status") == "HIGH64_FORMAL_TRAINING_COMPLETE_REQUIRES_VALIDATION_AUDIT",
        "summary_epochs_match_history": summary.get("epochs_completed") == len(history),
        "summary_best_matches_history": finite_number(summary.get("best_val_weighted_projected_v_mse"))
        and math.isclose(float(summary["best_val_weighted_projected_v_mse"]), best_value, rel_tol=0.0, abs_tol=1e-12),
        "summary_bindings_match_contract": all(
            summary.get(name) == contract.get(name)
            for name in ("dataset_sha256", "mid32_oof_sha256", "mid32_oof_gate_sha256", "implementation_hashes")
        ),
        "summary_validation_semantics_bound": summary.get("validation_used_for_checkpoint_selection") is True
        and summary.get("generated_validation_not_scored_as_paired") is True,
        "summary_test_unused": summary.get("test_used") is False,
    }
    checks.update({"best_%s" % name: passed for name, passed in checkpoint_checks(best_checkpoint, contract, best_epoch).items()})
    checks.update({"final_%s" % name: passed for name, passed in checkpoint_checks(final_checkpoint, contract, final_epoch).items()})
    checks.update({"best_%s" % name: passed for name, passed in state_load_checks(best_checkpoint).items()})
    checks.update({"final_%s" % name: passed for name, passed in state_load_checks(final_checkpoint).items()})

    flags = [name for name, passed in checks.items() if not passed]
    status = PASS_STATUS if not flags else "HIGH64_FORMAL_TRAINING_AUDIT_FAIL"
    receipt = {
        "status": status,
        "flags": flags,
        "checks": checks,
        "run_name": args.run_name,
        "expected_seed": args.expected_seed,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_weighted_projected_v_mse": best_value,
        "final_epoch": final_epoch,
        "actual_sha256": actual_hashes,
        "run_contract": repo_path(contract_path),
        "run_contract_sha256": sha256_file(contract_path),
        "training_summary": repo_path(summary_path),
        "training_summary_sha256": sha256_file(summary_path),
        "training_history": repo_path(history_path),
        "training_history_sha256": sha256_file(history_path),
        "test_access_authorized": False,
        "test_used": False,
        "decoded_mri_quality_claim_authorized": False,
        "second_seed_training_authorized": not flags,
        "next_step": "Run the unchanged High64 configuration with seed 20260737, then independently audit that run.",
    }
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.audit_dir / "audit_summary.json", receipt)
    (args.audit_dir / "AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s best_epoch=%d final_epoch=%d" % (status, flags, best_epoch, final_epoch), flush=True)
    if flags:
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit a completed formal Step19C High64 training run.")
    result.add_argument("--run-name", default="step19c_high64_q2_bc24_seed20260736")
    result.add_argument("--expected-seed", type=int, default=20260736)
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--mid32-oof", type=Path, default=STEP_ROOT / "oof/step19c_mid32_crossfit_v1/mid32_train_oof_low32.pt")
    result.add_argument("--mid32-oof-gate", type=Path, default=STEP_ROOT / "evaluation/step19c_mid32_crossfit_oof_gate/MID32_OOF_VISUAL_GATE.json")
    result.add_argument("--audit-dir", type=Path, default=STEP_ROOT / "audit/high64_formal_seed20260736")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
