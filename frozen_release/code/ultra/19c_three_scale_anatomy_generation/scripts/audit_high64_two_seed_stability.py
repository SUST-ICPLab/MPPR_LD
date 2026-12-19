#!/usr/bin/env python3
"""Compare the two audited formal Step19C High64 training seeds."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from three_scale_common import STEP_ROOT, load_json, repo_path

import sys
from three_scale_common import STEP19B_SCRIPTS

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import sha256_file, write_json  # noqa: E402


PASS_STATUS = "HIGH64_TWO_SEED_STABILITY_PASS_READY_FOR_FULL_DECODE_VALIDATION"
SEEDS = (20260736, 20260737)
BEST_RELATIVE_GAP_LIMIT = 0.05
TAIL20_RELATIVE_GAP_LIMIT = 0.05
BEST_EPOCH_GAP_LIMIT = 20
VALIDATION_CURVE_CORRELATION_MIN = 0.95
TRAIN_CURVE_CORRELATION_MIN = 0.90


def load_history(path: Path) -> List[Dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not value or not all(isinstance(row, dict) for row in value):
        raise RuntimeError("Invalid history: %s" % path)
    return value


def finite(values: np.ndarray) -> bool:
    return bool(np.isfinite(values).all())


def relative_gap(first: float, second: float) -> float:
    return abs(first - second) / max(abs((first + second) / 2.0), 1e-12)


def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError("Audit output directory is non-empty: %s" % args.output_dir)

    runs = []
    for seed, run_dir, audit_path in zip(SEEDS, args.run_dirs, args.audit_summaries):
        contract_path = run_dir / "run_contract.json"
        summary_path = run_dir / "training_summary.json"
        history_path = run_dir / "training_history.json"
        for path in (contract_path, summary_path, history_path, audit_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        contract = load_json(contract_path)
        summary = load_json(summary_path)
        audit_summary = load_json(audit_path)
        history = load_history(history_path)
        validation = np.asarray([row.get("val_weighted_projected_v_mse") for row in history], dtype=np.float64)
        training = np.asarray([row.get("train_weighted_projected_v_mse") for row in history], dtype=np.float64)
        best_position = int(np.argmin(validation))
        runs.append({
            "seed": seed,
            "run_dir": run_dir,
            "contract_path": contract_path,
            "summary_path": summary_path,
            "history_path": history_path,
            "audit_path": audit_path,
            "contract": contract,
            "summary": summary,
            "audit": audit_summary,
            "history": history,
            "validation": validation,
            "training": training,
            "best_epoch": int(history[best_position]["epoch"]),
            "best_validation": float(validation[best_position]),
            "tail20_validation_mean": float(validation[-20:].mean()),
            "tail20_validation_median": float(np.median(validation[-20:])),
            "tail20_training_mean": float(training[-20:].mean()),
        })

    first, second = runs
    comparable_contract_keys = (
        "stage", "formal", "epochs_requested", "batch_size", "gradient_accumulation_steps",
        "dataset", "dataset_sha256", "dataset_audit", "dataset_audit_sha256",
        "mid32_oof", "mid32_oof_sha256", "mid32_oof_gate", "mid32_oof_gate_sha256",
        "training_condition", "generated_low32_fraction_per_epoch", "validation_condition",
        "model_config", "validation_used_for_checkpoint_selection",
        "generated_validation_not_scored_as_paired", "implementation_hashes", "formal_entry",
    )
    best_gap = relative_gap(first["best_validation"], second["best_validation"])
    tail_gap = relative_gap(first["tail20_validation_mean"], second["tail20_validation_mean"])
    validation_correlation = float(np.corrcoef(first["validation"], second["validation"])[0, 1])
    training_correlation = float(np.corrcoef(first["training"], second["training"])[0, 1])
    validation_rmse = float(np.sqrt(np.mean((first["validation"] - second["validation"]) ** 2)))
    checks = {
        "both_independent_audits_pass": all(run["audit"].get("flags") == [] and str(run["audit"].get("status", "")).startswith("HIGH64_FORMAL_TRAINING_AUDIT_PASS") for run in runs),
        "seed_identities_exact": all(run["contract"].get("seed") == run["seed"] for run in runs),
        "run_names_exact": all(run["contract"].get("run_name") == run["run_dir"].name for run in runs),
        "contracts_identical_except_seed_and_run": all(first["contract"].get(key) == second["contract"].get(key) for key in comparable_contract_keys),
        "both_test_unused": all(run["contract"].get("test_used") is False and run["summary"].get("test_used") is False and run["audit"].get("test_used") is False for run in runs),
        "histories_same_nonzero_length": len(first["history"]) == len(second["history"]) > 0,
        "all_losses_finite": all(finite(run["validation"]) and finite(run["training"]) for run in runs),
        "all_epochs_exact_28_28": all(all(row.get("generated_low32_count") == 28 and row.get("true_low32_count") == 28 for row in run["history"]) for run in runs),
        "best_relative_gap_within_5_percent": best_gap <= BEST_RELATIVE_GAP_LIMIT,
        "tail20_relative_gap_within_5_percent": tail_gap <= TAIL20_RELATIVE_GAP_LIMIT,
        "best_epoch_gap_within_20": abs(first["best_epoch"] - second["best_epoch"]) <= BEST_EPOCH_GAP_LIMIT,
        "validation_curve_correlation_at_least_0p95": validation_correlation >= VALIDATION_CURVE_CORRELATION_MIN,
        "training_curve_correlation_at_least_0p90": training_correlation >= TRAIN_CURVE_CORRELATION_MIN,
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = PASS_STATUS if not flags else "HIGH64_TWO_SEED_STABILITY_FAIL_REQUIRES_INVESTIGATION"
    rows = []
    for run in runs:
        rows.append({
            "seed": run["seed"],
            "run_name": run["run_dir"].name,
            "epochs_completed": len(run["history"]),
            "best_epoch": run["best_epoch"],
            "best_val_weighted_projected_v_mse": run["best_validation"],
            "tail20_validation_mean": run["tail20_validation_mean"],
            "tail20_validation_median": run["tail20_validation_median"],
            "tail20_training_mean": run["tail20_training_mean"],
            "run_contract_sha256": sha256_file(run["contract_path"]),
            "training_summary_sha256": sha256_file(run["summary_path"]),
            "training_history_sha256": sha256_file(run["history_path"]),
            "independent_audit_sha256": sha256_file(run["audit_path"]),
        })
    receipt = {
        "status": status,
        "flags": flags,
        "checks": checks,
        "registered_engineering_thresholds": {
            "best_relative_gap_max": BEST_RELATIVE_GAP_LIMIT,
            "tail20_validation_mean_relative_gap_max": TAIL20_RELATIVE_GAP_LIMIT,
            "best_epoch_absolute_gap_max": BEST_EPOCH_GAP_LIMIT,
            "validation_curve_correlation_min": VALIDATION_CURVE_CORRELATION_MIN,
            "training_curve_correlation_min": TRAIN_CURVE_CORRELATION_MIN,
        },
        "seed_metrics": rows,
        "comparison": {
            "best_validation_relative_gap": best_gap,
            "tail20_validation_mean_relative_gap": tail_gap,
            "best_epoch_absolute_gap": abs(first["best_epoch"] - second["best_epoch"]),
            "validation_curve_correlation": validation_correlation,
            "training_curve_correlation": training_correlation,
            "validation_curve_rmse": validation_rmse,
        },
        "test_access_authorized": False,
        "test_used": False,
        "decoded_mri_quality_claim_authorized": False,
        "full_decode_validation_authorized": not flags,
        "next_step": "Generate validation low32 and high64 residuals, compose z64, decode with the frozen transfer autoencoder, then run numeric and visual gates.",
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "stability_summary.json", receipt)
    (args.output_dir / "STABILITY_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s best_gap=%.6f val_corr=%.6f" % (status, flags, best_gap, validation_correlation), flush=True)
    if flags:
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit stability of the two formal High64 training seeds.")
    result.add_argument("--run-dirs", type=Path, nargs=2, default=[
        STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260736",
        STEP_ROOT / "outputs/step19c_high64_q2_bc24_seed20260737",
    ])
    result.add_argument("--audit-summaries", type=Path, nargs=2, default=[
        STEP_ROOT / "audit/high64_formal_seed20260736/audit_summary.json",
        STEP_ROOT / "audit/high64_formal_seed20260737/audit_summary.json",
    ])
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "audit/high64_two_seed_stability")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
