#!/usr/bin/env python3
"""Independently audit a Step19C Mid32 smoke run."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List

import torch

from mid32_common import MID32_STAGE, build_model, low16_normalization, project_q2, residual_scale
from three_scale_common import STEP_ROOT, load_json, repo_path

import sys
from three_scale_common import STEP19B_SCRIPTS

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import downsample_blocks, sha256_file, torch_load_compatible, write_json  # noqa: E402


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def audit(args: argparse.Namespace) -> None:
    run_dir = args.output_dir / args.run_name
    contract_path = run_dir / "run_contract.json"
    history_path = run_dir / "training_history.json"
    checkpoint_path = run_dir / "checkpoints/best.pt"
    status_path = run_dir / "SMOKE_STATUS.txt"
    required = [contract_path, history_path, checkpoint_path, status_path, args.dataset, args.dataset_audit]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    flags: List[str] = []
    contract = load_json(contract_path)
    history = load_json_list(history_path)
    dataset_audit = load_json(args.dataset_audit)
    dataset = torch_load_compatible(args.dataset, "cpu")
    checkpoint = torch_load_compatible(checkpoint_path, "cpu")

    checks: Dict[str, bool] = {
        "contract_is_smoke_only": contract.get("formal") is False and contract.get("smoke_only") is True,
        "stage_identity": contract.get("stage") == MID32_STAGE and checkpoint.get("stage") == MID32_STAGE,
        "smoke_status_not_formal": status_path.read_text(encoding="utf-8").strip() == "SMOKE_PASS_NOT_FORMAL",
        "dataset_hash_bound": contract.get("dataset_sha256") == sha256_file(args.dataset) == checkpoint.get("dataset_sha256"),
        "audit_hash_bound": contract.get("dataset_audit_sha256") == sha256_file(args.dataset_audit) == checkpoint.get("audit_summary_sha256"),
        "dataset_audit_pass": dataset_audit.get("status") == "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" and dataset_audit.get("flags") == [],
        "test_isolated": contract.get("test_used") is False and checkpoint.get("test_used") is False and dataset_audit.get("test_used") is False,
        "formal_not_authorized_by_smoke": contract.get("formal_training_authorized") is False and contract.get("official_validation_selection_authorized") is False,
        "true_low_only_disclosed": contract.get("training_condition") == "true_low16_only_smoke" and contract.get("generated_low16_oof_used") is False,
        "history_finite": bool(history) and all(finite_number(row.get("train_weighted_projected_v_mse")) and finite_number(row.get("val_weighted_projected_v_mse")) for row in history),
        "checkpoint_marked_nonformal": checkpoint.get("status") == "SMOKE_CHECKPOINT_NOT_FORMAL",
    }

    model = build_model(checkpoint.get("model_config") or {}).eval()
    try:
        model.load_state_dict(checkpoint["ema_model_state"], strict=True)
        checks["ema_state_loads_strictly"] = True
    except Exception:
        checks["ema_state_loads_strictly"] = False

    val_index = int(dataset["split_indices"]["val"][0])
    scale = residual_scale(dataset, "cpu")
    low_mean, low_std = low16_normalization(dataset, "cpu")
    clean = project_q2(dataset["mid_residual32_targets"][val_index : val_index + 1].float() / scale)
    low = (dataset["low16_targets"][val_index : val_index + 1].float() - low_mean) / low_std
    condition = dataset["conditions_32"][val_index : val_index + 1].float()
    timestep = torch.tensor([50], dtype=torch.long)
    with torch.inference_mode():
        prediction = project_q2(model(clean, timestep, low, condition).float())
    q2_max_abs = float(downsample_blocks(prediction, 2).abs().max())
    checks["forward_shape"] = tuple(prediction.shape) == (1, 2, 32, 32, 32)
    checks["forward_finite"] = bool(torch.isfinite(prediction).all())
    checks["forward_projected_q2"] = q2_max_abs < 1e-5

    for name, passed in checks.items():
        if not passed:
            flags.append(name)
    status = "SMOKE_AUDIT_PASS_READY_FOR_FORMAL_INPUT_INTEGRATION" if not flags else "SMOKE_AUDIT_FAIL"
    output = {
        "status": status,
        "flags": flags,
        "checks": checks,
        "run_name": args.run_name,
        "run_contract": repo_path(contract_path),
        "run_contract_sha256": sha256_file(contract_path),
        "checkpoint": repo_path(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "dataset": repo_path(args.dataset),
        "dataset_sha256": sha256_file(args.dataset),
        "q2_forward_max_abs": q2_max_abs,
        "test_used": False,
        "quality_claim_authorized": False,
        "formal_training_authorized": False,
        "next_step": "integrate_frozen_step19b_oof_and_two_seed_validation_low16",
    }
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.audit_dir / "audit_summary.json", output)
    (args.audit_dir / "AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s q2_max_abs=%.3e" % (status, flags, q2_max_abs), flush=True)
    if flags:
        raise SystemExit(2)


def load_json_list(path: Path) -> List[Dict[str, Any]]:
    import json

    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise RuntimeError("Expected JSON array of objects: %s" % path)
    return value


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit a Step19C Mid32 smoke run.")
    result.add_argument("--run-name", default="step19c_mid32_q2_smoke")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "outputs")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--dataset-audit", type=Path, default=STEP_ROOT / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--audit-dir", type=Path, default=STEP_ROOT / "audit/mid32_smoke")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
