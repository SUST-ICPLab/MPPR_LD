#!/usr/bin/env python3
"""Frozen train-only cross-fit contracts for generated-low32 OOF conditioning."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from mid32_formal_inputs import verify_formal_inputs
from three_scale_common import STEP19B_SCRIPTS, STEP_ROOT, load_json

if str(STEP19B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STEP19B_SCRIPTS))

from common import sha256_file, torch_load_compatible  # noqa: E402
from crossfit_common import CROSSFIT_FOLD_COUNTS, CROSSFIT_FOLDS, fold_indices, subject_ids  # noqa: E402


MID32_CROSSFIT_STAGE = "step19c_mid32_q2_crossfit_v1"
MID32_CROSSFIT_TARGET_UPDATES = 4620
MID32_CROSSFIT_TRAINING_SEEDS = (20260750, 20260751, 20260752, 20260753, 20260754)
MID32_CROSSFIT_SAMPLING_SEEDS = (20261001, 20261002, 20261003, 20261004, 20261005)


def fit_normalization(payload: Dict[str, Any], fit_indices: List[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    low = payload["low16_targets"][fit_indices].float()
    residual = payload["mid_residual32_targets"][fit_indices].float()
    mean = low.mean(dim=(0, 2, 3, 4)).view(1, 2, 1, 1, 1)
    std = low.std(dim=(0, 2, 3, 4), unbiased=False).clamp_min(1e-6).view(1, 2, 1, 1, 1)
    scale = residual.square().mean(dim=(0, 2, 3, 4)).sqrt().clamp_min(1e-6).view(1, 2, 1, 1, 1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not torch.isfinite(scale).all():
        raise RuntimeError("Mid32 fold-only normalization is invalid.")
    return mean, std, scale


def verify_crossfit_basis(
    dataset: Path,
    build_summary: Path,
    dataset_audit: Path,
    smoke_audit: Path,
    formal_input_audit: Path,
    visual_fail_gate: Path,
) -> Dict[str, Any]:
    verified = verify_formal_inputs(dataset, build_summary, dataset_audit, smoke_audit)
    input_audit = load_json(formal_input_audit)
    if input_audit.get("status") != "FORMAL_INPUT_PASS_READY_FOR_MID32_TRAINING" or input_audit.get("flags") != [] or input_audit.get("test_used") is not False:
        raise RuntimeError("Mid32 cross-fit requires the formal input PASS.")
    gate = load_json(visual_fail_gate)
    required_gate = {
        "gate": "step19c_mid32_visual", "status": "FAIL", "manual_decision": True,
        "training_seed": 20260734, "test_used": False,
        "next_authorized_stage": "investigate_mid32_visual_failure",
    }
    if any(gate.get(key) != value for key, value in required_gate.items()):
        raise RuntimeError("Cross-fit investigation requires the frozen Mid32 visual FAIL.")
    full_runs = []
    expected_best = {20260734: 340, 20260735: 310}
    expected_updates = {20260734: 4760, 20260735: 4340}
    for seed in (20260734, 20260735):
        run = STEP_ROOT / ("outputs/step19c_mid32_q2_bc40_seed%d" % seed)
        summary_path = run / "training_summary.json"
        checkpoint_path = run / "checkpoints/best.pt"
        summary = load_json(summary_path)
        checkpoint = torch_load_compatible(checkpoint_path, "cpu")
        contract = checkpoint.get("run_contract") or {}
        if summary.get("status") != "TRAINING_COMPLETE_REQUIRES_MID32_GENERATION_GATES" or summary.get("test_used") is not False:
            raise RuntimeError("Full Mid32 seed %d is incomplete." % seed)
        if int(summary.get("best_epoch", -1)) != expected_best[seed] or summary.get("best_checkpoint_sha256") != sha256_file(checkpoint_path):
            raise RuntimeError("Full Mid32 seed %d best checkpoint identity changed." % seed)
        if int(contract.get("training", {}).get("optimizer_steps_per_epoch", -1)) * expected_best[seed] != expected_updates[seed]:
            raise RuntimeError("Cross-fit budget derivation changed for seed %d." % seed)
        if contract.get("input_hashes") != verified["hashes"] or contract.get("test_used") is not False:
            raise RuntimeError("Full Mid32 seed %d evidence/test contract changed." % seed)
        full_runs.append({"seed": seed, "best_epoch": expected_best[seed], "best_optimizer_updates": expected_updates[seed], "summary_sha256": sha256_file(summary_path), "checkpoint_sha256": sha256_file(checkpoint_path)})
    return {
        **verified,
        "basis_hashes": {
            "formal_input_audit_sha256": sha256_file(formal_input_audit),
            "visual_fail_gate_sha256": sha256_file(visual_fail_gate),
            "full_runs": full_runs,
        },
        "budget_derivation": "median(4760,4340)=4550; rounded to 4620, nearest common complete-epoch budget divisible by 12 and 11",
    }
