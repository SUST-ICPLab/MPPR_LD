#!/usr/bin/env python3
"""Frozen contracts shared by Stage 1 train-only cross-fitting tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from common import sha256_file


CROSSFIT_STAGE = "step16c_stage1_low16_crossfit_v1"
CROSSFIT_FOLDS = 5
CROSSFIT_FOLD_COUNTS = [11, 11, 11, 11, 12]
CROSSFIT_TARGET_UPDATES = 3290
CROSSFIT_TRAINING_SEEDS = [20260740, 20260741, 20260742, 20260743, 20260744]
CROSSFIT_SAMPLING_SEEDS = [20260801, 20260802, 20260803, 20260804, 20260805]


def load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("Expected JSON object: %s" % path)
    return value


def verify_promotion(
    promotion_path: Path,
    gate_a_path: Path,
    gate_b_path: Path,
    phase_hashes: Dict[str, Any],
) -> Dict[str, Any]:
    promotion = load_json(promotion_path)
    required = {
        "gate": "step16c_stage1_low16_two_seed_promotion",
        "status": "PASS",
        "test_used": False,
        "next_authorized_stage": "five_fold_train_only_stage1_cross_fitting_for_oof_low",
        "stage2_authorized": False,
        "test_access_authorized": False,
    }
    if any(promotion.get(key) != expected for key, expected in required.items()):
        raise RuntimeError("Stage 1 two-seed promotion is incomplete or over-authorized.")
    gates = [load_json(gate_a_path), load_json(gate_b_path)]
    for gate, path, hash_key in zip(gates, (gate_a_path, gate_b_path), ("gate_a_sha256", "gate_b_sha256")):
        if gate.get("gate") != "step16c_stage1_low16_visual" or gate.get("status") != "PASS":
            raise RuntimeError("Cross-fitting requires two immutable Stage 1 PASS gates: %s" % path)
        if gate.get("manual_decision") is not True or gate.get("test_used") is not False:
            raise RuntimeError("Stage 1 gate lacks manual PASS or test isolation: %s" % path)
        if gate.get("phase_a_hashes") != phase_hashes:
            raise RuntimeError("Stage 1 gate Phase-A hashes changed: %s" % path)
        if promotion.get(hash_key) != sha256_file(path):
            raise RuntimeError("Promotion does not bind the current gate bytes: %s" % path)
    seeds = [int(gate["training_seed"]) for gate in gates]
    checkpoints = [str(gate["checkpoint_sha256"]) for gate in gates]
    if len(set(seeds)) != 2 or len(set(checkpoints)) != 2:
        raise RuntimeError("Promotion does not contain two independent training runs.")
    if promotion.get("training_seeds") != seeds or promotion.get("checkpoint_sha256") != checkpoints:
        raise RuntimeError("Promotion seed/checkpoint identities differ from the bound gates.")
    if promotion.get("phase_a_hashes") != phase_hashes:
        raise RuntimeError("Promotion Phase-A hashes changed.")
    return promotion


def fold_indices(payload: Dict[str, Any], fold: int) -> Tuple[List[int], List[int]]:
    if fold not in range(CROSSFIT_FOLDS):
        raise ValueError("fold must be within [0,4].")
    metadata = payload["metadata"]
    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    assignment = {str(key): int(value) for key, value in payload["oof_fold_assignment"].items()}
    expected_ids = {str(metadata[index]["subject_id"]) for index in train_indices}
    if set(assignment) != expected_ids:
        raise RuntimeError("OOF assignment must cover exactly the 56 training subjects.")
    counts = [sum(value == current for value in assignment.values()) for current in range(CROSSFIT_FOLDS)]
    if counts != CROSSFIT_FOLD_COUNTS:
        raise RuntimeError("OOF fold counts changed: %r" % counts)
    for index in train_indices:
        subject = str(metadata[index]["subject_id"])
        if int(metadata[index]["oof_fold"]) != assignment[subject]:
            raise RuntimeError("Metadata and OOF assignment disagree for subject %s." % subject)
    heldout = [index for index in train_indices if assignment[str(metadata[index]["subject_id"])] == fold]
    fit = [index for index in train_indices if index not in set(heldout)]
    if len(heldout) != CROSSFIT_FOLD_COUNTS[fold] or len(fit) + len(heldout) != 56:
        raise RuntimeError("Invalid cross-fit partition for fold %d." % fold)
    return fit, heldout


def fold_normalization(low: torch.Tensor, fit_indices: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    selected = low[fit_indices].float()
    mean = selected.mean(dim=(0, 2, 3, 4)).view(1, 2, 1, 1, 1)
    std = selected.std(dim=(0, 2, 3, 4), unbiased=False).clamp_min(1e-6).view(1, 2, 1, 1, 1)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise RuntimeError("Fold-only normalization is invalid.")
    return mean, std


def subject_ids(metadata: List[Dict[str, Any]], indices: List[int]) -> List[str]:
    return [str(metadata[index]["subject_id"]) for index in indices]
