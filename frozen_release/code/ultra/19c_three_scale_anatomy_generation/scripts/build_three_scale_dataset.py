#!/usr/bin/env python3
"""Build the physically test-excluded Step19C three-scale latent dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import torch

from three_scale_common import (
    EXPECTED_SCALE_AUDIT_SHA256,
    EXPECTED_SCALE_VISUAL_GATE_SHA256,
    EXPECTED_SOURCE_DATASET_SHA256,
    SCHEMA_VERSION,
    STEP19B_ROOT,
    STEP_ROOT,
    channel_rms,
    condition16_from_condition64,
    condition32_from_condition64,
    repo_path,
    three_scale_contract,
    validate_source,
)

from common import atomic_torch_save, downsample_blocks, sha256_file, upsample_blocks, write_json  # noqa: E402


def build(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError("Output directory is non-empty; use a new directory or --overwrite.")
    source = validate_source(args.source_dataset, args.scale_audit, args.scale_visual_gate)
    low16 = source["low_targets"].float().contiguous()
    source_residual64 = source["residual_targets"].float().contiguous()
    condition64 = source["conditions_64"].float().contiguous()
    if tuple(low16.shape) != (66, 2, 16, 16, 16) or tuple(source_residual64.shape) != (66, 2, 64, 64, 64):
        raise RuntimeError("Frozen Step19B tensor shapes changed.")
    parent64 = (upsample_blocks(low16.double(), 4) + source_residual64.double()).float()
    low32 = downsample_blocks(parent64, 2).contiguous()
    mid_residual32 = (low32 - upsample_blocks(low16, 2)).contiguous()
    high_residual64 = (parent64 - upsample_blocks(low32, 2)).contiguous()
    condition32 = condition32_from_condition64(condition64)
    condition16 = condition16_from_condition64(condition64)
    if not torch.allclose(condition16, source["conditions_16"].float(), atol=1e-6, rtol=1e-6):
        raise RuntimeError("Condition32 derivation cannot be trusted because the derived condition16 changed.")
    mid_q_error = float(downsample_blocks(mid_residual32, 2).abs().max())
    high_q_error = float(downsample_blocks(high_residual64, 2).abs().max())
    reconstructed = upsample_blocks(upsample_blocks(low16, 2) + mid_residual32, 2) + high_residual64
    reconstruction_error = float((reconstructed - parent64).abs().max())
    if max(mid_q_error, high_q_error, reconstruction_error) >= 1e-5:
        raise RuntimeError("Three-scale algebra failed: mid_q=%g high_q=%g reconstruction=%g" % (mid_q_error, high_q_error, reconstruction_error))
    tensors = [low16, mid_residual32, low32, high_residual64, condition16, condition32, condition64]
    if not all(bool(torch.isfinite(value).all()) for value in tensors):
        raise RuntimeError("Three-scale payload contains NaN/Inf.")
    train_indices = [int(value) for value in source["split_indices"]["train"]]
    normalization: Dict[str, Any] = {
        "parent": source["normalization"]["parent"],
        "low16": source["normalization"]["low"],
        "mid_residual32": {
            "fit_split": "train", "centering": False,
            "channel_rms_scale": channel_rms(mid_residual32[train_indices]),
            "reason": "scale-only normalization preserves D2(residual)=0",
        },
        "low32": {
            "fit_split": "train",
            "channel_mean": low32[train_indices].mean(dim=(0, 2, 3, 4)),
            "channel_std": low32[train_indices].std(dim=(0, 2, 3, 4), unbiased=False).clamp_min(1e-6),
        },
        "high_residual64": {
            "fit_split": "train", "centering": False,
            "channel_rms_scale": channel_rms(high_residual64[train_indices]),
            "reason": "scale-only normalization preserves D2(residual)=0",
        },
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "low16_targets": low16,
        "mid_residual32_targets": mid_residual32,
        "low32_targets": low32,
        "high_residual64_targets": high_residual64,
        "conditions_16": condition16,
        "conditions_32": condition32,
        "conditions_64": condition64,
        "condition_channel_names": source["condition_channel_names"],
        "metadata": source["metadata"],
        "split_indices": source["split_indices"],
        "oof_fold_assignment": source["oof_fold_assignment"],
        "normalization": normalization,
        "three_scale_contract": three_scale_contract(),
        "source_provenance": {
            "step19b_dataset": repo_path(args.source_dataset),
            "step19b_dataset_sha256": EXPECTED_SOURCE_DATASET_SHA256,
            "pre_test_scale_audit": repo_path(args.scale_audit),
            "pre_test_scale_audit_sha256": EXPECTED_SCALE_AUDIT_SHA256,
            "pre_test_scale_visual_gate": repo_path(args.scale_visual_gate),
            "pre_test_scale_visual_gate_sha256": EXPECTED_SCALE_VISUAL_GATE_SHA256,
            "design_basis": "pre-test train-only low32 deterministic advantage documented before Step19B generation",
            "step19b_final_test_metrics_used_for_thresholds_or_selection": False,
        },
        "test_isolation": {
            **source["test_isolation"],
            "step19b_final_test_payload_opened": False,
            "step19b_final_test_evaluation_opened": False,
            "test_permanently_forbidden_for_step19c_model_selection": True,
            "future_claim_requires_new_external_or_prospectively_locked_holdout": True,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "step19c_three_scale_latents.pt"
    atomic_torch_save(payload, output_path)
    summary = {
        "status": "BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT",
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_path": repo_path(output_path), "output_sha256": sha256_file(output_path),
        "source_dataset_sha256": EXPECTED_SOURCE_DATASET_SHA256,
        "case_count": 66, "split_counts": {key: len(value) for key, value in source["split_indices"].items()},
        "tensor_shapes": {key: list(payload[key].shape) for key in (
            "low16_targets", "mid_residual32_targets", "low32_targets", "high_residual64_targets",
            "conditions_16", "conditions_32", "conditions_64",
        )},
        "algebra": {"mid_q_max_abs": mid_q_error, "high_q_max_abs": high_q_error, "reconstruction_max_abs": reconstruction_error},
        "normalization": normalization,
        "three_scale_contract": payload["three_scale_contract"],
        "test_physically_excluded": True,
        "test_result_used_for_design_or_selection": False,
        "next_step": "independent_three_scale_dataset_audit",
    }
    write_json(args.output_dir / "build_summary.json", summary)
    (args.output_dir / "BUILD_STATUS.txt").write_text(summary["status"] + "\n", encoding="utf-8")
    print("[done] Step19C three-scale payload -> %s" % output_path, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Build Step19C train/validation-only three-scale payload.")
    result.add_argument("--source-dataset", type=Path, default=STEP19B_ROOT / "dataset/step19b_multiscale_latents.pt")
    result.add_argument("--scale-audit", type=Path, default=STEP19B_ROOT / "audit/decomposition_scale/scale_audit_summary.json")
    result.add_argument("--scale-visual-gate", type=Path, default=STEP19B_ROOT / "audit/decomposition_scale/SCALE_VISUAL_GATE.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "dataset")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    build(parser().parse_args())
