#!/usr/bin/env python3
"""Independent audit of the Step19C train/validation-only three-scale payload."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch

from three_scale_common import (
    EXPECTED_SHAPES,
    EXPECTED_SOURCE_DATASET_SHA256,
    SCHEMA_VERSION,
    STEP19B_ROOT,
    STEP_ROOT,
    channel_rms,
    condition16_from_condition64,
    condition32_from_condition64,
    load_json,
    repo_path,
    three_scale_contract,
    validate_source,
)

from common import downsample_blocks, sha256_file, torch_load_compatible, upsample_blocks, write_csv, write_json  # noqa: E402


def close(left: torch.Tensor, right: torch.Tensor, tolerance: float = 1e-6) -> bool:
    return bool(torch.allclose(left.float(), right.float(), atol=tolerance, rtol=tolerance))


def gradient_energy(value: torch.Tensor) -> torch.Tensor:
    values = [value.float().diff(dim=axis).abs().mean(dim=(1, 2, 3, 4)) for axis in (2, 3, 4)]
    return torch.stack(values).mean(dim=0)


def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError("Audit output is non-empty; use a new directory or --overwrite.")
    source = validate_source(args.source_dataset, args.scale_audit, args.scale_visual_gate)
    build_summary = load_json(args.build_summary)
    if build_summary.get("status") != "BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT":
        raise RuntimeError("Step19C build summary status changed.")
    if build_summary.get("output_sha256") != sha256_file(args.dataset):
        raise RuntimeError("Step19C payload differs from the build receipt.")
    payload = torch_load_compatible(args.dataset, "cpu")
    flags: List[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        flags.append("schema_version")
    if payload.get("three_scale_contract") != three_scale_contract():
        flags.append("three_scale_contract")
    if payload.get("metadata") != source.get("metadata"):
        flags.append("metadata_changed")
    if payload.get("split_indices") != source.get("split_indices"):
        flags.append("split_indices_changed")
    if payload.get("oof_fold_assignment") != source.get("oof_fold_assignment"):
        flags.append("oof_fold_assignment_changed")
    if payload.get("condition_channel_names") != source.get("condition_channel_names"):
        flags.append("condition_channel_names_changed")
    for name, shape in EXPECTED_SHAPES.items():
        value = payload.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            flags.append("%s_shape" % name)
        elif not torch.isfinite(value).all():
            flags.append("%s_nonfinite" % name)
    if flags:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "audit_summary.json", {"status": "FAIL", "flags": flags})
        raise RuntimeError("Step19C basic audit failed: %r" % flags)

    low16 = payload["low16_targets"].float()
    mid32 = payload["mid_residual32_targets"].float()
    low32 = payload["low32_targets"].float()
    high64 = payload["high_residual64_targets"].float()
    condition16 = payload["conditions_16"].float()
    condition32 = payload["conditions_32"].float()
    condition64 = payload["conditions_64"].float()
    source_parent = upsample_blocks(source["low_targets"].float(), 4) + source["residual_targets"].float()
    derived_low32 = downsample_blocks(source_parent, 2)
    derived_mid32 = derived_low32 - upsample_blocks(source["low_targets"].float(), 2)
    derived_high64 = source_parent - upsample_blocks(derived_low32, 2)
    checks: Dict[str, bool] = {
        "source_dataset_hash_frozen": sha256_file(args.source_dataset) == EXPECTED_SOURCE_DATASET_SHA256,
        "low16_identical_to_step19b": torch.equal(low16, source["low_targets"].float()),
        "low32_independently_recomputed": close(low32, derived_low32),
        "mid32_independently_recomputed": close(mid32, derived_mid32),
        "high64_independently_recomputed": close(high64, derived_high64),
        "condition64_identical_to_step19b": torch.equal(condition64, source["conditions_64"].float()),
        "condition32_semantics_recomputed": torch.equal(condition32, condition32_from_condition64(condition64)),
        "condition16_semantics_recomputed": close(condition16, condition16_from_condition64(condition64)),
        "condition16_identical_to_step19b": close(condition16, source["conditions_16"].float()),
    }
    mid_q_error = float(downsample_blocks(mid32, 2).abs().max())
    high_q_error = float(downsample_blocks(high64, 2).abs().max())
    reconstructed = upsample_blocks(upsample_blocks(low16, 2) + mid32, 2) + high64
    reconstruction_error = float((reconstructed - source_parent).abs().max())
    low32_identity_error = float((low32 - (upsample_blocks(low16, 2) + mid32)).abs().max())
    checks.update({
        "mid_residual_in_Q2": mid_q_error < 1e-5,
        "high_residual_in_Q2": high_q_error < 1e-5,
        "low32_identity_exact": low32_identity_error < 1e-5,
        "three_scale_reconstruction_exact": reconstruction_error < 1e-5,
    })
    isolation = payload.get("test_isolation") or {}
    checks.update({
        "test_physically_excluded": isolation.get("test_physically_excluded_from_payload") is True,
        "only_train_validation_splits": isolation.get("payload_splits") == ["train", "val"],
        "test_not_opened_by_step19c_builder": isolation.get("step19b_final_test_payload_opened") is False and isolation.get("step19b_final_test_evaluation_opened") is False,
        "test_forbidden_for_model_selection": isolation.get("test_permanently_forbidden_for_step19c_model_selection") is True,
        "new_holdout_required_for_future_claim": isolation.get("future_claim_requires_new_external_or_prospectively_locked_holdout") is True,
    })
    provenance = payload.get("source_provenance") or {}
    checks["design_bound_to_pre_test_train_only_evidence"] = (
        provenance.get("step19b_dataset_sha256") == EXPECTED_SOURCE_DATASET_SHA256
        and provenance.get("step19b_final_test_metrics_used_for_thresholds_or_selection") is False
    )

    train_indices = [int(value) for value in payload["split_indices"]["train"]]
    normalization = payload.get("normalization") or {}
    expected_mid_rms = channel_rms(mid32[train_indices])
    expected_high_rms = channel_rms(high64[train_indices])
    observed_mid_rms = torch.as_tensor((normalization.get("mid_residual32") or {}).get("channel_rms_scale"), dtype=torch.float32)
    observed_high_rms = torch.as_tensor((normalization.get("high_residual64") or {}).get("channel_rms_scale"), dtype=torch.float32)
    low32_train = low32[train_indices]
    observed_low32 = normalization.get("low32") or {}
    checks.update({
        "mid_normalization_train_only_scale_only": (normalization.get("mid_residual32") or {}).get("fit_split") == "train" and (normalization.get("mid_residual32") or {}).get("centering") is False and close(observed_mid_rms, expected_mid_rms),
        "high_normalization_train_only_scale_only": (normalization.get("high_residual64") or {}).get("fit_split") == "train" and (normalization.get("high_residual64") or {}).get("centering") is False and close(observed_high_rms, expected_high_rms),
        "low32_normalization_train_only": observed_low32.get("fit_split") == "train" and close(torch.as_tensor(observed_low32.get("channel_mean")), low32_train.mean(dim=(0, 2, 3, 4))) and close(torch.as_tensor(observed_low32.get("channel_std")), low32_train.std(dim=(0, 2, 3, 4), unbiased=False)),
    })

    low16_parent = upsample_blocks(low16, 4)
    low32_parent = upsample_blocks(low32, 2)
    low16_mae = (low16_parent - source_parent).abs().mean(dim=(1, 2, 3, 4))
    low32_mae = (low32_parent - source_parent).abs().mean(dim=(1, 2, 3, 4))
    full_gradient = gradient_energy(source_parent)
    low16_gradient = gradient_energy(low16_parent)
    low32_gradient = gradient_energy(low32_parent)
    checks.update({
        "low32_mean_mae_better_than_low16": float(low32_mae.mean()) < float(low16_mae.mean()),
        "low32_median_mae_better_than_low16": float(low32_mae.median()) < float(low16_mae.median()),
        "low32_gradient_ratio_better_than_low16": float((low32_gradient / full_gradient.clamp_min(1e-8)).mean()) > float((low16_gradient / full_gradient.clamp_min(1e-8)).mean()),
    })
    rows: List[Dict[str, Any]] = []
    metadata = payload["metadata"]
    for index, row in enumerate(metadata):
        rows.append({
            "index": index, "subject_id": str(row["subject_id"]), "split": str(row["split"]),
            "low16_mae_to_full_normalized_latent": float(low16_mae[index]),
            "low32_mae_to_full_normalized_latent": float(low32_mae[index]),
            "low16_gradient_ratio_to_full": float(low16_gradient[index] / full_gradient[index].clamp_min(1e-8)),
            "low32_gradient_ratio_to_full": float(low32_gradient[index] / full_gradient[index].clamp_min(1e-8)),
        })
    flags = [name for name, passed in checks.items() if not passed]
    status = "NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE" if not flags else "NUMERIC_FAIL"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "three_scale_case_metrics.csv"
    write_csv(metrics_path, rows)
    summary_path = args.output_dir / "audit_summary.json"
    write_json(summary_path, {
        "status": status, "flags": flags, "checks": checks,
        "dataset": repo_path(args.dataset), "dataset_sha256": sha256_file(args.dataset),
        "source_dataset": repo_path(args.source_dataset), "source_dataset_sha256": sha256_file(args.source_dataset),
        "case_count": 66, "split_counts": {key: len(value) for key, value in payload["split_indices"].items()},
        "tensor_shapes": {name: list(payload[name].shape) for name in EXPECTED_SHAPES},
        "algebra": {"mid_q_max_abs": mid_q_error, "high_q_max_abs": high_q_error, "low32_identity_max_abs": low32_identity_error, "reconstruction_max_abs": reconstruction_error},
        "deterministic_quality_upper_bound": {
            "low16_mae_mean": float(low16_mae.mean()), "low32_mae_mean": float(low32_mae.mean()),
            "low16_mae_median": float(low16_mae.median()), "low32_mae_median": float(low32_mae.median()),
            "low16_gradient_ratio_mean": float((low16_gradient / full_gradient.clamp_min(1e-8)).mean()),
            "low32_gradient_ratio_mean": float((low32_gradient / full_gradient.clamp_min(1e-8)).mean()),
            "interpretation": "This is a deterministic train/validation representation upper bound, not generated-image quality.",
        },
        "metrics": repo_path(metrics_path), "metrics_sha256": sha256_file(metrics_path),
        "test_used": False, "step19b_final_test_used_for_selection": False,
        "next_step": "implement_and_run_mid32_residual_smoke_on_train_validation_only",
    })
    (args.output_dir / "AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[%s] flags=%s -> %s" % (status, flags, summary_path), flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit Step19C train/validation-only three-scale payload.")
    result.add_argument("--dataset", type=Path, default=STEP_ROOT / "dataset/step19c_three_scale_latents.pt")
    result.add_argument("--build-summary", type=Path, default=STEP_ROOT / "dataset/build_summary.json")
    result.add_argument("--source-dataset", type=Path, default=STEP19B_ROOT / "dataset/step19b_multiscale_latents.pt")
    result.add_argument("--scale-audit", type=Path, default=STEP19B_ROOT / "audit/decomposition_scale/scale_audit_summary.json")
    result.add_argument("--scale-visual-gate", type=Path, default=STEP19B_ROOT / "audit/decomposition_scale/SCALE_VISUAL_GATE.json")
    result.add_argument("--output-dir", type=Path, default=STEP_ROOT / "audit/dataset_contract")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
