#!/usr/bin/env python
"""Independent gate for a built Step16B conditioned dataset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from common import (
    CONDITION_CHANNEL_NAMES,
    EXPECTED_LATENT_SHAPE,
    normalization_from_payload,
    torch_load_compatible,
    validate_metadata,
    write_json,
)


REPO_ROOT = Path(__file__).resolve().parents[4]


def audit(args: argparse.Namespace) -> None:
    payload = torch_load_compatible(args.dataset, "cpu")
    latents = payload.get("latents")
    conditions = payload.get("conditions")
    if conditions is None:
        conditions = payload.get("anatomy_conditions")
    metadata = payload.get("metadata") or []
    flags: list[str] = []
    if not isinstance(latents, torch.Tensor) or tuple(latents.shape) != (82, *EXPECTED_LATENT_SHAPE):
        flags.append(f"latent_shape:{getattr(latents, 'shape', None)}")
    if not isinstance(conditions, torch.Tensor) or tuple(conditions.shape) != (82, 2, 64, 64, 64):
        flags.append(f"condition_shape:{getattr(conditions, 'shape', None)}")
    indices = {}
    try:
        indices = validate_metadata(metadata)
    except RuntimeError as exc:
        flags.append(f"metadata:{exc}")
    if isinstance(latents, torch.Tensor) and not torch.isfinite(latents).all():
        flags.append("latent_nonfinite")
    if isinstance(conditions, torch.Tensor):
        if not torch.isfinite(conditions).all():
            flags.append("condition_nonfinite")
        if float(conditions.min()) < 0 or float(conditions.max()) > 1:
            flags.append("condition_outside_0_1")
        if not torch.all((conditions == 0) | (conditions == 1)):
            flags.append("condition_not_binary")
    if payload.get("condition_channel_names") != CONDITION_CHANNEL_NAMES:
        flags.append(f"condition_channel_names:{payload.get('condition_channel_names')}")
    stored_indices = payload.get("split_indices")
    if indices and stored_indices != indices:
        flags.append("stored_split_indices_mismatch")
    contract = payload.get("condition_contract") or {}
    required_contract = {
        "source_shape": [128, 128, 128],
        "target_shape": [64, 64, 64],
        "lesion_resampling": "max_pool3d_factor_2_binary",
        "foreground_resampling": "avg_pool3d_factor_2_threshold_0.25",
        "foreground_source": "autoencoder_robust_normalized_image_gt_minus_0.95",
    }
    for key, expected in required_contract.items():
        if contract.get(key) != expected:
            flags.append(f"condition_contract_{key}:{contract.get(key)}")
    if indices and isinstance(latents, torch.Tensor):
        try:
            normalization_from_payload(payload, latents.float(), indices["train"])
        except RuntimeError as exc:
            flags.append(f"normalization:{exc}")
    lost_lesions = []
    if args.condition_audit.exists():
        with args.condition_audit.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if str(row.get("small_lesion_preserved", "")).lower() not in {"true", "1"}:
                    lost_lesions.append(str(row.get("subject_id", "")))
        if lost_lesions:
            flags.append(f"lost_lesions:{lost_lesions}")
    else:
        flags.append(f"missing_condition_audit:{args.condition_audit}")
    status = "PASS" if not flags else "FAIL"
    summary = {
        "status": status,
        "dataset": args.dataset,
        "latent_shape": list(latents.shape) if isinstance(latents, torch.Tensor) else None,
        "condition_shape": list(conditions.shape) if isinstance(conditions, torch.Tensor) else None,
        "split_counts": {split: len(values) for split, values in indices.items()},
        "metadata_count": len(metadata),
        "unique_subject_count": len({str(row.get('subject_id', '')) for row in metadata}),
        "lost_lesion_cases": lost_lesions,
        "flags": flags,
        "test_isolation_required": True,
    }
    write_json(args.output_dir / "dataset_audit_summary.json", summary)
    lines = [
        "# Step16B Conditioned Dataset Audit",
        "",
        f"- Status: **{status}**",
        f"- Latents: `{summary['latent_shape']}`",
        f"- Conditions: `{summary['condition_shape']}`",
        f"- Split counts: `{summary['split_counts']}`",
        f"- Unique subjects: `{summary['unique_subject_count']}`",
        f"- Lost lesion cases: `{lost_lesions}`",
        f"- Flags: `{flags}`",
        "",
        "Training is allowed only after this gate is PASS. Test subjects must remain excluded from training and checkpoint selection.",
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dataset_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.output_dir / "AUDIT_PASS.txt").write_text(status + "\n", encoding="utf-8")
    print(f"[done] Step16B dataset audit: {status}", flush=True)
    if flags:
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit Step16B fixed-split conditioned dataset.")
    result.add_argument("--dataset", type=Path, default=REPO_ROOT / "code/ultra/16b_64_latent_diffusion/conditioned_dataset/step16b_conditioned_latents.pt")
    result.add_argument("--condition-audit", type=Path, default=REPO_ROOT / "code/ultra/16b_64_latent_diffusion/conditioned_dataset/condition_audit.csv")
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/16b_64_latent_diffusion/audit/conditioned_dataset")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
