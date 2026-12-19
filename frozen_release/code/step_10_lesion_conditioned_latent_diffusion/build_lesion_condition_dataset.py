#!/usr/bin/env python
"""Build lesion-mask conditions aligned with a frozen VAE latent dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

STEP8_DIR = Path(__file__).resolve().parents[1] / "step_8_3d_vae"
STEP9_DIR = Path(__file__).resolve().parents[1] / "step_9_latent_diffusion"
sys.path.insert(0, str(STEP8_DIR))
sys.path.insert(0, str(STEP9_DIR))

from train_3d_vae import center_crop_or_pad, read_nifti, resolve_path  # noqa: E402
from train_unconditional_latent_diffusion import torch_load_compatible  # noqa: E402


def json_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_metadata(data_root: Path) -> dict[tuple[str, str], dict[str, str]]:
    rows: dict[tuple[str, str], dict[str, str]] = {}
    for dataset_dir in ["BONBID_HIE", "dHCP", "FeTA"]:
        dataset_root = data_root / dataset_dir
        metadata_path = dataset_root / "metadata.csv"
        if not metadata_path.exists():
            continue
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                dataset = (row.get("dataset") or dataset_dir).strip()
                subject_id = (row.get("subject_id") or "").strip()
                if dataset and subject_id:
                    rows[(dataset, subject_id)] = {**row, "dataset_root": str(dataset_root)}
    return rows


def downsample_mask(mask: np.ndarray, target_shape: tuple[int, int, int]) -> torch.Tensor:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    pooled = F.interpolate(tensor, size=target_shape, mode="trilinear", align_corners=False)
    return pooled[0].clamp(0.0, 1.0)


def build_dataset(args: argparse.Namespace) -> None:
    latent_payload = torch_load_compatible(args.latent_path, map_location="cpu")
    latents = latent_payload["latents"].float()
    latent_rows = latent_payload.get("metadata") or []
    if len(latent_rows) != int(latents.shape[0]):
        raise RuntimeError(f"Latent metadata count {len(latent_rows)} does not match latent count {latents.shape[0]}.")

    latent_shape = tuple(int(x) for x in latents.shape[1:])
    latent_spatial_shape = latent_shape[1:]
    vae_config = latent_payload.get("vae_config", {})
    target_shape = tuple(int(x) for x in vae_config.get("target_shape", args.target_shape))
    metadata = load_metadata(args.data_root)

    condition_tensors = []
    condition_rows: list[dict[str, Any]] = []
    missing = []
    for row in latent_rows:
        dataset = str(row["dataset"])
        subject_id = str(row["subject_id"])
        meta = metadata.get((dataset, subject_id))
        if not meta or not meta.get("mask_path"):
            missing.append({"dataset": dataset, "subject_id": subject_id, "reason": "missing_mask_path"})
            continue
        dataset_root = Path(meta["dataset_root"])
        mask_path = resolve_path(meta["mask_path"], args.data_root, dataset_root)
        if not mask_path.exists():
            missing.append({"dataset": dataset, "subject_id": subject_id, "reason": f"mask_not_found:{mask_path}"})
            continue
        mask = read_nifti(mask_path).data
        mask = center_crop_or_pad((mask > 0).astype(np.float32), target_shape)
        condition = downsample_mask(mask, latent_spatial_shape)
        condition_tensors.append(condition)
        lesion_voxels = int(mask.sum())
        condition_rows.append(
            {
                "index": int(row["index"]),
                "dataset": dataset,
                "subject_id": subject_id,
                "mask_path": str(mask_path).replace("\\", "/"),
                "lesion_voxels_image": lesion_voxels,
                "lesion_fraction_image": float(mask.mean()),
                "lesion_fraction_condition": float(condition.mean()),
                "condition_nonzero_voxels": int((condition > args.condition_threshold).sum().item()),
            }
        )

    if missing:
        write_csv(args.output_dir / "missing_conditions.csv", missing)
        raise RuntimeError(f"Missing lesion masks for {len(missing)} latent cases. See missing_conditions.csv.")
    conditions = torch.stack(condition_tensors, dim=0).contiguous()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": latents,
            "lesion_conditions": conditions,
            "metadata": condition_rows,
            "latent_payload_metadata": latent_rows,
            "latent_path": args.latent_path,
            "vae_config": vae_config,
            "source_config": vars(args),
        },
        args.output_dir / "lesion_conditioned_latents.pt",
    )
    write_csv(args.output_dir / "lesion_condition_metadata.csv", condition_rows)
    write_json(
        args.output_dir / "lesion_condition_dataset_summary.json",
        {
            "num_cases": int(latents.shape[0]),
            "latent_shape": list(latent_shape),
            "condition_shape": list(conditions.shape[1:]),
            "latent_path": args.latent_path,
            "data_root": args.data_root,
            "target_shape": list(target_shape),
            "condition_mean": float(conditions.mean()),
            "condition_nonzero_fraction": float((conditions > args.condition_threshold).float().mean()),
            "lesion_fraction_image_mean": float(np.mean([r["lesion_fraction_image"] for r in condition_rows])),
        },
    )
    print(f"[done] lesion_conditioned_latents={tuple(latents.shape)} conditions={tuple(conditions.shape)} output={args.output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build lesion mask conditions aligned to a Step 9 latent dataset.")
    parser.add_argument("--latent-path", type=Path, default=Path("code/step_9_latent_diffusion/latent_dataset/latents.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data-new"))
    parser.add_argument("--output-dir", type=Path, default=Path("code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset"))
    parser.add_argument("--target-shape", type=int, nargs=3, default=(128, 128, 128))
    parser.add_argument("--condition-threshold", type=float, default=0.05)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    build_dataset(args)


if __name__ == "__main__":
    main()
