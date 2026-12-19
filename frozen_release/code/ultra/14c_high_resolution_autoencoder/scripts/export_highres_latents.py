#!/usr/bin/env python
"""Export deterministic Step14C mu latents after the ablation gate passes."""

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
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_highres_autoencoder import Dataset3D, HighResAutoencoder, load_cases  # noqa: E402


def torch_load_compatible(path: Path, map_location: torch.device | str) -> Any:
    import pathlib

    original_posix, original_windows = pathlib.PosixPath, pathlib.WindowsPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)
    finally:
        pathlib.PosixPath, pathlib.WindowsPath = original_posix, original_windows


def sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, torch.Tensor):
        return sanitize(value.detach().cpu().tolist())
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_gate(args: argparse.Namespace, checkpoint: Path) -> dict[str, Any]:
    if args.allow_failed_gate:
        return {"overall_pass": "override"}
    if args.gate_summary is None or not args.gate_summary.exists():
        raise RuntimeError("A passing ablation summary is required. Provide --gate-summary or use --allow-failed-gate explicitly.")
    payload = json.loads(args.gate_summary.read_text(encoding="utf-8"))
    gate = payload.get("gate", {})
    if gate.get("overall_pass") is not True:
        raise RuntimeError("Ablation gate is not PASS; do not export latents for diffusion.")
    return gate


def export(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    checkpoint = torch_load_compatible(args.checkpoint, device)
    model_config = checkpoint.get("model_config", {})
    required = {"input_shape", "base_channels", "latent_channels", "spatial_downsample"}
    missing = sorted(required - set(model_config))
    if missing:
        raise RuntimeError(f"Checkpoint lacks model_config fields: {missing}")
    if int(model_config["spatial_downsample"]) not in (2, 4) and not args.allow_non_highres:
        raise RuntimeError("This exporter is intentionally limited to spatial_downsample=2 or 4 high-resolution models.")
    gate = check_gate(args, args.checkpoint)
    input_shape = tuple(int(value) for value in model_config["input_shape"])
    model = HighResAutoencoder(input_shape, int(model_config["base_channels"]), int(model_config["latent_channels"]), int(model_config["spatial_downsample"])).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    config = checkpoint.get("config", {})
    low, high = float(config.get("percentile_low", args.percentile_low)), float(config.get("percentile_high", args.percentile_high))

    cases = load_cases(args.data_root, args.metadata, args.split_manifest)
    split_counts = {split: sum(case.split == split for case in cases) for split in ("train", "val", "test")}
    if split_counts != {"train": 56, "val": 10, "test": 16} and not args.allow_nonstandard_split:
        raise RuntimeError(f"The fixed autoencoder ablation requires Step18 split counts {{'train': 56, 'val': 10, 'test': 16}}; got {split_counts}.")
    requested_splits = {value.strip() for value in args.splits.split(",") if value.strip()}
    selected = [case for case in cases if case.split in requested_splits]
    if not selected:
        raise RuntimeError(f"No cases found for splits={sorted(requested_splits)}")
    dataset = Dataset3D(selected, input_shape, low, high)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    chunks: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []
    offset = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            image = batch["image"].to(device, dtype=torch.float32, non_blocking=True)
            mu, _ = model.encode(image)
            chunks.append(mu.cpu().contiguous())
            for local_index, subject_id in enumerate(batch["subject_id"]):
                case = selected[offset + local_index]
                metadata.append({
                    "index": len(metadata),
                    "subject_id": str(subject_id),
                    "dataset": case.dataset,
                    "split": case.split,
                    "image_path": str(case.image_path).replace("\\", "/"),
                    "mask_path": str(case.mask_path).replace("\\", "/") if case.mask_path else "",
                    "latent_source": "mu",
                })
            offset += image.shape[0]
            print(f"[latent] batch={batch_index} cases={offset}/{len(selected)}", flush=True)

    latents = torch.cat(chunks, dim=0).contiguous()
    train_indices = [row["index"] for row in metadata if row["split"] == "train"]
    if not train_indices:
        raise RuntimeError("Training split is required to calculate latent normalization statistics.")
    train_latents = latents[train_indices]
    reduce_dims = (0, 2, 3, 4)
    train_mean = train_latents.mean(dim=reduce_dims)
    train_std = train_latents.std(dim=reduce_dims, unbiased=False).clamp_min(1e-6)
    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Output exists: {output_dir}. Use --overwrite or another --output-dir.")
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "latents": latents,
        "metadata": metadata,
        "latent_source": "mu",
        "latent_contract": {
            "input_shape": list(input_shape),
            "latent_shape": list(latents.shape[1:]),
            "spatial_downsample": int(model_config["spatial_downsample"]),
            "latent_channels": int(model_config["latent_channels"]),
        },
        "normalization": {
            "fit_split": "train",
            "channel_mean": train_mean,
            "channel_std": train_std,
            "note": "Statistics are computed from train subjects only; downstream diffusion must use this contract and retrain from scratch.",
        },
        "autoencoder": {
            "checkpoint": str(args.checkpoint).replace("\\", "/"),
            "epoch": checkpoint.get("epoch"),
            "model_config": model_config,
        },
        "ablation_gate": gate,
        "source_config": vars(args),
    }
    torch.save(payload, output_dir / "reencoded_latents.pt")
    write_csv(output_dir / "reencoded_latent_metadata.csv", metadata)
    write_json(output_dir / "reencoded_latent_summary.json", {
        "num_cases": int(latents.shape[0]),
        "splits": sorted(requested_splits),
        "latent_shape": list(latents.shape[1:]),
        "latent_source": "mu",
        "checkpoint": args.checkpoint,
        "output_dir": output_dir,
        "train_channel_mean": train_mean,
        "train_channel_std": train_std,
        "global_mean": float(latents.mean()),
        "global_std": float(latents.std()),
        "min": float(latents.min()),
        "max": float(latents.max()),
        "warning": f"This {int(model_config['latent_channels'])}x{int(input_shape[0] // int(model_config['spatial_downsample']))}^3 latent contract is incompatible with old diffusion checkpoints that use a different latent shape; diffusion must be retrained from scratch.",
    })
    print(f"[done] exported latents shape={tuple(latents.shape)} to {output_dir}", flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Export Step14C high-resolution mu latents after a passing gate.")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--gate-summary", type=Path, required=True)
    result.add_argument("--split-manifest", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument("--metadata", type=Path, default=REPO_ROOT / "data-new/BONBID_HIE/metadata.csv")
    result.add_argument("--splits", default="train,val,test")
    result.add_argument("--batch-size", type=int, default=1)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--percentile-low", type=float, default=1.0)
    result.add_argument("--percentile-high", type=float, default=99.0)
    result.add_argument("--allow-non-highres", action="store_true")
    result.add_argument("--allow-failed-gate", action="store_true")
    result.add_argument("--overwrite", action="store_true")
    result.add_argument("--allow-nonstandard-split", action="store_true")
    return result


if __name__ == "__main__":
    export(parser().parse_args())
