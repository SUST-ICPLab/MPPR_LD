#!/usr/bin/env python
"""Export Step 14B re-encoded latents for downstream diffusion.

This mirrors Step 9 latent dataset construction, but uses the upgraded Step 14B
autoencoder checkpoint. The output is the handoff artifact for Step 16.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[4]
STEP14B_DIR = REPO_ROOT / "code" / "ultra" / "14b_high_quality_autoencoder" / "scripts"
if str(STEP14B_DIR) not in sys.path:
    sys.path.insert(0, str(STEP14B_DIR))

from train_high_quality_autoencoder import (  # noqa: E402
    HQAutoencoderDataset,
    VAE3D,
    load_cases,
    parse_csv_set,
    parse_shape,
)


def torch_load_compatible(path: Path, map_location: torch.device | str) -> Any:
    import pathlib

    original_posix_path = pathlib.PosixPath
    original_windows_path = pathlib.WindowsPath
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
        pathlib.PosixPath = original_posix_path
        pathlib.WindowsPath = original_windows_path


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
    return value


def torch_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): torch_sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [torch_sanitize(v) for v in value]
    if isinstance(value, tuple):
        return tuple(torch_sanitize(v) for v in value)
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


def load_checkpoint_model(checkpoint_path: Path, device: torch.device, args: argparse.Namespace) -> tuple[VAE3D, dict[str, Any]]:
    checkpoint = torch_load_compatible(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config", {})
    config = checkpoint.get("config", {})
    target_shape = tuple(model_config.get("target_shape") or config.get("target_shape") or parse_shape(args.target_shape))
    base_channels = int(model_config.get("base_channels", config.get("base_channels", args.base_channels)))
    latent_channels = int(model_config.get("latent_channels", config.get("latent_channels", args.latent_channels)))
    model = VAE3D(target_shape, base_channels, latent_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, {
        "target_shape": target_shape,
        "base_channels": base_channels,
        "latent_channels": latent_channels,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "checkpoint_config": config,
    }


def build_latents(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, model_info = load_checkpoint_model(args.checkpoint, device, args)
    datasets = parse_csv_set(args.datasets) or set()
    splits = parse_csv_set(args.splits)
    cases = load_cases(args.data_root, datasets, splits)
    if args.limit_cases > 0:
        cases = cases[: args.limit_cases]
    if not cases:
        raise RuntimeError("No cases found for Step 14B latent export.")

    dataset = HQAutoencoderDataset(cases, tuple(model_info["target_shape"]), args.percentile_low, args.percentile_high)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    latents = []
    metadata_rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            image = batch["image"].to(device=device, dtype=torch.float32)
            mu, logvar = model.encode(image)
            if args.latent_source == "sample":
                latent = model.reparameterize(mu, logvar)
            elif args.latent_source == "logvar":
                latent = logvar
            else:
                latent = mu
            latents.append(latent.cpu())
            for i, subject_id in enumerate(batch["subject_id"]):
                metadata_rows.append(
                    {
                        "index": len(metadata_rows),
                        "dataset": str(batch["dataset"][i]),
                        "subject_id": str(subject_id),
                        "latent_source": args.latent_source,
                        "has_lesion_mask": bool(torch.sum(batch["lesion"][i]) > 0),
                    }
                )
            print(f"[latent] batch={batch_index} total_cases={len(metadata_rows)}", flush=True)

    latent_tensor = torch.cat(latents, dim=0).contiguous()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "latents": latent_tensor,
        "metadata": metadata_rows,
        "autoencoder_config": model_info,
        "source_config": vars(args),
    }
    torch.save(torch_sanitize(payload), output_dir / "reencoded_latents.pt")
    write_csv(output_dir / "reencoded_latent_metadata.csv", metadata_rows)
    write_json(
        output_dir / "reencoded_latent_summary.json",
        {
            "num_cases": int(latent_tensor.shape[0]),
            "latent_shape": list(latent_tensor.shape[1:]),
            "latent_source": args.latent_source,
            "checkpoint": args.checkpoint,
            "output_dir": output_dir,
            "mean": float(latent_tensor.mean()),
            "std": float(latent_tensor.std()),
            "min": float(latent_tensor.min()),
            "max": float(latent_tensor.max()),
            "autoencoder_config": model_info,
        },
    )
    print(f"[done] latent_tensor={tuple(latent_tensor.shape)} output={output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export MRI volumes into Step 14B high-quality autoencoder latent maps.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data-new"))
    parser.add_argument("--output-dir", type=Path, default=Path("code/ultra/14b_high_quality_autoencoder/outputs/reencoded_latents"))
    parser.add_argument("--datasets", type=str, default="BONBID_HIE")
    parser.add_argument("--splits", type=str, default="train")
    parser.add_argument("--target-shape", type=str, default="128,128,128")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--latent-source", choices=["mu", "sample", "logvar"], default="mu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--percentile-low", type=float, default=1.0)
    parser.add_argument("--percentile-high", type=float, default=99.0)
    parser.add_argument("--limit-cases", type=int, default=0)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    build_latents(args)


if __name__ == "__main__":
    main()
