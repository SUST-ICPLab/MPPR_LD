#!/usr/bin/env python
"""Build a latent dataset with the frozen Step 8 VAE encoder."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

STEP8_DIR = Path(__file__).resolve().parents[1] / "step_8_3d_vae"
sys.path.insert(0, str(STEP8_DIR))

from train_3d_vae import (  # noqa: E402
    MRIVolumeDataset,
    VAE3D,
    load_metadata_cases,
    parse_csv_set,
    parse_shape,
)


def json_sanitize(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value).replace("\\", "/")
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(v) for v in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def write_metadata(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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


def load_vae(args: argparse.Namespace, device: torch.device) -> tuple[VAE3D, dict[str, Any]]:
    checkpoint = torch_load_compatible(args.vae_checkpoint, map_location=device)
    config = checkpoint.get("config", {})
    target_shape = tuple(config.get("target_shape") or parse_shape(args.target_shape))
    base_channels = int(config.get("base_channels", args.base_channels))
    latent_channels = int(config.get("latent_channels", args.latent_channels))
    model = VAE3D(target_shape, base_channels, latent_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, {
        "target_shape": target_shape,
        "base_channels": base_channels,
        "latent_channels": latent_channels,
    }


def build_latents(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, vae_config = load_vae(args, device)
    dataset_filter = parse_csv_set(args.datasets) or set()
    split_filter = parse_csv_set(args.splits)
    cases = load_metadata_cases(args.data_root, dataset_filter, split_filter)
    if args.limit_cases > 0:
        cases = cases[: args.limit_cases]
    if not cases:
        raise RuntimeError("No cases found for latent extraction.")

    dataset = MRIVolumeDataset(
        cases,
        tuple(vae_config["target_shape"]),
        args.percentile_low,
        args.percentile_high,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    latents = []
    metadata_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            image = batch["image"].to(device=device, dtype=torch.float32)
            mu, logvar = model.encode(image)
            if args.latent_source == "sample":
                latent = model.reparameterize(mu, logvar)
            else:
                latent = mu
            latents.append(latent.cpu())
            for i, subject_id in enumerate(batch["subject_id"]):
                metadata_rows.append(
                    {
                        "index": len(metadata_rows),
                        "dataset": batch["dataset"][i],
                        "subject_id": subject_id,
                        "latent_source": args.latent_source,
                    }
                )
            print(f"[latent] batch={batch_index} total_cases={len(metadata_rows)}", flush=True)

    latent_tensor = torch.cat(latents, dim=0).contiguous()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": latent_tensor,
            "metadata": metadata_rows,
            "vae_config": vae_config,
            "source_config": vars(args),
        },
        args.output_dir / "latents.pt",
    )
    write_metadata(args.output_dir / "latent_metadata.csv", metadata_rows)
    write_json(
        args.output_dir / "latent_dataset_summary.json",
        {
            "num_cases": latent_tensor.shape[0],
            "latent_shape": list(latent_tensor.shape[1:]),
            "latent_source": args.latent_source,
            "vae_checkpoint": args.vae_checkpoint,
            "output": args.output_dir,
            "mean": float(latent_tensor.mean()),
            "std": float(latent_tensor.std()),
            "min": float(latent_tensor.min()),
            "max": float(latent_tensor.max()),
        },
    )
    print(f"[done] latent_tensor={tuple(latent_tensor.shape)} output={args.output_dir}", flush=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Encode MRI volumes into frozen VAE latent maps.")
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data-new"))
    parser.add_argument("--output-dir", type=Path, default=Path("code/step_9_latent_diffusion/latent_dataset"))
    parser.add_argument("--datasets", type=str, default="BONBID_HIE")
    parser.add_argument("--splits", type=str, default="train")
    parser.add_argument("--target-shape", type=str, default="128,128,128")
    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--latent-channels", type=int, default=8)
    parser.add_argument("--latent-source", choices=["mu", "sample"], default="mu")
    parser.add_argument("--batch-size", type=int, default=2)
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
