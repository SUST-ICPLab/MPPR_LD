#!/usr/bin/env python
"""Build Step 16 conditioned latents from Step 14B latents and Step 11 conditions."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import torch


def torch_load_compatible(path: Path, map_location: str = "cpu") -> Any:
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
    if hasattr(value, "item"):
        try:
            return value.item()
        except ValueError:
            pass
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
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def subject_key(row: dict[str, Any]) -> str:
    return str(row.get("subject_id", "")).strip()


def align_conditions(
    latent_metadata: list[dict[str, Any]],
    condition_payload: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    condition_metadata = condition_payload.get("metadata", [])
    condition_by_subject = {subject_key(row): i for i, row in enumerate(condition_metadata)}
    lesion_conditions = condition_payload["lesion_conditions"].float()
    foreground_conditions = condition_payload["foreground_conditions"].float()
    anatomy_conditions = condition_payload.get("anatomy_conditions")
    if anatomy_conditions is not None:
        anatomy_conditions = anatomy_conditions.float()

    lesion_rows = []
    foreground_rows = []
    anatomy_rows = []
    output_metadata = []
    missing = []
    for latent_index, latent_row in enumerate(latent_metadata):
        subject_id = subject_key(latent_row)
        if subject_id not in condition_by_subject:
            missing.append(subject_id)
            continue
        condition_index = condition_by_subject[subject_id]
        lesion_rows.append(lesion_conditions[condition_index])
        foreground_rows.append(foreground_conditions[condition_index])
        if anatomy_conditions is not None:
            anatomy_rows.append(anatomy_conditions[condition_index])
        merged = dict(condition_metadata[condition_index])
        merged.update(
            {
                "index": len(output_metadata),
                "latent_index": latent_index,
                "condition_index": condition_index,
                "step14b_subject_id": subject_id,
                "step14b_latent_source": latent_row.get("latent_source", ""),
            }
        )
        output_metadata.append(merged)
    if missing:
        raise RuntimeError(f"Missing Step 11 conditions for {len(missing)} Step 14B subjects: {missing[:10]}")
    lesion = torch.stack(lesion_rows, dim=0)
    foreground = torch.stack(foreground_rows, dim=0)
    anatomy = torch.stack(anatomy_rows, dim=0) if anatomy_rows else torch.cat([lesion, foreground], dim=1)
    return anatomy, lesion, foreground, output_metadata


def build(args: argparse.Namespace) -> None:
    latent_payload = torch_load_compatible(args.step14b_latents, map_location="cpu")
    condition_payload = torch_load_compatible(args.condition_payload, map_location="cpu")
    latents = latent_payload["latents"].float()
    latent_metadata = latent_payload.get("metadata", [])
    if int(latents.shape[0]) != len(latent_metadata):
        raise ValueError(f"Latent tensor and metadata length differ: {latents.shape[0]} vs {len(latent_metadata)}")
    anatomy_conditions, lesion_conditions, foreground_conditions, metadata = align_conditions(latent_metadata, condition_payload)
    if int(latents.shape[0]) != int(anatomy_conditions.shape[0]):
        raise ValueError(f"Latents and conditions differ after alignment: {latents.shape[0]} vs {anatomy_conditions.shape[0]}")
    if tuple(latents.shape[2:]) != tuple(anatomy_conditions.shape[2:]):
        raise ValueError(f"Latent and condition spatial shapes differ: {latents.shape[2:]} vs {anatomy_conditions.shape[2:]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "step16_conditioned_latents.pt"
    payload = {
        "latents": latents.contiguous(),
        "anatomy_conditions": anatomy_conditions.contiguous(),
        "lesion_conditions": lesion_conditions.contiguous(),
        "foreground_conditions": foreground_conditions.contiguous(),
        "condition_channel_names": condition_payload.get("condition_channel_names", ["lesion", "foreground"]),
        "metadata": metadata,
        "step14b_latent_payload": {
            "path": str(args.step14b_latents).replace("\\", "/"),
            "autoencoder_config": latent_payload.get("autoencoder_config", {}),
            "source_config": latent_payload.get("source_config", {}),
        },
        "condition_payload": {
            "path": str(args.condition_payload).replace("\\", "/"),
            "source_config": condition_payload.get("source_config", {}),
        },
    }
    torch.save(torch_sanitize(payload), output_path)
    write_csv(args.output_dir / "step16_conditioned_metadata.csv", metadata)
    write_json(
        args.output_dir / "step16_conditioned_summary.json",
        {
            "num_cases": int(latents.shape[0]),
            "latent_shape": list(latents.shape[1:]),
            "condition_shape": list(anatomy_conditions.shape[1:]),
            "condition_channel_names": payload["condition_channel_names"],
            "step14b_latents": args.step14b_latents,
            "condition_payload": args.condition_payload,
            "output_path": output_path,
            "latent_mean": float(latents.mean()),
            "latent_std": float(latents.std()),
            "lesion_condition_mean": float(lesion_conditions.mean()),
            "foreground_condition_mean": float(foreground_conditions.mean()),
        },
    )
    print(f"[done] wrote Step 16 conditioned latents to {output_path}")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Step 16 conditioned latent payload from Step 14B latents.")
    parser.add_argument("--step14b-latents", type=Path, default=Path("code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24_reencoded_latents/reencoded_latents.pt"))
    parser.add_argument("--condition-payload", type=Path, default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("code/ultra/16_label_conditioned_diffusion/conditioned_dataset"))
    return parser


def main() -> None:
    args = make_parser().parse_args()
    build(args)


if __name__ == "__main__":
    main()
