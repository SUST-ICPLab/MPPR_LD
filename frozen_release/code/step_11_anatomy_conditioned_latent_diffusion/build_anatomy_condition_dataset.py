#!/usr/bin/env python
"""Build lesion + weak anatomy conditions aligned with a frozen VAE latent dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path, PureWindowsPath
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


CONDITION_CHANNEL_NAMES = ["lesion", "foreground"]
DATASET_DIRS = ["BONBID_HIE", "dHCP", "FeTA"]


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


def unique_paths(paths: list[Path]) -> list[Path]:
    seen = set()
    unique = []
    for path in paths:
        key = str(path.resolve() if path.exists() else path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def discover_data_roots(primary_root: Path) -> list[Path]:
    project_root = Path.cwd()
    candidates = [
        primary_root,
        project_root / primary_root if not primary_root.is_absolute() else primary_root,
        project_root / "data-new",
        project_root / "data",
        Path("data-new"),
        Path("data"),
    ]
    return unique_paths(candidates)


def iter_dataset_roots(data_roots: list[Path]) -> list[tuple[str, Path, Path]]:
    candidates: list[tuple[str, Path, Path]] = []
    for data_root in data_roots:
        if data_root.name in DATASET_DIRS:
            candidates.append((data_root.name, data_root, data_root.parent))
        for dataset_dir in DATASET_DIRS:
            candidates.append((dataset_dir, data_root / dataset_dir, data_root))
    seen = set()
    unique = []
    for dataset_dir, dataset_root, root in candidates:
        key = (dataset_dir, str(dataset_root))
        if key in seen:
            continue
        seen.add(key)
        unique.append((dataset_dir, dataset_root, root))
    return unique


def load_metadata(data_roots: list[Path]) -> dict[tuple[str, str], dict[str, str]]:
    rows: dict[tuple[str, str], dict[str, str]] = {}
    for dataset_dir, dataset_root, _ in iter_dataset_roots(data_roots):
        metadata_path = dataset_root / "metadata.csv"
        if not metadata_path.exists():
            continue
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                dataset = (row.get("dataset") or dataset_dir).strip()
                subject_id = (row.get("subject_id") or "").strip()
                if dataset and subject_id:
                    rows.setdefault((dataset, subject_id), {**row, "dataset_root": str(dataset_root)})
    return rows


def downsample_mask(mask: np.ndarray, target_shape: tuple[int, int, int]) -> torch.Tensor:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    pooled = F.interpolate(tensor, size=target_shape, mode="trilinear", align_corners=False)
    return pooled[0].clamp(0.0, 1.0)


def foreground_from_image(image: np.ndarray, threshold: float, min_percentile: float) -> np.ndarray:
    finite_image = np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    abs_image = np.abs(finite_image)
    positive = abs_image[abs_image > threshold]
    if positive.size == 0:
        return np.zeros_like(abs_image, dtype=np.float32)
    adaptive_threshold = max(float(threshold), float(np.percentile(positive, min_percentile)) * 0.05)
    return (abs_image > adaptive_threshold).astype(np.float32)


def path_leaf(path_text: str) -> str:
    clean = path_text.strip().strip('"').replace("\\", "/")
    return Path(clean).name or PureWindowsPath(path_text.strip().strip('"')).name


def resolve_existing_path(
    path_text: str,
    data_roots: list[Path],
    dataset_root: Path,
    fallback_dirs: list[str],
    inferred_names: list[str],
) -> Path:
    clean = path_text.strip().strip('"').replace("\\", "/")
    raw_path = Path(clean)
    candidates = [raw_path]
    if not raw_path.is_absolute():
        candidates.extend([Path.cwd() / raw_path, dataset_root / raw_path])
        for data_root in data_roots:
            candidates.extend([data_root / raw_path, data_root.parent / raw_path])

    names = [name for name in [path_leaf(path_text), *inferred_names] if name]
    for name in names:
        for subdir in fallback_dirs:
            candidates.append(dataset_root / subdir / name)
            for data_root in data_roots:
                candidates.append(data_root / dataset_root.name / subdir / name)

    for candidate in unique_paths(candidates):
        if candidate.exists():
            return candidate
    return raw_path


def infer_case_paths(dataset: str, subject_id: str, data_roots: list[Path]) -> tuple[Path | None, Path | None, Path | None]:
    subject = str(subject_id).zfill(3)
    image_names = [
        f"{dataset}_{subject}_ADC.nii.gz",
        f"{dataset}_{subject}_image.nii.gz",
        f"{dataset}_{subject}.nii.gz",
    ]
    mask_names = [
        f"{dataset}_{subject}_lesion.nii.gz",
        f"{dataset}_{subject}_mask.nii.gz",
    ]
    for dataset_dir, dataset_root, _ in iter_dataset_roots(data_roots):
        if dataset_dir != dataset:
            continue
        image_path = next((dataset_root / "images" / name for name in image_names if (dataset_root / "images" / name).exists()), None)
        mask_path = next(
            (dataset_root / "lesion_masks" / name for name in mask_names if (dataset_root / "lesion_masks" / name).exists()),
            None,
        )
        if image_path and mask_path:
            return image_path, mask_path, dataset_root
    return None, None, None


def load_case_paths(
    row: dict[str, Any],
    metadata: dict[tuple[str, str], dict[str, str]],
    data_roots: list[Path],
) -> tuple[Path, Path, dict[str, str]]:
    dataset = str(row["dataset"])
    subject_id = str(row["subject_id"])
    meta = metadata.get((dataset, subject_id))
    if not meta:
        image_path, mask_path, dataset_root = infer_case_paths(dataset, subject_id, data_roots)
        if image_path and mask_path and dataset_root:
            return image_path, mask_path, {"dataset_root": str(dataset_root)}
        raise KeyError(f"missing_metadata:{dataset}/{subject_id}")
    if not meta.get("image_path"):
        raise KeyError(f"missing_image_path:{dataset}/{subject_id}")
    if not meta.get("mask_path"):
        raise KeyError(f"missing_mask_path:{dataset}/{subject_id}")
    dataset_root = Path(meta["dataset_root"])
    subject = subject_id.zfill(3)
    image_path = resolve_existing_path(
        meta["image_path"],
        data_roots,
        dataset_root,
        ["images", "image", "imgs"],
        [f"{dataset}_{subject}_ADC.nii.gz", f"{dataset}_{subject}_image.nii.gz"],
    )
    mask_path = resolve_existing_path(
        meta["mask_path"],
        data_roots,
        dataset_root,
        ["lesion_masks", "masks", "mask"],
        [f"{dataset}_{subject}_lesion.nii.gz", f"{dataset}_{subject}_mask.nii.gz"],
    )
    if not image_path.exists():
        raise FileNotFoundError(f"image_not_found:{image_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"mask_not_found:{mask_path}")
    return image_path, mask_path, meta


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
    data_roots = discover_data_roots(args.data_root)
    metadata = load_metadata(data_roots)

    lesion_tensors = []
    foreground_tensors = []
    condition_rows: list[dict[str, Any]] = []
    missing = []

    for row in latent_rows:
        dataset = str(row["dataset"])
        subject_id = str(row["subject_id"])
        try:
            image_path, mask_path, _ = load_case_paths(row, metadata, data_roots)
        except (KeyError, FileNotFoundError) as exc:
            missing.append({"dataset": dataset, "subject_id": subject_id, "reason": str(exc)})
            continue

        image = read_nifti(image_path).data
        lesion_mask = read_nifti(mask_path).data
        image = center_crop_or_pad(image.astype(np.float32), target_shape)
        lesion_mask = center_crop_or_pad((lesion_mask > 0).astype(np.float32), target_shape)
        foreground_mask = foreground_from_image(image, args.foreground_threshold, args.foreground_min_percentile)

        lesion_condition = downsample_mask(lesion_mask, latent_spatial_shape)
        foreground_condition = downsample_mask(foreground_mask, latent_spatial_shape)
        lesion_tensors.append(lesion_condition)
        foreground_tensors.append(foreground_condition)

        condition_rows.append(
            {
                "index": int(row["index"]),
                "dataset": dataset,
                "subject_id": subject_id,
                "image_path": str(image_path).replace("\\", "/"),
                "mask_path": str(mask_path).replace("\\", "/"),
                "lesion_voxels_image": int(lesion_mask.sum()),
                "foreground_voxels_image": int(foreground_mask.sum()),
                "lesion_fraction_image": float(lesion_mask.mean()),
                "foreground_fraction_image": float(foreground_mask.mean()),
                "lesion_fraction_condition": float(lesion_condition.mean()),
                "foreground_fraction_condition": float(foreground_condition.mean()),
                "lesion_nonzero_voxels_condition": int((lesion_condition > args.condition_threshold).sum().item()),
                "foreground_nonzero_voxels_condition": int((foreground_condition > args.condition_threshold).sum().item()),
            }
        )

    if missing:
        write_csv(args.output_dir / "missing_conditions.csv", missing)
        raise RuntimeError(f"Missing image or lesion masks for {len(missing)} latent cases. See missing_conditions.csv.")

    lesion_conditions = torch.stack(lesion_tensors, dim=0).contiguous()
    foreground_conditions = torch.stack(foreground_tensors, dim=0).contiguous()
    anatomy_conditions = torch.cat([lesion_conditions, foreground_conditions], dim=1).contiguous()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latents": latents,
            "anatomy_conditions": anatomy_conditions,
            "lesion_conditions": lesion_conditions,
            "foreground_conditions": foreground_conditions,
            "condition_channel_names": CONDITION_CHANNEL_NAMES,
            "metadata": condition_rows,
            "latent_payload_metadata": latent_rows,
            "latent_path": args.latent_path,
            "vae_config": vae_config,
            "source_config": vars(args),
        },
        args.output_dir / "anatomy_conditioned_latents.pt",
    )
    write_csv(args.output_dir / "anatomy_condition_metadata.csv", condition_rows)
    write_json(
        args.output_dir / "anatomy_condition_dataset_summary.json",
        {
            "num_cases": int(latents.shape[0]),
            "latent_shape": list(latent_shape),
            "condition_shape": list(anatomy_conditions.shape[1:]),
            "condition_channel_names": CONDITION_CHANNEL_NAMES,
            "latent_path": args.latent_path,
            "data_root": args.data_root,
            "searched_data_roots": data_roots,
            "target_shape": list(target_shape),
            "lesion_condition_mean": float(lesion_conditions.mean()),
            "foreground_condition_mean": float(foreground_conditions.mean()),
            "lesion_nonzero_fraction": float((lesion_conditions > args.condition_threshold).float().mean()),
            "foreground_nonzero_fraction": float((foreground_conditions > args.condition_threshold).float().mean()),
            "lesion_fraction_image_mean": float(np.mean([r["lesion_fraction_image"] for r in condition_rows])),
            "foreground_fraction_image_mean": float(np.mean([r["foreground_fraction_image"] for r in condition_rows])),
        },
    )
    print(
        "[done] anatomy_conditioned_latents="
        f"{tuple(latents.shape)} conditions={tuple(anatomy_conditions.shape)} output={args.output_dir}",
        flush=True,
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build lesion + foreground conditions aligned to a Step 9 latent dataset.")
    parser.add_argument("--latent-path", type=Path, default=Path("code/step_9_latent_diffusion/latent_dataset/latents.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data-new"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset"),
    )
    parser.add_argument("--target-shape", type=int, nargs=3, default=(128, 128, 128))
    parser.add_argument("--foreground-threshold", type=float, default=1e-6)
    parser.add_argument("--foreground-min-percentile", type=float, default=5.0)
    parser.add_argument("--condition-threshold", type=float, default=0.05)
    return parser


def main() -> None:
    args = make_parser().parse_args()
    build_dataset(args)


if __name__ == "__main__":
    main()
