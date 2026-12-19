#!/usr/bin/env python3
"""Decode real train latents at full, block-low16, and block-low32 scales."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from common import (
    EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256,
    EXPECTED_FROZEN_AUTOENCODER_SHA256,
    EXPECTED_FROZEN_LATENT_SHA256,
    EXPECTED_INPUT_SHAPE,
    SUPPORT_BACKGROUND_HISTOGRAM_BINS,
    build_anatomical_support,
    center_crop_or_pad,
    downsample_blocks,
    expected_support_contract,
    read_nifti_with_sha256,
    resolve_path,
    sha256_file,
    set_global_seed,
    torch_load_compatible,
    upsample_blocks,
    validate_numeric_audit_summary,
    validate_metadata,
    validate_support_visual_gate,
    write_csv,
    write_json,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
AUTOENCODER_SCRIPT_DIR = REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts"
if str(AUTOENCODER_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOENCODER_SCRIPT_DIR))
from train_highres_autoencoder import HighResAutoencoder  # noqa: E402


def load_gate(
    path: Path,
    dataset: Path,
    numeric_audit_path: Path,
    train_subject_ids: List[str],
) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    dataset_sha256 = sha256_file(dataset)
    evidence = Path(str(payload.get("evidence", "")))
    if not evidence.exists():
        raise RuntimeError("Support visual evidence is missing or its SHA256 changed.")
    evidence_sha256 = sha256_file(evidence)
    numeric_audit_sha256 = sha256_file(numeric_audit_path)
    numeric = json.loads(numeric_audit_path.read_text(encoding="utf-8"))
    validate_numeric_audit_summary(
        numeric,
        dataset_sha256,
        montage_sha256=evidence_sha256,
        train_subject_ids=train_subject_ids,
    )
    validate_support_visual_gate(
        payload,
        dataset_sha256,
        evidence_sha256,
        numeric_audit_sha256,
    )
    return payload


def load_autoencoder(path: Path, device: torch.device) -> HighResAutoencoder:
    checkpoint = torch_load_compatible(path, device)
    config = checkpoint.get("model_config") or {}
    contract = (
        tuple(int(value) for value in config.get("input_shape", ())),
        int(config.get("latent_channels", -1)),
        int(config.get("spatial_downsample", -1)),
    )
    if contract != ((128, 128, 128), 2, 2):
        raise RuntimeError("Frozen autoencoder contract mismatch: %r" % (contract,))
    model = HighResAutoencoder(
        contract[0],
        int(config["base_channels"]),
        contract[1],
        contract[2],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval().requires_grad_(False)


def gradient_energy(array: np.ndarray, mask: np.ndarray) -> float:
    values = []
    for axis in range(3):
        difference = np.abs(np.diff(array, axis=axis))
        left = [slice(None)] * 3
        right = [slice(None)] * 3
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        valid = mask[tuple(left)] & mask[tuple(right)]
        if valid.any():
            values.append(difference[valid])
    return float(np.concatenate(values).mean()) if values else math.nan


def boundary(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant")
    eroded = np.ones_like(mask, dtype=bool)
    for dx in range(3):
        for dy in range(3):
            for dz in range(3):
                eroded &= padded[dx : dx + mask.shape[0], dy : dy + mask.shape[1], dz : dz + mask.shape[2]]
    return mask & ~eroded


def metrics(candidate: np.ndarray, reference: np.ndarray, support: np.ndarray) -> Dict[str, float]:
    difference = np.abs(candidate - reference)
    edge = boundary(support)
    outside = ~support
    return {
        "mae_to_full": float(difference.mean()),
        "support_mae_to_full": float(difference[support].mean()),
        "support_boundary_mae_to_full": float(difference[edge].mean()) if edge.any() else math.nan,
        "outside_mae_to_full": float(difference[outside].mean()) if outside.any() else math.nan,
        "gradient_energy": gradient_energy(candidate, support),
        "full_gradient_energy": gradient_energy(reference, support),
        "gradient_ratio_to_full": gradient_energy(candidate, support)
        / max(gradient_energy(reference, support), 1e-12),
    }


def image_panel(array: np.ndarray, axis: int, index: int, label: str) -> Image.Image:
    section = np.rot90(np.take(array, index, axis=axis))
    gray = np.clip((section + 1.0) * 127.5, 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    image = Image.fromarray(rgb).resize((256, 256), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (256, 282), "black")
    canvas.paste(image, (0, 26))
    ImageDraw.Draw(canvas).text((5, 6), label, fill="white")
    return canvas


def write_axis_montage(
    path: Path,
    cases: List[Tuple[str, Tuple[int, int, int], np.ndarray, np.ndarray, np.ndarray]],
    axis: int,
    axis_name: str,
) -> None:
    montage = Image.new("RGB", (256 * 3, 282 * len(cases)), "black")
    for row, (subject, location, full, low16, low32) in enumerate(cases):
        for column, (name, array) in enumerate((("full AE", full), ("low16 only", low16), ("low32 only", low32))):
            panel = image_panel(array, axis, location[axis], "%s %s %s=%d" % (subject, name, axis_name, location[axis]))
            montage.paste(panel, (column * 256, row * 282))
    path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(path)


def audit(args: argparse.Namespace) -> None:
    if not 1 <= args.num_cases <= 56:
        raise ValueError("num_cases must be within [1,56].")
    expected_implementation_path = (
        REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py"
    ).resolve()
    if args.autoencoder_implementation.resolve() != expected_implementation_path:
        raise RuntimeError("Scale audit must hash the exact Autoencoder implementation module it imports.")
    dataset = torch_load_compatible(args.dataset, "cpu")
    source = torch_load_compatible(args.latent_path, "cpu")
    metadata = dataset.get("metadata") or []
    split_indices = validate_metadata(metadata, {"train": 56, "val": 10})
    train_subject_ids = [str(metadata[index]["subject_id"]) for index in split_indices["train"]]
    load_gate(args.support_visual_gate, args.dataset, args.numeric_audit, train_subject_ids)
    if dataset.get("split_indices") != split_indices:
        raise RuntimeError("Stored split_indices differ from metadata.")
    source_latents = source.get("latents")
    if not isinstance(source_latents, torch.Tensor) or tuple(source_latents.shape) != (82, 2, 64, 64, 64):
        raise RuntimeError("Source latent tensor contract failed.")
    latent_sha256 = sha256_file(args.latent_path)
    autoencoder_sha256 = sha256_file(args.autoencoder_checkpoint)
    autoencoder_implementation_sha256 = sha256_file(args.autoencoder_implementation)
    provenance = dataset.get("source_provenance", {})
    if latent_sha256 != EXPECTED_FROZEN_LATENT_SHA256 or provenance.get("latent_sha256") != latent_sha256:
        raise RuntimeError("Frozen latent identity differs from the audited dataset contract.")
    if autoencoder_sha256 != EXPECTED_FROZEN_AUTOENCODER_SHA256 or provenance.get("autoencoder_sha256") != autoencoder_sha256:
        raise RuntimeError("Autoencoder identity differs from the dataset contract.")
    if (
        autoencoder_implementation_sha256 != EXPECTED_AUTOENCODER_IMPLEMENTATION_SHA256
        or provenance.get("autoencoder_implementation_sha256") != autoencoder_implementation_sha256
    ):
        raise RuntimeError("Autoencoder decoder implementation differs from the dataset contract.")
    if dataset.get("support_contract") != expected_support_contract():
        raise RuntimeError("Anatomical-support algorithm contract changed after numeric audit.")

    condition64 = dataset["conditions_64"]
    ordered = sorted(
        split_indices["train"],
        key=lambda index: (float(condition64[index, 0].sum()), str(metadata[index]["subject_id"])),
    )
    selected_positions = np.linspace(0, len(ordered) - 1, args.num_cases).round().astype(int).tolist()
    selected_indices = [ordered[position] for position in selected_positions]
    device = torch.device(args.device)
    set_global_seed(20260723, deterministic=True)
    autoencoder = load_autoencoder(args.autoencoder_checkpoint, device)
    parent = dataset["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent["channel_std"], device=device).view(1, 2, 1, 1, 1)
    low16_targets = dataset["low_targets"]
    manifest_by_subject = {
        item["subject_id"]: item for item in provenance.get("source_file_manifest", [])
    }

    rows: List[Dict[str, Any]] = []
    visual_cases = []
    for index in selected_indices:
        row = metadata[index]
        subject = str(row["subject_id"])
        source_index = int(row["source_index"])
        normalized = (source_latents[source_index : source_index + 1].to(device).float() - parent_mean) / parent_std
        approximation16 = upsample_blocks(low16_targets[index : index + 1].to(device).float(), 4)
        approximation32 = upsample_blocks(downsample_blocks(normalized, 2), 2)
        raw16 = approximation16 * parent_std + parent_mean
        raw32 = approximation32 * parent_std + parent_mean
        raw_full = source_latents[source_index : source_index + 1].to(device).float()
        with torch.inference_mode():
            decoded_full = autoencoder.decode(raw_full).float().cpu().numpy()[0, 0]
            decoded16 = autoencoder.decode(raw16).float().cpu().numpy()[0, 0]
            decoded32 = autoencoder.decode(raw32).float().cpu().numpy()[0, 0]
        image_path = resolve_path(str(row["image_path"]), args.data_root, REPO_ROOT)
        mask_path = resolve_path(str(row["mask_path"]), args.data_root, REPO_ROOT)
        manifest_row = manifest_by_subject.get(subject)
        if not manifest_row:
            raise RuntimeError("Missing NIfTI provenance for subject %s." % subject)
        processed_image, _, image_sha256 = read_nifti_with_sha256(image_path)
        lesion_raw, _, mask_sha256 = read_nifti_with_sha256(mask_path)
        if manifest_row.get("image_sha256") != image_sha256 or manifest_row.get("mask_sha256") != mask_sha256:
            raise RuntimeError("NIfTI source changed after dataset construction for subject %s." % subject)
        processed_image = center_crop_or_pad(processed_image, EXPECTED_INPUT_SHAPE, fill=0.0)
        lesion = center_crop_or_pad((lesion_raw > 0).astype(np.float32), EXPECTED_INPUT_SHAPE, fill=0.0) > 0
        support, _ = build_anatomical_support(
            processed_image,
            lesion,
            threshold_fraction=expected_support_contract()["threshold_fraction"],
            histogram_bins=SUPPORT_BACKGROUND_HISTOGRAM_BINS,
        )
        support_bool = support > 0
        metric16 = metrics(decoded16, decoded_full, support_bool)
        metric32 = metrics(decoded32, decoded_full, support_bool)
        rows.append(
            {
                "subject_id": subject,
                "split": "train",
                "lesion_voxels": int(lesion.sum()),
                **{"low16_" + key: value for key, value in metric16.items()},
                **{"low32_" + key: value for key, value in metric32.items()},
            }
        )
        coordinates = np.argwhere(lesion)
        location = (
            tuple(int(round(value)) for value in coordinates.mean(axis=0))
            if coordinates.size
            else tuple(int(round(value)) for value in np.argwhere(support_bool).mean(axis=0))
        )
        visual_cases.append((subject, location, decoded_full, decoded16, decoded32))

    metrics_path = args.output_dir / "scale_audit_metrics.csv"
    write_csv(metrics_path, rows)
    for axis, name in ((0, "sagittal"), (1, "coronal"), (2, "axial")):
        write_axis_montage(args.output_dir / ("scale_audit_%s.png" % name), visual_cases, axis, name)
    montage_hashes = {
        name: sha256_file(args.output_dir / ("scale_audit_%s.png" % name))
        for name in ("sagittal", "coronal", "axial")
    }
    summary: Dict[str, Any] = {
        "status": "READY_REQUIRES_SCALE16_VISUAL_DECISION",
        "dataset": args.dataset,
        "dataset_sha256": sha256_file(args.dataset),
        "autoencoder_checkpoint": args.autoencoder_checkpoint,
        "autoencoder_sha256": autoencoder_sha256,
        "autoencoder_implementation": args.autoencoder_implementation,
        "autoencoder_implementation_sha256": autoencoder_implementation_sha256,
        "latent_sha256": latent_sha256,
        "support_visual_gate_sha256": sha256_file(args.support_visual_gate),
        "numeric_audit_sha256": sha256_file(args.numeric_audit),
        "split_used": "train_only",
        "subjects": [row["subject_id"] for row in rows],
        "num_cases": len(rows),
        "selection_rule": "train lesion_fraction sum ascending, six rounded linspace positions, subject_id tie-break",
        "precision": "fp32",
        "amp_enabled": False,
        "seed": 20260723,
        "runtime": {
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        },
        "paired_reference": "frozen_autoencoder_full_mu_reconstruction",
        "interpretation": "Paired errors are valid here because this is deterministic scale decomposition, not random generation.",
        "aggregate": {},
        "next_gate": "Human must confirm low16 preserves global brain shape before any diffusion training.",
        "montage_sha256": montage_hashes,
        "metrics": metrics_path,
        "metrics_sha256": sha256_file(metrics_path),
    }
    numeric_keys = [key for key in rows[0] if key.startswith("low16_") or key.startswith("low32_")]
    for key in numeric_keys:
        values = np.asarray([float(row[key]) for row in rows], dtype=np.float64)
        summary["aggregate"][key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "maximum": float(values.max()),
        }
    write_json(args.output_dir / "scale_audit_summary.json", summary)
    (args.output_dir / "SCALE_AUDIT_STATUS.txt").write_text(
        "READY_REQUIRES_SCALE16_VISUAL_DECISION\n", encoding="utf-8"
    )
    print("[done] Step16C deterministic scale audit ready: %s" % args.output_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Audit whether block-low16 retains global anatomy before training.")
    result.add_argument(
        "--dataset",
        type=Path,
        default=REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt",
    )
    result.add_argument(
        "--latent-path",
        type=Path,
        default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt",
    )
    result.add_argument(
        "--autoencoder-checkpoint",
        type=Path,
        default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt",
    )
    result.add_argument(
        "--autoencoder-implementation",
        type=Path,
        default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py",
    )
    result.add_argument(
        "--support-visual-gate",
        type=Path,
        default=REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/SUPPORT_VISUAL_GATE.json",
    )
    result.add_argument(
        "--numeric-audit",
        type=Path,
        default=REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/audit_summary.json",
    )
    result.add_argument("--data-root", type=Path, default=REPO_ROOT / "data-new")
    result.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale",
    )
    result.add_argument("--num-cases", type=int, default=6)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
