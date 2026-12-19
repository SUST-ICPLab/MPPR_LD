#!/usr/bin/env python3
"""Paired validation audit for scratch versus external-pretrained Step19 arms."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import (
    AnatomyDataset,
    AnatomyTransferAutoencoder,
    REPO_ROOT,
    checkpoint_load,
    lesion_boundary_l1,
    lesion_contrast_l1,
    load_manifest_cases,
    set_determinism,
    sha256_file,
    write_csv,
    write_json,
)


CRITICAL_TRAINING_FIELDS = (
    "target_shape",
    "base_channels",
    "latent_channels",
    "epochs",
    "patience",
    "batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "weight_decay",
    "foreground_loss_weight",
    "lesion_loss_weight",
    "gradient_loss_weight",
    "high_frequency_loss_weight",
    "anatomy_bce_weight",
    "anatomy_dice_weight",
    "lesion_boundary_loss_weight",
    "lesion_contrast_loss_weight",
    "kl_weight",
    "percentile_low",
    "percentile_high",
    "seed",
    "diagnostic_subset",
    "max_train_cases",
    "max_val_cases",
)


def load_arm(path: Path, expected_initialization: str, manifest_hash: str, device: torch.device) -> Tuple[AnatomyTransferAutoencoder, Dict[str, Any]]:
    checkpoint = checkpoint_load(path, map_location=str(device))
    if checkpoint.get("schema_version") != "step19_external_anatomy_v1" or checkpoint.get("phase") != "bonbid_finetune":
        raise RuntimeError("Not a Step19 BONBID fine-tune checkpoint: %s" % path)
    if checkpoint.get("initialization") != expected_initialization:
        raise RuntimeError("Expected %s checkpoint, got %s" % (expected_initialization, checkpoint.get("initialization")))
    if checkpoint.get("provenance", {}).get("manifest_sha256") != manifest_hash:
        raise RuntimeError("Checkpoint manifest hash mismatch: %s" % path)
    config = checkpoint["model_config"]
    model = AnatomyTransferAutoencoder(int(config["base_channels"]), int(config["latent_channels"]))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def enforce_controlled_ablation(scratch: Dict[str, Any], transfer: Dict[str, Any]) -> None:
    differences = []
    left = scratch.get("training_config", {})
    right = transfer.get("training_config", {})
    for field in CRITICAL_TRAINING_FIELDS:
        if left.get(field) != right.get(field):
            differences.append("%s: %r != %r" % (field, left.get(field), right.get(field)))
    if differences:
        raise RuntimeError("Arms differ beyond initialization:\n" + "\n".join(differences))
    if scratch.get("model_config") != transfer.get("model_config"):
        raise RuntimeError("Arm model configurations differ")
    if transfer.get("provenance", {}).get("pretrained_checkpoint_sha256") is None:
        raise RuntimeError("Transfer arm has no external-pretraining provenance")
    if scratch.get("provenance", {}).get("pretrained_checkpoint_sha256") is not None:
        raise RuntimeError("Scratch arm unexpectedly has pretrained provenance")


def gradient_metric(reconstruction: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.stack([F.l1_loss(reconstruction.diff(dim=axis), target.diff(dim=axis)) for axis in (2, 3, 4)]).mean())


def high_frequency_metric(reconstruction: torch.Tensor, target: torch.Tensor) -> float:
    recon_high = reconstruction - F.avg_pool3d(reconstruction, 3, 1, 1)
    target_high = target - F.avg_pool3d(target, 3, 1, 1)
    return float(F.l1_loss(recon_high, target_high))


def arm_metrics(outputs: Dict[str, torch.Tensor], image: torch.Tensor, support: torch.Tensor, lesion: torch.Tensor) -> Dict[str, float]:
    reconstruction = outputs["reconstruction"]
    probability = torch.sigmoid(outputs["support_logits"])
    predicted_support = probability >= 0.5
    target_support = support >= 0.5
    intersection = float((predicted_support & target_support).sum())
    support_dice = (2.0 * intersection + 1.0) / (float(predicted_support.sum()) + float(target_support.sum()) + 1.0)
    foreground_l1 = float((torch.abs(reconstruction - image) * support).sum() / support.sum().clamp_min(1.0))
    lesion_l1 = float((torch.abs(reconstruction - image) * lesion).sum() / lesion.sum().clamp_min(1.0))
    return {
        "global_l1": float(F.l1_loss(reconstruction, image)),
        "foreground_l1": foreground_l1,
        "gradient_l1": gradient_metric(reconstruction, image),
        "high_frequency_l1": high_frequency_metric(reconstruction, image),
        "support_dice": support_dice,
        "lesion_l1": lesion_l1,
        "lesion_boundary_l1": float(lesion_boundary_l1(reconstruction, image, lesion)),
        "lesion_contrast_l1": float(lesion_contrast_l1(reconstruction, image, lesion)),
    }


def bootstrap_mean_ci(values: Sequence[float], seed: int, iterations: int) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, len(array), size=(iterations, len(array)))
    means = array[indices].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "n": int(len(array)),
        "bootstrap_iterations": iterations,
    }


def center_from_lesion(lesion: np.ndarray) -> Tuple[int, int, int]:
    coordinates = np.argwhere(lesion > 0.5)
    if coordinates.size == 0:
        return tuple(int(value // 2) for value in lesion.shape)
    return tuple(int(round(value)) for value in coordinates.mean(axis=0))


def extract_slice(volume: np.ndarray, orientation: str, center: Tuple[int, int, int]) -> np.ndarray:
    if orientation == "axial":
        return np.rot90(volume[:, :, center[2]])
    if orientation == "coronal":
        return np.rot90(volume[:, center[1], :])
    if orientation == "sagittal":
        return np.rot90(volume[center[0], :, :])
    raise ValueError(orientation)


def to_uint8(value: np.ndarray, difference: bool = False) -> np.ndarray:
    if difference:
        scaled = np.clip(value / 0.5, 0.0, 1.0)
    else:
        scaled = np.clip((value + 1.0) * 0.5, 0.0, 1.0)
    return np.rint(scaled * 255.0).astype(np.uint8)


def save_montage(path: Path, cases: Sequence[Dict[str, Any]], orientation: str) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError as error:
        raise RuntimeError("Montage generation requires Pillow: pip install pillow") from error
    panel_size = 128
    label_height = 22
    columns = ("original", "scratch", "transfer", "abs(transfer-original)")
    canvas = Image.new("L", (len(columns) * panel_size, label_height + len(cases) * (panel_size + label_height)), color=0)
    draw = ImageDraw.Draw(canvas)
    for column, label in enumerate(columns):
        draw.text((column * panel_size + 3, 4), label, fill=255)
    for row, case in enumerate(cases):
        center = case["center"]
        source_arrays = (
            case["original"],
            case["scratch"],
            case["transfer"],
            np.abs(case["transfer"] - case["original"]),
        )
        top = label_height + row * (panel_size + label_height)
        draw.text((3, top + 3), case["subject_id"], fill=255)
        image_top = top + label_height
        for column, array in enumerate(source_arrays):
            panel = extract_slice(array, orientation, center)
            panel_image = Image.fromarray(to_uint8(panel, difference=column == 3), mode="L")
            canvas.paste(panel_image, (column * panel_size, image_top))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def run(args: argparse.Namespace) -> None:
    if args.bootstrap_iterations < 1000:
        raise ValueError("Use at least 1000 paired bootstrap iterations")
    set_determinism(args.seed, True)
    manifest_hash = sha256_file(args.manifest)
    device = torch.device(args.device)
    scratch_model, scratch_checkpoint = load_arm(args.scratch_checkpoint, "scratch", manifest_hash, device)
    transfer_model, transfer_checkpoint = load_arm(args.transfer_checkpoint, "transfer", manifest_hash, device)
    enforce_controlled_ablation(scratch_checkpoint, transfer_checkpoint)
    cases = load_manifest_cases(args.manifest, ("bonbid",), ("val",), "finetune")
    if len(cases) != 10:
        raise RuntimeError("Paired audit requires the frozen 10-case BONBID validation split")
    config = scratch_checkpoint["training_config"]
    dataset = AnatomyDataset(
        cases,
        tuple(config["target_shape"]),
        float(config["percentile_low"]),
        float(config["percentile_high"]),
        augment=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    rows: List[Dict[str, Any]] = []
    montage_cases: List[Dict[str, Any]] = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device).float()
            support = batch["support"].to(device).float()
            lesion = batch["lesion"].to(device).float()
            scratch_outputs = scratch_model.forward_domain(image, "bonbid")
            transfer_outputs = transfer_model.forward_domain(image, "bonbid")
            scratch_metrics = arm_metrics(scratch_outputs, image, support, lesion)
            transfer_metrics = arm_metrics(transfer_outputs, image, support, lesion)
            subject_id = str(batch["subject_id"][0])
            row: Dict[str, Any] = {"subject_id": subject_id}
            for metric in scratch_metrics:
                row["scratch_%s" % metric] = scratch_metrics[metric]
                row["transfer_%s" % metric] = transfer_metrics[metric]
                row["delta_transfer_minus_scratch_%s" % metric] = transfer_metrics[metric] - scratch_metrics[metric]
            rows.append(row)
            original_np = image[0, 0].cpu().numpy()
            lesion_np = lesion[0, 0].cpu().numpy()
            montage_cases.append(
                {
                    "subject_id": subject_id,
                    "original": original_np,
                    "scratch": scratch_outputs["reconstruction"][0, 0].cpu().numpy(),
                    "transfer": transfer_outputs["reconstruction"][0, 0].cpu().numpy(),
                    "center": center_from_lesion(lesion_np),
                }
            )
    numeric_values = [float(value) for row in rows for key, value in row.items() if key != "subject_id"]
    if not numeric_values or not all(math.isfinite(value) for value in numeric_values):
        raise RuntimeError("NaN/Inf in paired validation metrics")

    output_dir = args.output_dir / args.run_name
    if output_dir.exists() and not args.overwrite:
        raise RuntimeError("Evaluation exists: %s" % output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "paired_case_metrics.csv", rows)
    montage_paths = []
    for orientation in ("axial", "coronal", "sagittal"):
        montage_path = output_dir / ("paired_%s.png" % orientation)
        save_montage(montage_path, montage_cases, orientation)
        montage_paths.append(montage_path)

    metric_names = [key[len("scratch_") :] for key in rows[0] if key.startswith("scratch_")]
    paired_summary = {}
    for metric_index, metric in enumerate(metric_names):
        scratch_values = [float(row["scratch_%s" % metric]) for row in rows]
        transfer_values = [float(row["transfer_%s" % metric]) for row in rows]
        deltas = [right - left for left, right in zip(scratch_values, transfer_values)]
        paired_summary[metric] = {
            "scratch_mean": float(np.mean(scratch_values)),
            "transfer_mean": float(np.mean(transfer_values)),
            "delta_transfer_minus_scratch": bootstrap_mean_ci(deltas, args.seed + metric_index, args.bootstrap_iterations),
            "direction": "higher_is_better" if metric == "support_dice" else "lower_is_better",
        }

    write_json(
        output_dir / "numeric_audit.json",
        {
            "schema_version": "step19_external_anatomy_v1",
            "status": "NUMERIC_COMPLETE_REQUIRES_VISUAL_GATE",
            "scientific_question": "Does external T2 anatomy pretraining improve BONBID ADC validation reconstruction at fixed 128^3?",
            "comparison": "scratch vs external_pretrained; paired BONBID validation subjects",
            "finetune_seed": scratch_checkpoint["training_config"]["seed"],
            "case_count": len(rows),
            "subjects": [row["subject_id"] for row in rows],
            "metrics": paired_summary,
            "scratch_checkpoint": str(args.scratch_checkpoint),
            "scratch_checkpoint_sha256": sha256_file(args.scratch_checkpoint),
            "transfer_checkpoint": str(args.transfer_checkpoint),
            "transfer_checkpoint_sha256": sha256_file(args.transfer_checkpoint),
            "external_pretrain_checkpoint_sha256": transfer_checkpoint["provenance"]["pretrained_checkpoint_sha256"],
            "manifest_sha256": manifest_hash,
            "controlled_fields": list(CRITICAL_TRAINING_FIELDS),
            "only_planned_arm_difference": "initialization",
            "montages": [str(path) for path in montage_paths],
            "montage_sha256": {path.name: sha256_file(path) for path in montage_paths},
            "test_subjects_loaded": [],
            "test_used": False,
            "automatic_winner_declared": False,
            "required_human_review": [
                "brain contour continuity",
                "ventricular and cortical structure",
                "lesion boundary and local ADC contrast",
                "new checkerboard, ringing, blur, or collapse artifacts",
            ],
            "next_required_step": "record_transfer_visual_gate",
        },
    )
    print("[done] paired numeric audit: %s" % output_dir, flush=True)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Paired Step19 transfer validation audit.")
    result.add_argument("--run-name", required=True)
    result.add_argument("--scratch-checkpoint", type=Path, required=True)
    result.add_argument("--transfer-checkpoint", type=Path, required=True)
    result.add_argument("--manifest", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, default=REPO_ROOT / "code/ultra/19_external_anatomy_pretraining/evaluation")
    result.add_argument("--bootstrap-iterations", type=int, default=10000)
    result.add_argument("--seed", type=int, default=20260728)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    result.add_argument("--overwrite", action="store_true")
    return result


if __name__ == "__main__":
    run(parser().parse_args())
