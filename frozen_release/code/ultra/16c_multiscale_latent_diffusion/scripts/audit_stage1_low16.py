#!/usr/bin/env python3
"""Independent distributional, conditional and decoded-shape audit for Stage 1."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from common import (
    build_anatomical_support,
    make_anatomy_conditions,
    sha256_file,
    torch_load_compatible,
    upsample_blocks,
    write_csv,
    write_json,
)
from stage1_common import (
    STAGE1_NAME,
    STAGE1_SAMPLE_SEEDS,
    low_normalization,
    normalize_low,
    reject_step16b_checkpoint,
    verify_phase_a,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
AUTOENCODER_SCRIPT_DIR = REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts"
if str(AUTOENCODER_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOENCODER_SCRIPT_DIR))
from train_highres_autoencoder import HighResAutoencoder  # noqa: E402


def load_autoencoder(path: Path, device: torch.device) -> HighResAutoencoder:
    checkpoint = torch_load_compatible(path, device)
    config = checkpoint.get("model_config") or {}
    contract = (
        tuple(int(value) for value in config.get("input_shape", ())),
        int(config.get("latent_channels", -1)),
        int(config.get("spatial_downsample", -1)),
    )
    if contract != ((128, 128, 128), 2, 2):
        raise RuntimeError("Frozen Autoencoder contract mismatch: %r" % (contract,))
    model = HighResAutoencoder(contract[0], int(config["base_channels"]), contract[1], contract[2]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval().requires_grad_(False)


def rms_distances(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left_flat = left.reshape(left.shape[0], -1).float()
    right_flat = right.reshape(right.shape[0], -1).float()
    return torch.cdist(left_flat, right_flat) / math.sqrt(left_flat.shape[1])


def quantile(value: torch.Tensor, probability: float) -> float:
    return float(torch.quantile(value.float(), probability).cpu())


def soft_dice(left: torch.Tensor, right: torch.Tensor) -> float:
    numerator = 2.0 * float((left * right).sum())
    denominator = float(left.sum() + right.sum())
    return numerator / max(denominator, 1e-8)


def spatial_center(condition: torch.Tensor) -> Tuple[int, int, int]:
    weight = condition[2].float().clamp_min(0)
    coordinates = torch.nonzero(weight > 0, as_tuple=False)
    if coordinates.numel() == 0:
        return 64, 64, 64
    weighted = weight[weight > 0]
    center16 = (coordinates.float() * weighted[:, None]).sum(dim=0) / weighted.sum().clamp_min(1e-8)
    center128 = ((center16 + 0.5) * 8.0 - 0.5).round().long().clamp(0, 127)
    return tuple(int(value) for value in center128.tolist())


def gray_panel(array: np.ndarray, axis: int, index: int, label: str, size: int = 192) -> Image.Image:
    section = np.rot90(np.take(array, index, axis=axis))
    gray = np.clip((section + 1.0) * 127.5, 0, 255).astype(np.uint8)
    image = Image.fromarray(gray, mode="L").convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    panel = Image.new("RGB", (size, size + 24), "black")
    panel.paste(image, (0, 24))
    ImageDraw.Draw(panel).text((4, 5), label, fill="white")
    return panel


def condition_panel(condition: torch.Tensor, axis: int, index128: int, label: str, size: int = 192) -> Image.Image:
    index16 = min(15, max(0, int(round((index128 + 0.5) / 8.0 - 0.5))))
    support = np.rot90(np.take(condition[2].numpy(), index16, axis=axis))
    lesion = np.rot90(np.take(condition[1].numpy(), index16, axis=axis))
    rgb = np.zeros((*support.shape, 3), dtype=np.uint8)
    intensity = np.clip(support * 180.0, 0, 180).astype(np.uint8)
    rgb[..., 0] = np.maximum(intensity, (lesion > 0.5).astype(np.uint8) * 255)
    rgb[..., 1] = intensity
    rgb[..., 2] = intensity
    image = Image.fromarray(rgb).resize((size, size), Image.Resampling.NEAREST)
    panel = Image.new("RGB", (size, size + 24), "black")
    panel.paste(image, (0, 24))
    ImageDraw.Draw(panel).text((4, 5), label, fill="white")
    return panel


def write_montage(
    path: Path,
    rows: Sequence[Tuple[str, torch.Tensor, Tuple[int, int, int], List[np.ndarray]]],
    axis: int,
) -> None:
    panels: List[List[Image.Image]] = []
    for subject, condition, centers, volumes in rows:
        index = centers[axis]
        current = [condition_panel(condition, axis, index, "%s condition" % subject)]
        labels = ["full-real", "true-low", "gen-s1", "gen-s2", "gen-s3", "gen-s4"]
        current.extend(gray_panel(volume, axis, index, label) for volume, label in zip(volumes, labels))
        panels.append(current)
    width = sum(panel.width for panel in panels[0])
    height = sum(row[0].height for row in panels)
    montage = Image.new("RGB", (width, height), "black")
    y = 0
    for row in panels:
        x = 0
        for panel in row:
            montage.paste(panel, (x, y))
            x += panel.width
        y += row[0].height
    path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(path)


@torch.inference_mode()
def decode_parent_normalized(
    autoencoder: HighResAutoencoder,
    parent_normalized: torch.Tensor,
    parent_mean: torch.Tensor,
    parent_std: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    latent = parent_normalized.to(device).float() * parent_std + parent_mean
    decoded = autoencoder.decode(latent).float().cpu().numpy()
    return decoded[0, 0]


def audit(args: argparse.Namespace) -> None:
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise RuntimeError("Audit output directory is non-empty; choose a new directory: %s" % args.output_dir)
    device = torch.device(args.device)
    scale_montages = {
        "sagittal": args.scale_montage_sagittal,
        "coronal": args.scale_montage_coronal,
        "axial": args.scale_montage_axial,
    }
    payload, phase_hashes = verify_phase_a(
        args.dataset, args.numeric_audit, args.support_gate, args.support_montage,
        args.scale_summary, args.scale_metrics, scale_montages, args.scale_gate,
        args.autoencoder_checkpoint, args.autoencoder_implementation, args.latent_path,
    )
    checkpoint = torch_load_compatible(args.checkpoint, "cpu")
    reject_step16b_checkpoint(checkpoint, args.checkpoint)
    if checkpoint.get("run_contract", {}).get("phase_a_hashes") != phase_hashes:
        raise RuntimeError("Checkpoint Phase-A hashes do not match the current evidence chain.")
    expected_training_code = {
        "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
        "train_stage1_low16_sha256": sha256_file(HERE / "train_stage1_low16.py"),
    }
    if checkpoint.get("run_contract", {}).get("implementation_hashes") != expected_training_code:
        raise RuntimeError("Training implementation changed after this checkpoint was created.")
    samples = torch_load_compatible(args.sample_payload, "cpu")
    if samples.get("stage") != STAGE1_NAME or samples.get("test_used") is not False:
        raise RuntimeError("Sample payload is not a validation-only Stage 1 panel.")
    if samples.get("phase_a_hashes") != phase_hashes:
        raise RuntimeError("Sample payload Phase-A hashes changed.")
    if samples.get("checkpoint_sha256") != sha256_file(args.checkpoint):
        raise RuntimeError("Sample payload was generated by another checkpoint.")
    expected_sampling_code = {
        "stage1_common_sha256": sha256_file(HERE / "stage1_common.py"),
        "sample_stage1_low16_sha256": sha256_file(HERE / "sample_stage1_low16.py"),
    }
    if samples.get("implementation_hashes") != expected_sampling_code:
        raise RuntimeError("Sampling implementation changed after the validation panel was generated.")
    if tuple(samples.get("sample_seeds", ())) != STAGE1_SAMPLE_SEEDS:
        raise RuntimeError("Formal Stage 1 gate requires the four preregistered sampling seeds.")
    if int(samples.get("ddim_steps", -1)) != 100 or float(samples.get("guidance_scale", -1)) != 1.5:
        raise RuntimeError("Formal Stage 1 gate is preregistered for DDIM100 and guidance 1.5.")
    if samples.get("precision") != "fp32":
        raise RuntimeError("Formal Stage 1 gate sampling must run in FP32/no-AMP mode.")

    generated = samples.get("generated_low_normalized")
    generated_low = samples.get("generated_low")
    lesion_null = samples.get("lesion_null_low_normalized")
    sample_conditions = samples.get("conditions_16")
    if not all(isinstance(value, torch.Tensor) for value in (generated, generated_low, lesion_null, sample_conditions)):
        raise RuntimeError("Sample payload lacks required tensors.")
    if tuple(generated.shape) != (10, 4, 2, 16, 16, 16):
        raise RuntimeError("Expected exactly [10,4,2,16,16,16] generated samples.")
    if tuple(generated_low.shape) != tuple(generated.shape) or tuple(lesion_null.shape) != tuple(generated.shape):
        raise RuntimeError("Generated/counterfactual low tensor shapes differ.")
    if tuple(sample_conditions.shape) != (10, 3, 16, 16, 16):
        raise RuntimeError("Sample condition panel is not all ten validation conditions.")
    if not torch.isfinite(generated).all() or not torch.isfinite(lesion_null).all():
        raise RuntimeError("Generated samples contain NaN/Inf.")

    metadata = payload["metadata"]
    train_indices = payload["split_indices"]["train"]
    val_indices = payload["split_indices"]["val"]
    expected_subjects = [str(metadata[index]["subject_id"]) for index in val_indices]
    observed_subjects = [str(row.get("subject_id")) for row in samples.get("metadata", [])]
    if observed_subjects != expected_subjects:
        raise RuntimeError("Sample subject order is not the complete fixed validation split.")
    if not torch.equal(sample_conditions, payload["conditions_16"][val_indices].float()):
        raise RuntimeError("Sample conditions differ from the frozen validation conditions.")

    low_mean, low_std = low_normalization(payload, "cpu")
    real_normalized = normalize_low(payload["low_targets"].float(), low_mean, low_std)
    train_real = real_normalized[train_indices]
    val_real = real_normalized[val_indices]
    generated_flat = generated.reshape(40, 2, 16, 16, 16)
    generated_nn = rms_distances(generated_flat, train_real).min(dim=1).values
    validation_nn = rms_distances(val_real, train_real).min(dim=1).values
    manifold_limit = 1.5 * float(validation_nn.max())
    manifold_fraction = float((generated_nn <= manifold_limit).float().mean())
    memorization_floor = 0.02 * float(validation_nn.median())

    train_pairwise_matrix = rms_distances(train_real, train_real)
    train_pairwise = train_pairwise_matrix[torch.triu(torch.ones_like(train_pairwise_matrix, dtype=torch.bool), diagonal=1)]
    within_values: List[float] = []
    for subject_index in range(10):
        pair = rms_distances(generated[subject_index], generated[subject_index])
        within = pair[torch.triu(torch.ones_like(pair, dtype=torch.bool), diagonal=1)]
        within_values.extend(float(value) for value in within)
    within_tensor = torch.tensor(within_values)
    diversity_lower = 0.05 * float(train_pairwise.median())
    diversity_upper = 1.50 * quantile(train_pairwise, 0.95)

    generated_channel_mean = generated.mean(dim=(0, 1, 3, 4, 5))
    generated_channel_std = generated.std(dim=(0, 1, 3, 4, 5), unbiased=False)
    delta = (generated - lesion_null).abs().mean(dim=2)
    lesion = sample_conditions[:, 1] > 0.5
    support = sample_conditions[:, 2] > 0.25
    response_rows: List[Dict[str, Any]] = []
    response_ratios: List[float] = []
    for subject_index, subject in enumerate(expected_subjects):
        for replicate in range(4):
            inside = float(delta[subject_index, replicate][lesion[subject_index]].mean()) if lesion[subject_index].any() else math.nan
            outside_mask = support[subject_index] & ~lesion[subject_index]
            outside = float(delta[subject_index, replicate][outside_mask].mean()) if outside_mask.any() else math.nan
            ratio = inside / max(outside, 1e-8) if math.isfinite(inside) and math.isfinite(outside) else math.nan
            if math.isfinite(ratio):
                response_ratios.append(ratio)
            response_rows.append({
                "subject_id": subject, "replicate": replicate,
                "sample_seed": STAGE1_SAMPLE_SEEDS[replicate],
                "lesion_region_counterfactual_delta": inside,
                "nonlesion_support_counterfactual_delta": outside,
                "lesion_to_nonlesion_response_ratio": ratio,
            })
    response_ratio_tensor = torch.tensor(response_ratios)

    autoencoder = load_autoencoder(args.autoencoder_checkpoint, device)
    parent_norm = payload["normalization"]["parent"]
    parent_mean = torch.as_tensor(parent_norm["channel_mean"], device=device).view(1, 2, 1, 1, 1)
    parent_std = torch.as_tensor(parent_norm["channel_std"], device=device).view(1, 2, 1, 1, 1)
    montage_rows: List[Tuple[str, torch.Tensor, Tuple[int, int, int], List[np.ndarray]]] = []
    support_rows: List[Dict[str, Any]] = []
    generated_support_mae: List[float] = []
    generated_support_dice: List[float] = []
    shifted_support_mae: List[float] = []
    true_low_support_mae: List[float] = []

    for subject_index, source_index in enumerate(val_indices):
        subject = expected_subjects[subject_index]
        condition = sample_conditions[subject_index]
        full_parent = upsample_blocks(payload["low_targets"][source_index:source_index + 1].float()) + payload["residual_targets"][source_index:source_index + 1].float()
        true_low_parent = upsample_blocks(payload["low_targets"][source_index:source_index + 1].float())
        full_decoded = decode_parent_normalized(autoencoder, full_parent, parent_mean, parent_std, device)
        true_low_decoded = decode_parent_normalized(autoencoder, true_low_parent, parent_mean, parent_std, device)
        true_support, _ = build_anatomical_support(true_low_decoded, np.zeros_like(true_low_decoded))
        true_support16 = make_anatomy_conditions(np.zeros_like(true_support), true_support, 16)[2]
        true_mae = float((true_support16 - condition[2]).abs().mean())
        true_low_support_mae.append(true_mae)
        generated_volumes: List[np.ndarray] = []
        for replicate in range(4):
            generated_parent = upsample_blocks(generated_low[subject_index, replicate:replicate + 1].float())
            decoded = decode_parent_normalized(autoencoder, generated_parent, parent_mean, parent_std, device)
            generated_volumes.append(decoded)
            derived, support_stats = build_anatomical_support(decoded, np.zeros_like(decoded))
            derived16 = make_anatomy_conditions(np.zeros_like(derived), derived, 16)[2]
            target_support = condition[2]
            shifted_target = sample_conditions[(subject_index + 1) % 10, 2]
            mae = float((derived16 - target_support).abs().mean())
            shifted_mae = float((derived16 - shifted_target).abs().mean())
            dice = soft_dice(derived16, target_support)
            generated_support_mae.append(mae)
            shifted_support_mae.append(shifted_mae)
            generated_support_dice.append(dice)
            support_rows.append({
                "subject_id": subject, "replicate": replicate,
                "sample_seed": STAGE1_SAMPLE_SEEDS[replicate],
                "derived_support_fraction": support_stats["support_fraction"],
                "support_fraction_mae_to_own_condition": mae,
                "support_fraction_mae_to_shifted_condition": shifted_mae,
                "support_soft_dice_to_own_condition": dice,
                "random_image_to_real_target_mae_computed": False,
            })
        montage_rows.append((
            subject, condition, spatial_center(condition),
            [full_decoded, true_low_decoded, *generated_volumes],
        ))

    generated_support_mae_tensor = torch.tensor(generated_support_mae)
    shifted_support_mae_tensor = torch.tensor(shifted_support_mae)
    true_low_support_mae_tensor = torch.tensor(true_low_support_mae)
    support_limit = max(0.20, 1.5 * float(true_low_support_mae_tensor.max()))

    checks = {
        "all_samples_within_finite_range": bool(torch.isfinite(generated).all()),
        "manifold_fraction_at_least_0p90": manifold_fraction >= 0.90,
        "no_exact_or_near_training_copy": float(generated_nn.min()) >= memorization_floor,
        "within_condition_diversity_not_collapsed": float(within_tensor.median()) >= diversity_lower,
        "within_condition_diversity_not_explosive": float(within_tensor.median()) <= diversity_upper,
        "normalized_channel_means_plausible": bool((generated_channel_mean.abs() <= 1.0).all()),
        "normalized_channel_stds_plausible": bool(((generated_channel_std >= 0.25) & (generated_channel_std <= 2.0)).all()),
        "lesion_condition_response_localized": float(response_ratio_tensor.median()) >= 1.05,
        "lesion_condition_response_majority": float((response_ratio_tensor > 1.0).float().mean()) >= 0.60,
        "decoded_support_error_calibrated": float(generated_support_mae_tensor.median()) <= support_limit,
        "decoded_support_matches_own_condition_better_than_shifted": float(generated_support_mae_tensor.mean()) < float(shifted_support_mae_tensor.mean()),
        "test_unused": True,
        "random_paired_target_mae_forbidden": True,
    }
    flags = [name for name, passed in checks.items() if not passed]
    status = "NUMERIC_PASS_REQUIRES_STAGE1_VISUAL_REVIEW" if not flags else "NUMERIC_FAIL"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    montage_paths = {
        "sagittal": args.output_dir / "stage1_low16_sagittal.png",
        "coronal": args.output_dir / "stage1_low16_coronal.png",
        "axial": args.output_dir / "stage1_low16_axial.png",
    }
    for axis, name in enumerate(("sagittal", "coronal", "axial")):
        write_montage(montage_paths[name], montage_rows, axis)
    write_csv(args.output_dir / "condition_response_metrics.csv", response_rows)
    write_csv(args.output_dir / "decoded_support_metrics.csv", support_rows)
    summary = {
        "status": status,
        "flags": flags,
        "checks": checks,
        "stage": STAGE1_NAME,
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "sample_payload": str(args.sample_payload).replace("\\", "/"),
        "sample_payload_sha256": sha256_file(args.sample_payload),
        "phase_a_hashes": phase_hashes,
        "implementation_hashes": {
            **expected_sampling_code,
            "audit_stage1_low16_sha256": sha256_file(Path(__file__).resolve()),
        },
        "split": "validation_only",
        "subjects": expected_subjects,
        "samples_per_subject": 4,
        "sample_seeds": list(STAGE1_SAMPLE_SEEDS),
        "test_used": False,
        "random_generated_to_real_paired_mae_computed": False,
        "manifold": {
            "validation_nn_train_median": float(validation_nn.median()),
            "validation_nn_train_max": float(validation_nn.max()),
            "generated_nn_train_median": float(generated_nn.median()),
            "generated_nn_train_max": float(generated_nn.max()),
            "generated_fraction_within_1p5x_validation_max": manifold_fraction,
            "registered_limit": manifold_limit,
            "minimum_distance": float(generated_nn.min()),
            "memorization_floor": memorization_floor,
        },
        "diversity": {
            "train_pairwise_median": float(train_pairwise.median()),
            "within_condition_generated_median": float(within_tensor.median()),
            "registered_lower": diversity_lower,
            "registered_upper": diversity_upper,
            "generated_channel_mean": generated_channel_mean.tolist(),
            "generated_channel_std": generated_channel_std.tolist(),
        },
        "condition_response": {
            "lesion_to_nonlesion_ratio_median": float(response_ratio_tensor.median()),
            "fraction_ratio_gt_1": float((response_ratio_tensor > 1.0).float().mean()),
        },
        "decoded_support": {
            "true_low_support_mae_max": float(true_low_support_mae_tensor.max()),
            "generated_support_mae_median": float(generated_support_mae_tensor.median()),
            "generated_support_soft_dice_median": float(torch.tensor(generated_support_dice).median()),
            "shifted_support_mae_mean": float(shifted_support_mae_tensor.mean()),
            "registered_support_mae_limit": support_limit,
        },
        "montage_sha256": {name: sha256_file(path) for name, path in montage_paths.items()},
        "next_gate": "Human review must confirm global brain shape and reject artifacts before recording PASS.",
    }
    write_json(args.output_dir / "stage1_audit_summary.json", summary)
    (args.output_dir / "STAGE1_AUDIT_STATUS.txt").write_text(status + "\n", encoding="utf-8")
    print("[done] Stage 1 audit status=%s flags=%s -> %s" % (status, flags, args.output_dir), flush=True)


def parser() -> argparse.ArgumentParser:
    root = REPO_ROOT / "code/ultra/16c_multiscale_latent_diffusion"
    result = argparse.ArgumentParser(description="Audit the complete Stage 1 low16 validation generation panel.")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--sample-payload", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--dataset", type=Path, default=root / "dataset/step16c_multiscale_latents.pt")
    result.add_argument("--numeric-audit", type=Path, default=root / "audit/dataset_contract/audit_summary.json")
    result.add_argument("--support-gate", type=Path, default=root / "audit/dataset_contract/SUPPORT_VISUAL_GATE.json")
    result.add_argument("--support-montage", type=Path, default=root / "audit/dataset_contract/anatomical_support_train_only_montage.png")
    result.add_argument("--scale-summary", type=Path, default=root / "audit/decomposition_scale/scale_audit_summary.json")
    result.add_argument("--scale-metrics", type=Path, default=root / "audit/decomposition_scale/scale_audit_metrics.csv")
    result.add_argument("--scale-montage-sagittal", type=Path, default=root / "audit/decomposition_scale/scale_audit_sagittal.png")
    result.add_argument("--scale-montage-coronal", type=Path, default=root / "audit/decomposition_scale/scale_audit_coronal.png")
    result.add_argument("--scale-montage-axial", type=Path, default=root / "audit/decomposition_scale/scale_audit_axial.png")
    result.add_argument("--scale-gate", type=Path, default=root / "audit/decomposition_scale/SCALE_VISUAL_GATE.json")
    result.add_argument("--autoencoder-checkpoint", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt")
    result.add_argument("--autoencoder-implementation", type=Path, default=REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py")
    result.add_argument("--latent-path", type=Path, default=REPO_ROOT / "code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt")
    result.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return result


if __name__ == "__main__":
    audit(parser().parse_args())
