#!/usr/bin/env python
"""Evaluate whether Step 10 lesion conditions change generated MRI in mask regions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

STEP8_DIR = Path(__file__).resolve().parents[1] / "step_8_3d_vae"
sys.path.insert(0, str(STEP8_DIR))

from train_3d_vae import center_crop_or_pad, read_nifti  # noqa: E402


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


def load_config(sample_dir: Path) -> dict[str, Any]:
    config_path = sample_dir / "sampling_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"sampling_config.json not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8-sig"))


def load_generated_images(sample_dir: Path) -> list[tuple[Path, np.ndarray]]:
    image_dir = sample_dir / "generated_mri"
    paths = sorted(image_dir.glob("*.nii.gz"))
    if not paths:
        raise FileNotFoundError(f"No generated .nii.gz files found under {image_dir}")
    return [(path, read_nifti(path).data.astype(np.float32)) for path in paths]


def load_condition_mask(condition_config: dict[str, Any], target_shape: tuple[int, int, int]) -> tuple[np.ndarray, dict[str, Any]]:
    metadata = condition_config.get("condition_metadata") or []
    if not metadata:
        raise RuntimeError("Condition directory has no condition_metadata.")
    row = metadata[0]
    mask_path_text = row.get("mask_path")
    if not mask_path_text:
        raise RuntimeError("Condition metadata does not contain mask_path.")
    mask_path = Path(mask_path_text)
    if not mask_path.exists():
        mask_path = Path.cwd() / mask_path
    if not mask_path.exists():
        raise FileNotFoundError(f"Condition mask not found: {mask_path_text}")
    mask = read_nifti(mask_path).data
    mask = center_crop_or_pad((mask > 0).astype(np.float32), target_shape) > 0
    return mask, row


def sample_metrics(arr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    finite = np.isfinite(arr)
    mask_region = mask & finite
    nonmask_region = (~mask) & finite
    if not mask_region.any():
        raise RuntimeError("Mask region is empty after crop/pad.")
    lesion_values = arr[mask_region]
    nonlesion_values = arr[nonmask_region]
    return {
        "mask_mean": float(lesion_values.mean()),
        "mask_std": float(lesion_values.std()),
        "nonmask_mean": float(nonlesion_values.mean()),
        "nonmask_std": float(nonlesion_values.std()),
        "mask_minus_nonmask": float(lesion_values.mean() - nonlesion_values.mean()),
        "abs_mask_minus_nonmask": float(abs(lesion_values.mean() - nonlesion_values.mean())),
        "global_mean": float(arr[finite].mean()),
        "global_std": float(arr[finite].std()),
    }


def summarize_values(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def group_summary(rows: list[dict[str, Any]], group: str) -> dict[str, Any]:
    selected = [row for row in rows if row["group"] == group]
    return {
        "n": len(selected),
        "mask_mean": summarize_values([row["mask_mean"] for row in selected]),
        "nonmask_mean": summarize_values([row["nonmask_mean"] for row in selected]),
        "mask_minus_nonmask": summarize_values([row["mask_minus_nonmask"] for row in selected]),
        "abs_mask_minus_nonmask": summarize_values([row["abs_mask_minus_nonmask"] for row in selected]),
        "global_mean": summarize_values([row["global_mean"] for row in selected]),
    }


def voxelwise_std(images: list[np.ndarray], mask: np.ndarray) -> dict[str, float]:
    stack = np.stack(images, axis=0)
    std_map = stack.std(axis=0)
    return {
        "global_voxelwise_std_mean": float(std_map.mean()),
        "mask_voxelwise_std_mean": float(std_map[mask].mean()),
        "nonmask_voxelwise_std_mean": float(std_map[~mask].mean()),
    }


def plot_condition_comparison(
    condition_name: str,
    condition_rows: list[dict[str, Any]],
    zero_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    metrics = ["mask_mean", "nonmask_mean", "mask_minus_nonmask", "abs_mask_minus_nonmask"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4), dpi=160)
    for ax, metric in zip(axes, metrics):
        data = [
            [row[metric] for row in condition_rows],
            [row[metric] for row in zero_rows],
        ]
        ax.boxplot(data, labels=["conditioned", "zero"])
        ax.scatter(np.ones(len(data[0])), data[0], alpha=0.55, s=18)
        ax.scatter(np.ones(len(data[1])) * 2, data[1], alpha=0.55, s=18)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(condition_name)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_mean_difference(
    condition_name: str,
    condition_images: list[np.ndarray],
    zero_images: list[np.ndarray],
    mask: np.ndarray,
    output_path: Path,
) -> None:
    cond_mean = np.stack(condition_images, axis=0).mean(axis=0)
    zero_mean = np.stack(zero_images, axis=0).mean(axis=0)
    diff = cond_mean - zero_mean
    z = int(np.argmax(mask.sum(axis=(0, 1)))) if mask.sum() > 0 else cond_mean.shape[2] // 2
    cond_slice = cond_mean[:, :, z]
    zero_slice = zero_mean[:, :, z]
    diff_slice = diff[:, :, z]
    mask_slice = mask[:, :, z]
    lo, hi = np.percentile(np.concatenate([cond_slice.ravel(), zero_slice.ravel()]), [1, 99])
    diff_lim = float(np.percentile(np.abs(diff_slice), 99))
    diff_lim = max(diff_lim, 1e-3)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4), dpi=160)
    axes[0].imshow(np.rot90(cond_slice), cmap="gray", vmin=lo, vmax=hi)
    axes[0].imshow(np.ma.masked_where(np.rot90(mask_slice) <= 0, np.rot90(mask_slice)), cmap="Reds", alpha=0.3)
    axes[0].set_title("conditioned mean")
    axes[1].imshow(np.rot90(zero_slice), cmap="gray", vmin=lo, vmax=hi)
    axes[1].imshow(np.ma.masked_where(np.rot90(mask_slice) <= 0, np.rot90(mask_slice)), cmap="Reds", alpha=0.3)
    axes[1].set_title("zero mean")
    im = axes[2].imshow(np.rot90(diff_slice), cmap="coolwarm", vmin=-diff_lim, vmax=diff_lim)
    axes[2].imshow(np.ma.masked_where(np.rot90(mask_slice) <= 0, np.rot90(mask_slice)), cmap="Reds", alpha=0.2)
    axes[2].set_title("conditioned - zero")
    axes[3].imshow(np.rot90(mask_slice), cmap="Reds", vmin=0, vmax=1)
    axes[3].set_title("condition mask")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle(f"{condition_name} | z={z}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_condition_dir(condition_dir: Path, zero_dir: Path, output_dir: Path) -> dict[str, Any]:
    condition_config = load_config(condition_dir)
    zero_config = load_config(zero_dir)
    condition_items = load_generated_images(condition_dir)
    zero_items = load_generated_images(zero_dir)
    target_shape = condition_items[0][1].shape
    mask, condition_meta = load_condition_mask(condition_config, target_shape)
    condition_name = condition_dir.name

    rows: list[dict[str, Any]] = []
    for group, items in [("conditioned", condition_items), ("zero", zero_items)]:
        for sample_index, (path, arr) in enumerate(items):
            row = {
                "condition_name": condition_name,
                "group": group,
                "sample_index": sample_index,
                "sample_path": str(path).replace("\\", "/"),
                "subject_id": condition_meta.get("subject_id", ""),
                "condition_index": condition_meta.get("condition_index", ""),
                "lesion_fraction_image": condition_meta.get("lesion_fraction_image", ""),
                "condition_nonzero_voxels": condition_meta.get("condition_nonzero_voxels", ""),
            }
            row.update(sample_metrics(arr, mask))
            rows.append(row)

    condition_images = [arr for _, arr in condition_items]
    zero_images = [arr for _, arr in zero_items]
    condition_rows = [row for row in rows if row["group"] == "conditioned"]
    zero_rows = [row for row in rows if row["group"] == "zero"]

    figures_dir = output_dir / "figures"
    plot_condition_comparison(condition_name, condition_rows, zero_rows, figures_dir / f"{condition_name}_boxplots.png")
    plot_mean_difference(condition_name, condition_images, zero_images, mask, figures_dir / f"{condition_name}_mean_difference.png")

    summary = {
        "condition_name": condition_name,
        "condition_dir": condition_dir,
        "zero_dir": zero_dir,
        "subject_id": condition_meta.get("subject_id"),
        "condition_index": condition_meta.get("condition_index"),
        "mask_fraction": float(mask.mean()),
        "conditioned": group_summary(rows, "conditioned"),
        "zero": group_summary(rows, "zero"),
        "conditioned_diversity": voxelwise_std(condition_images, mask),
        "zero_diversity": voxelwise_std(zero_images, mask),
        "delta_conditioned_minus_zero": {
            "mask_minus_nonmask_mean": float(
                np.mean([row["mask_minus_nonmask"] for row in condition_rows])
                - np.mean([row["mask_minus_nonmask"] for row in zero_rows])
            ),
            "abs_mask_minus_nonmask_mean": float(
                np.mean([row["abs_mask_minus_nonmask"] for row in condition_rows])
                - np.mean([row["abs_mask_minus_nonmask"] for row in zero_rows])
            ),
            "mask_mean": float(
                np.mean([row["mask_mean"] for row in condition_rows])
                - np.mean([row["mask_mean"] for row in zero_rows])
            ),
        },
    }
    write_csv(output_dir / f"{condition_name}_sample_metrics.csv", rows)
    write_json(output_dir / f"{condition_name}_summary.json", summary)
    return summary


def write_report(output_dir: Path, summaries: list[dict[str, Any]], args: argparse.Namespace) -> None:
    lines = [
        "# Step 10 Condition Effect Evaluation",
        "",
        f"- generated_at: {datetime.now().isoformat(timespec='seconds')}",
        f"- zero_dir: `{args.zero_dir}`",
        "",
        "## Summary",
        "",
    ]
    for summary in summaries:
        delta = summary["delta_conditioned_minus_zero"]
        cond = summary["conditioned"]
        zero = summary["zero"]
        lines.extend(
            [
                f"### {summary['condition_name']}",
                "",
                f"- subject_id: `{summary.get('subject_id')}`",
                f"- condition_index: `{summary.get('condition_index')}`",
                f"- mask_fraction: {summary['mask_fraction']:.6f}",
                f"- conditioned mask_minus_nonmask mean: {cond['mask_minus_nonmask']['mean']:.6f}",
                f"- zero mask_minus_nonmask mean: {zero['mask_minus_nonmask']['mean']:.6f}",
                f"- delta conditioned-zero contrast: {delta['mask_minus_nonmask_mean']:.6f}",
                f"- conditioned abs contrast mean: {cond['abs_mask_minus_nonmask']['mean']:.6f}",
                f"- zero abs contrast mean: {zero['abs_mask_minus_nonmask']['mean']:.6f}",
                f"- conditioned voxelwise std mean: {summary['conditioned_diversity']['global_voxelwise_std_mean']:.6f}",
                f"- zero voxelwise std mean: {summary['zero_diversity']['global_voxelwise_std_mean']:.6f}",
                "",
            ]
        )
    lines.extend(
        [
            "## Interpretation",
            "",
            "This report compares generated samples with lesion conditioning against zero-condition samples under the same lesion mask region.",
            "A nonzero delta in mask/non-mask contrast suggests that the lesion condition changes image statistics in the target region.",
            "This is a necessary but not sufficient test for clinically accurate lesion controllability; visual QC and downstream lesion-focused metrics are still required.",
            "",
        ]
    )
    (output_dir / "condition_effect_report.md").write_text("\n".join(lines), encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Step 10 conditioned samples against zero-condition controls.")
    parser.add_argument("--condition-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--zero-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("code/step_10_lesion_conditioned_latent_diffusion/outputs/evaluation"),
    )
    parser.add_argument("--run-name", type=str, default="condition_effect")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    run_dir = args.output_dir / f"{args.run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summaries = [evaluate_condition_dir(condition_dir, args.zero_dir, run_dir) for condition_dir in args.condition_dirs]
    write_json(run_dir / "condition_effect_summary.json", {"summaries": summaries, "args": vars(args)})
    write_report(run_dir, summaries, args)
    print(f"[done] condition effect evaluation: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
