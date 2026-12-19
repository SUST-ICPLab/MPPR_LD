from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import wilcoxon, wasserstein_distance

from common import load_manifest, load_volume, resolve_path, write_json
from stat_metrics import percentile_ci


METRICS = [
    "support_volume_fraction",
    "component_count_ge_min",
    "largest_component_ratio",
    "euler_characteristic",
    "surface_area_proxy",
    "compactness",
    "left_right_symmetry_dice",
    "center_of_mass_shift",
]


def normalize_minus_one_to_one(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    finite = array[np.isfinite(array)]
    if not finite.size:
        return np.full_like(array, -1.0)
    lo, hi = np.percentile(finite, [1.0, 99.0])
    if hi <= lo:
        return np.full_like(array, -1.0)
    safe = np.nan_to_num(array, nan=float(lo), posinf=float(hi), neginf=float(lo))
    return (np.clip(safe, lo, hi) - lo) / (hi - lo) * 2.0 - 1.0


def euler_cubical(mask: np.ndarray) -> int:
    mask = np.asarray(mask, dtype=bool)
    nx, ny, nz = mask.shape
    cubes = int(mask.sum())
    faces = 0
    for axis in range(3):
        faces += int(np.take(mask, 0, axis=axis).sum() + np.take(mask, -1, axis=axis).sum())
        left = np.take(mask, np.arange(mask.shape[axis] - 1), axis=axis)
        right = np.take(mask, np.arange(1, mask.shape[axis]), axis=axis)
        faces += int(np.logical_or(left, right).sum())

    pyz = np.pad(mask, ((0, 0), (1, 1), (1, 1)))
    edges_x = pyz[:, : ny + 1, : nz + 1] | pyz[:, 1 : ny + 2, : nz + 1]
    edges_x |= pyz[:, : ny + 1, 1 : nz + 2] | pyz[:, 1 : ny + 2, 1 : nz + 2]
    pxz = np.pad(mask, ((1, 1), (0, 0), (1, 1)))
    edges_y = pxz[: nx + 1, :, : nz + 1] | pxz[1 : nx + 2, :, : nz + 1]
    edges_y |= pxz[: nx + 1, :, 1 : nz + 2] | pxz[1 : nx + 2, :, 1 : nz + 2]
    pxy = np.pad(mask, ((1, 1), (1, 1), (0, 0)))
    edges_z = pxy[: nx + 1, : ny + 1, :] | pxy[1 : nx + 2, : ny + 1, :]
    edges_z |= pxy[: nx + 1, 1 : ny + 2, :] | pxy[1 : nx + 2, 1 : ny + 2, :]
    edges = int(edges_x.sum() + edges_y.sum() + edges_z.sum())

    padded = np.pad(mask, 1)
    vertices = np.zeros((nx + 1, ny + 1, nz + 1), dtype=bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                vertices |= padded[dx : dx + nx + 1, dy : dy + ny + 1, dz : dz + nz + 1]
    return int(vertices.sum() - edges + faces - cubes)


def exposed_surface(mask: np.ndarray, spacing: np.ndarray) -> float:
    padded = np.pad(mask.astype(np.int8), 1)
    areas = [spacing[1] * spacing[2], spacing[0] * spacing[2], spacing[0] * spacing[1]]
    return float(sum(np.abs(np.diff(padded, axis=axis)).sum() * areas[axis] for axis in range(3)))


def support_metrics(array: np.ndarray, affine: np.ndarray, threshold: float, min_component: int) -> dict[str, float]:
    normalized = normalize_minus_one_to_one(array)
    candidate = normalized > threshold
    labels, count = ndimage.label(candidate, structure=np.ones((3, 3, 3), dtype=np.uint8))
    sizes = np.bincount(labels.ravel())[1:]
    eligible = sizes[sizes >= min_component]
    component_count = int(len(eligible))
    if not sizes.size or sizes.max() == 0:
        raise RuntimeError("empty foreground support")
    largest_label = int(np.argmax(sizes) + 1)
    largest = labels == largest_label
    support = ndimage.binary_fill_holes(largest)
    spacing = np.linalg.norm(np.asarray(affine[:3, :3], dtype=np.float64), axis=0)
    spacing[spacing <= 0] = 1.0
    volume = float(support.sum() * np.prod(spacing))
    surface = exposed_surface(support, spacing)
    flipped = np.flip(support, axis=0)
    symmetry = 2.0 * np.logical_and(support, flipped).sum() / max(support.sum() + flipped.sum(), 1)
    center = (np.asarray(support.shape, dtype=np.float64) - 1.0) / 2.0
    com = np.asarray(ndimage.center_of_mass(support), dtype=np.float64)
    shift = float(np.linalg.norm((com - center) / np.maximum(np.asarray(support.shape) - 1.0, 1.0)))
    compactness = 36.0 * math.pi * volume * volume / max(surface ** 3, 1e-12)
    return {
        "support_volume_fraction": float(support.mean()),
        "component_count_ge_min": float(component_count),
        "largest_component_ratio": float(sizes.max() / max(candidate.sum(), 1)),
        "euler_characteristic": float(euler_cubical(support)),
        "surface_area_proxy": surface,
        "compactness": float(compactness),
        "left_right_symmetry_dice": float(symmetry),
        "center_of_mass_shift": shift,
    }


def measure(frame: pd.DataFrame, root: Path, kind: str, threshold: float, min_component: int) -> pd.DataFrame:
    rows = []
    for index, row in frame.reset_index(drop=True).iterrows():
        image, affine = load_volume(resolve_path(row["image_path"], root))
        values: dict[str, Any] = support_metrics(image, affine, threshold, min_component)
        values.update({
            "kind": kind,
            "subject_id": str(row["subject_id"]),
            "source_subject_id": str(row.get("source_subject_id", row["subject_id"])),
            "sample_id": str(row.get("sample_id", row["subject_id"])),
            "variant": str(row.get("variant", "")),
        })
        rows.append(values)
        print(f"[morphology] {kind} {index + 1}/{len(frame)}", flush=True)
    return pd.DataFrame(rows)


def holm_adjust(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=np.float64)
    running = 0.0
    total = len(pvalues)
    for rank, index in enumerate(order):
        running = max(running, (total - rank) * pvalues[index])
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def compare(real: pd.DataFrame, synthetic: pd.DataFrame, repeats: int, seed: int) -> pd.DataFrame:
    synthetic_sources = synthetic.groupby("source_subject_id", as_index=False)[METRICS].median()
    paired = real.merge(synthetic_sources, left_on="subject_id", right_on="source_subject_id", suffixes=("_real", "_synthetic"))
    if len(paired) != 56:
        raise RuntimeError(f"expected 56 paired source clusters, got {len(paired)}")
    rng = np.random.default_rng(seed)
    rows = []
    for metric in METRICS:
        a = paired[f"{metric}_real"].to_numpy(dtype=float)
        b = paired[f"{metric}_synthetic"].to_numpy(dtype=float)
        delta = b - a
        boot = [float(np.median(delta[rng.integers(0, len(delta), len(delta))])) for _ in range(repeats)]
        try:
            pvalue = float(wilcoxon(delta, alternative="two-sided").pvalue)
        except ValueError:
            pvalue = 1.0
        pooled_sd = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
        rows.append({
            "metric": metric,
            "real_median": float(np.median(a)),
            "synthetic_source_median": float(np.median(b)),
            "paired_median_difference": float(np.median(delta)),
            "paired_median_difference_ci95_low": percentile_ci(boot)[0],
            "paired_median_difference_ci95_high": percentile_ci(boot)[1],
            "wasserstein_distance": float(wasserstein_distance(a, b)),
            "standardized_mean_difference": float((b.mean() - a.mean()) / pooled_sd) if pooled_sd > 0 else 0.0,
            "wilcoxon_p": pvalue,
        })
    adjusted = holm_adjust([row["wilcoxon_p"] for row in rows])
    for row, value in zip(rows, adjusted):
        row["holm_adjusted_p"] = value
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Global foreground morphology/topology audit without segmentation training.")
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--branch", default="lesion_conditioned")
    parser.add_argument("--support-threshold", type=float, default=-0.95)
    parser.add_argument("--min-component-voxels", type=int, default=64)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260804)
    args = parser.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    real = load_manifest(args.real_manifest)
    if set(real["split"]) - {"train", "val"}:
        raise RuntimeError("test rows are forbidden")
    real = real[real["split"] == "train"].copy()
    synthetic = load_manifest(args.synthetic_manifest)
    synthetic = synthetic[synthetic.get("branch", "") == args.branch].copy()
    if len(real) != 56 or len(synthetic) != 112:
        raise RuntimeError(f"expected 56 train real and 112 conditioned synthetic, got {len(real)}, {len(synthetic)}")
    real_metrics = measure(real, root, "real_train", args.support_threshold, args.min_component_voxels)
    synthetic_metrics = measure(synthetic, root, "synthetic", args.support_threshold, args.min_component_voxels)
    comparison = compare(real_metrics, synthetic_metrics, args.bootstrap, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([real_metrics, synthetic_metrics], ignore_index=True).to_csv(args.out_dir / "MORPHOLOGY_CASE_METRICS.csv", index=False)
    comparison.to_csv(args.out_dir / "MORPHOLOGY_COMPARISON.csv", index=False)
    write_json(args.out_dir / "MORPHOLOGY_TOPOLOGY_AUDIT.json", {
        "status": "PASS_GLOBAL_SUPPORT_AUDIT_REQUIRES_ANATOMICAL_INTERPRETATION",
        "n_real_train": len(real),
        "n_synthetic": len(synthetic),
        "n_synthetic_sources": int(synthetic["source_subject_id"].nunique()),
        "analysis_unit": "source subject; two synthetic variants summarized by within-source median",
        "support_definition": f"per-volume 1st/99th percentile normalization; candidate > {args.support_threshold}; largest 26-connected component; holes filled",
        "metrics": METRICS,
        "bootstrap_repeats": args.bootstrap,
        "multiple_testing": "Holm adjustment across eight prespecified global-support metrics",
        "test_accessed": False,
        "segmentation_model_used": False,
        "claim_boundary": "This evaluates global image foreground/support morphology only. It is not tissue segmentation, lesion segmentation, cortical/ventricular morphometry, or clinical utility.",
    })
    print("PASS_GLOBAL_SUPPORT_AUDIT_REQUIRES_ANATOMICAL_INTERPRETATION")


if __name__ == "__main__":
    main()
