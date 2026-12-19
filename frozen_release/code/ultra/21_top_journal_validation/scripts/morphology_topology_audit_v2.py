from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

from common import load_manifest, load_volume, resolve_path, write_json
from morphology_topology_audit import METRICS, compare, euler_cubical, exposed_surface


def frozen_anatomical_support(
    image: np.ndarray,
    lesion: np.ndarray,
    threshold_fraction: float = 0.01,
    histogram_bins: int = 4096,
) -> np.ndarray:
    """Reproduce Step19B processed_image_anatomical_support_hist4096_v1."""
    image = np.asarray(image, dtype=np.float32)
    lesion = np.asarray(lesion, dtype=bool)
    finite = np.isfinite(image)
    finite_values = image[finite]
    nonzero = image[finite & (image != 0)]
    if not finite_values.size or not nonzero.size:
        raise RuntimeError("image has no finite non-zero signal")
    dynamic_range = float(finite_values.max() - finite_values.min())
    if not math.isfinite(dynamic_range) or dynamic_range <= 0:
        raise RuntimeError("image has invalid dynamic range")
    counts, edges = np.histogram(
        nonzero.astype(np.float64), bins=histogram_bins,
        range=(float(finite_values.min()), float(finite_values.max())),
    )
    mode_bin = int(np.argmax(counts))
    left, right = float(edges[mode_bin]), float(edges[mode_bin + 1])
    in_mode = nonzero[(nonzero >= left) & (nonzero <= right if mode_bin == histogram_bins - 1 else nonzero < right)]
    if not in_mode.size:
        raise RuntimeError("unable to estimate modal background")
    background = float(np.median(in_mode))
    tolerance = max(1e-8, dynamic_range * 1e-8)
    candidate = finite & (np.abs(image) > tolerance)
    candidate &= image > background + threshold_fraction * dynamic_range
    return candidate | lesion


def support_metrics(
    image: np.ndarray,
    affine: np.ndarray,
    lesion: np.ndarray,
    threshold_fraction: float,
    min_component: int,
) -> dict[str, float]:
    contract_support = frozen_anatomical_support(image, lesion, threshold_fraction)
    labels, _ = ndimage.label(contract_support, structure=np.ones((3, 3, 3), dtype=np.uint8))
    sizes = np.bincount(labels.ravel())[1:]
    if not sizes.size or sizes.max() == 0:
        raise RuntimeError("empty foreground support")
    largest = labels == int(np.argmax(sizes) + 1)
    spacing = np.linalg.norm(np.asarray(affine[:3, :3], dtype=np.float64), axis=0)
    spacing[spacing <= 0] = 1.0
    volume = float(largest.sum() * np.prod(spacing))
    surface = exposed_surface(largest, spacing)
    flipped = np.flip(largest, axis=0)
    symmetry = 2.0 * np.logical_and(largest, flipped).sum() / max(largest.sum() + flipped.sum(), 1)
    center = (np.asarray(largest.shape, dtype=np.float64) - 1.0) / 2.0
    center_of_mass = np.asarray(ndimage.center_of_mass(largest), dtype=np.float64)
    shift = float(np.linalg.norm(
        (center_of_mass - center) / np.maximum(np.asarray(largest.shape) - 1.0, 1.0)
    ))
    return {
        "support_volume_fraction": float(contract_support.mean()),
        "component_count_ge_min": float((sizes >= min_component).sum()),
        "largest_component_ratio": float(sizes.max() / max(contract_support.sum(), 1)),
        "euler_characteristic": float(euler_cubical(largest)),
        "surface_area_proxy": surface,
        "compactness": float(36.0 * math.pi * volume * volume / max(surface ** 3, 1e-12)),
        "left_right_symmetry_dice": float(symmetry),
        "center_of_mass_shift": shift,
    }


def measure(
    frame: pd.DataFrame,
    root: Path,
    kind: str,
    mask_column: str,
    threshold_fraction: float,
    min_component: int,
) -> pd.DataFrame:
    rows = []
    for index, row in frame.reset_index(drop=True).iterrows():
        image, affine = load_volume(resolve_path(row["image_path"], root))
        lesion, _ = load_volume(resolve_path(row[mask_column], root))
        if image.shape != lesion.shape:
            raise RuntimeError(f"image/mask shape mismatch for {row['subject_id']}")
        values: dict[str, Any] = support_metrics(
            image, affine, lesion > 0, threshold_fraction, min_component
        )
        values.update({
            "kind": kind,
            "subject_id": str(row["subject_id"]),
            "source_subject_id": str(row.get("source_subject_id", row["subject_id"])),
            "sample_id": str(row.get("sample_id", row["subject_id"])),
            "variant": str(row.get("variant", "")),
        })
        rows.append(values)
        print(f"[morphology-v2] {kind} {index + 1}/{len(frame)}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen-contract global support morphology/topology audit v2.")
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--reference-case-audit", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--branch", default="lesion_conditioned")
    parser.add_argument("--support-threshold-fraction", type=float, default=0.01)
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
        raise RuntimeError(f"expected 56 real train and 112 conditioned synthetic, got {len(real)}, {len(synthetic)}")
    real_metrics = measure(
        real, root, "real_train", "mask_path", args.support_threshold_fraction, args.min_component_voxels
    )
    synthetic_metrics = measure(
        synthetic, root, "synthetic", "annotation_path", args.support_threshold_fraction, args.min_component_voxels
    )
    reference = pd.read_csv(args.reference_case_audit, dtype={"subject_id": str})
    reference = reference[reference["split"] == "train"][["subject_id", "support_fraction_128"]]
    check = real_metrics.merge(reference, on="subject_id", validate="one_to_one")
    if len(check) != 56:
        raise RuntimeError("reference audit lacks the 56 train subjects")
    recompute_max_abs = float(np.max(np.abs(
        check["support_volume_fraction"].to_numpy(dtype=float)
        - check["support_fraction_128"].to_numpy(dtype=float)
    )))
    if recompute_max_abs > 1e-7:
        raise RuntimeError(f"frozen support recomputation mismatch: {recompute_max_abs}")
    comparison = compare(real_metrics, synthetic_metrics, args.bootstrap, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([real_metrics, synthetic_metrics], ignore_index=True).to_csv(
        args.out_dir / "MORPHOLOGY_CASE_METRICS.csv", index=False
    )
    comparison.to_csv(args.out_dir / "MORPHOLOGY_COMPARISON.csv", index=False)
    write_json(args.out_dir / "MORPHOLOGY_TOPOLOGY_AUDIT.json", {
        "status": "PASS_FROZEN_SUPPORT_CONTRACT_REQUIRES_ANATOMICAL_INTERPRETATION",
        "version": 2,
        "n_real_train": len(real),
        "n_synthetic": len(synthetic),
        "n_synthetic_sources": int(synthetic["source_subject_id"].nunique()),
        "analysis_unit": "source subject; two synthetic variants summarized by within-source median",
        "support_definition": "Step19B processed_image_anatomical_support_hist4096_v1; topology and shape on largest 26-connected component",
        "support_threshold_fraction": args.support_threshold_fraction,
        "real_support_contract_recompute_max_abs": recompute_max_abs,
        "metrics": METRICS,
        "bootstrap_repeats": args.bootstrap,
        "multiple_testing": "Holm adjustment across eight prespecified global-support metrics",
        "test_accessed": False,
        "segmentation_model_used": False,
        "supersedes": "step21_morphology_topology (invalid obsolete >-0.95 support rule)",
        "claim_boundary": "Global frozen-contract support audit only; not tissue/lesion segmentation, regional morphometry, or clinical utility.",
    })
    print("PASS_FROZEN_SUPPORT_CONTRACT_REQUIRES_ANATOMICAL_INTERPRETATION")


if __name__ == "__main__":
    main()
