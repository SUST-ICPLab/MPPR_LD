from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from common import load_manifest, load_volume, pooled_features, resolve_path, sha256_file, write_json
from stat_metrics import auc_lower_is_positive, percentile_ci


def load_proxy(frame: pd.DataFrame, root: Path, size: int) -> np.ndarray:
    return np.asarray([
        pooled_features(load_volume(resolve_path(path, root))[0], size)
        for path in frame["image_path"]
    ], dtype=np.float64)


def standardize(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return [(value - mean) / scale for value in (train,) + others]


def learned_features(path: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    payload = np.load(path)
    real = pd.DataFrame({
        "subject_id": payload["real_subject_ids"].astype(str),
        "split": payload["real_splits"].astype(str),
    })
    synthetic = pd.DataFrame({
        "subject_id": payload["synthetic_subject_ids"].astype(str),
        "source_subject_id": payload["synthetic_source_ids"].astype(str),
        "sample_id": payload["synthetic_sample_ids"].astype(str),
    })
    return real, np.asarray(payload["real_features"], dtype=np.float64), synthetic, np.asarray(payload["synthetic_features"], dtype=np.float64)


def audit_space(
    name: str,
    real: pd.DataFrame,
    real_features: np.ndarray,
    synthetic: pd.DataFrame,
    synthetic_features: np.ndarray,
    repeats: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    train_indices = np.flatnonzero(real["split"].to_numpy() == "train")
    val_indices = np.flatnonzero(real["split"].to_numpy() == "val")
    train, val = real_features[train_indices], real_features[val_indices]
    train_ids = real.iloc[train_indices]["subject_id"].astype(str).to_numpy()
    val_ids = real.iloc[val_indices]["subject_id"].astype(str).to_numpy()
    source_ids = synthetic["source_subject_id"].astype(str).to_numpy()
    train_lookup = {subject: index for index, subject in enumerate(train_ids)}
    if any(source not in train_lookup for source in source_ids):
        raise RuntimeError(f"{name}: synthetic source absent from train split")
    syn_train = cdist(synthetic_features, train)
    syn_val = cdist(synthetic_features, val)
    source_index = np.asarray([train_lookup[source] for source in source_ids])
    source_distance = syn_train[np.arange(len(synthetic)), source_index]
    other = syn_train.copy()
    other[np.arange(len(synthetic)), source_index] = np.inf
    nearest_other = other.min(axis=1)
    nearest_train_index = syn_train.argmin(axis=1)
    nearest_val_index = syn_val.argmin(axis=1)
    source_is_nearest = nearest_train_index == source_index

    matched_size = len(val)
    rng = np.random.default_rng(seed)
    matched_train_medians, val_medians, aucs = [], [], []
    for _ in range(repeats):
        matched = np.empty(len(synthetic_features), dtype=np.float64)
        for row, source_position in enumerate(source_index):
            eligible = np.delete(np.arange(len(train)), source_position)
            subset = rng.choice(eligible, size=matched_size, replace=False)
            matched[row] = syn_train[row, subset].min()
        val_nearest = syn_val.min(axis=1)
        matched_train_medians.append(float(np.median(matched)))
        val_medians.append(float(np.median(val_nearest)))
        aucs.append(auc_lower_is_positive(matched, val_nearest))

    rows = pd.DataFrame({
        "feature_space": name,
        "sample_id": synthetic["sample_id"].astype(str),
        "source_subject_id": source_ids,
        "source_train_distance": source_distance,
        "nearest_non_source_train_distance": nearest_other,
        "nearest_val_distance": syn_val.min(axis=1),
        "nearest_train_subject_id": train_ids[nearest_train_index],
        "nearest_val_subject_id": val_ids[nearest_val_index],
        "source_is_nearest_train": source_is_nearest.astype(int),
    })
    payload = {
        "feature_space": name,
        "n_synthetic": len(synthetic_features),
        "n_train": len(train),
        "n_val": len(val),
        "source_distance_median": float(np.median(source_distance)),
        "nearest_non_source_train_distance_median": float(np.median(nearest_other)),
        "nearest_val_distance_median": float(np.median(syn_val.min(axis=1))),
        "source_to_other_distance_ratio_median": float(np.median(source_distance / np.maximum(nearest_other, 1e-12))),
        "source_is_nearest_train_fraction": float(source_is_nearest.mean()),
        "matched_train_subset_size": matched_size,
        "matched_non_source_train_nearest_median_ci95": percentile_ci(matched_train_medians),
        "validation_nearest_median_ci95": percentile_ci(val_medians),
        "matched_distance_attack_auc_median": float(np.median(aucs)),
        "matched_distance_attack_auc_ci95": percentile_ci(aucs),
    }
    return payload, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Internal train-vs-validation nearest-neighbor privacy screening.")
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--learned-features", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--branch", default="lesion_conditioned")
    parser.add_argument("--proxy-size", type=int, default=8)
    parser.add_argument("--subsample-repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260804)
    args = parser.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    real = load_manifest(args.real_manifest)
    synthetic = load_manifest(args.synthetic_manifest)
    synthetic = synthetic[synthetic.get("branch", "") == args.branch].copy().reset_index(drop=True)
    if set(real["split"]) != {"train", "val"} or (real["split"] == "train").sum() != 56 or (real["split"] == "val").sum() != 10:
        raise RuntimeError("privacy screen requires exactly 56 train + 10 val and forbids test")
    if len(synthetic) != 112 or synthetic["source_subject_id"].nunique() != 56:
        raise RuntimeError("privacy screen requires 112 conditioned variants from 56 train sources")

    train_frame = real[real["split"] == "train"]
    val_frame = real[real["split"] == "val"]
    proxy_train = load_proxy(train_frame, root, args.proxy_size)
    proxy_val = load_proxy(val_frame, root, args.proxy_size)
    proxy_synthetic = load_proxy(synthetic, root, args.proxy_size)
    proxy_train, proxy_val, proxy_synthetic = standardize(proxy_train, proxy_val, proxy_synthetic)
    proxy_real = pd.concat([train_frame, val_frame], ignore_index=True)
    proxy_features = np.vstack([proxy_train, proxy_val])

    learned_real, learned_real_features, learned_synthetic, learned_synthetic_features = learned_features(args.learned_features)
    expected_samples = synthetic["sample_id"].astype(str).tolist()
    lookup = {sample: index for index, sample in enumerate(learned_synthetic["sample_id"].astype(str))}
    if set(expected_samples) != set(lookup):
        raise RuntimeError("learned feature archive and synthetic manifest contain different sample IDs")
    learned_order = np.asarray([lookup[sample] for sample in expected_samples])
    learned_synthetic = learned_synthetic.iloc[learned_order].reset_index(drop=True)
    learned_synthetic_features = learned_synthetic_features[learned_order]

    spaces, tables = [], []
    for offset, values in enumerate([
        ("pooled_voxel_proxy", proxy_real, proxy_features, synthetic, proxy_synthetic),
        ("frozen_medical_ae", learned_real, learned_real_features, learned_synthetic, learned_synthetic_features),
    ]):
        payload, table = audit_space(*values, args.subsample_repeats, args.seed + offset)
        spaces.append(payload)
        tables.append(table)
    exact_hash_matches = 0
    if "image_sha256" in synthetic and "image_sha256" in real:
        exact_hash_matches = int(synthetic["image_sha256"].isin(set(real["image_sha256"])).sum())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(args.out_dir / "INTERNAL_PRIVACY_NEAREST_NEIGHBOR.csv", index=False)
    write_json(args.out_dir / "INTERNAL_PRIVACY_AUDIT.json", {
        "status": "PASS_INTERNAL_SCREEN_REQUIRES_PRIVACY_INTERPRETATION",
        "real_manifest_sha256": sha256_file(args.real_manifest),
        "learned_features_sha256": sha256_file(args.learned_features),
        "exact_image_hash_matches": exact_hash_matches,
        "feature_spaces": spaces,
        "subsample_repeats": args.subsample_repeats,
        "test_accessed": False,
        "external_data_used": False,
        "claim_boundary": "This is an internal memorization screen, not a formal membership-inference benchmark or differential-privacy guarantee. Generated samples exist only for train sources, so heldout-conditioned attack calibration is unavailable. Train subsets exclude the known source and are size-matched to validation.",
    })
    print("PASS_INTERNAL_SCREEN_REQUIRES_PRIVACY_INTERPRETATION")


if __name__ == "__main__":
    main()
