from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

from common import load_manifest, load_volume, relative_or_absolute, resolve_path, sha256_file, write_json
from stat_metrics import diversity, fid, kid, percentile_ci, prdc, rbf_mmd


REPO_ROOT = Path(__file__).resolve().parents[4]
AE_SCRIPT = REPO_ROOT / "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py"
if str(AE_SCRIPT.parent) not in sys.path:
    sys.path.insert(0, str(AE_SCRIPT.parent))

from train_highres_autoencoder import HighResAutoencoder  # noqa: E402


def torch_load_compatible(path: Path, device: torch.device) -> Any:
    import pathlib

    original_posix, original_windows = pathlib.PosixPath, pathlib.WindowsPath
    try:
        if os.name == "nt":
            pathlib.PosixPath = pathlib.WindowsPath
        else:
            pathlib.WindowsPath = pathlib.PosixPath
        try:
            return torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=device)
    finally:
        pathlib.PosixPath, pathlib.WindowsPath = original_posix, original_windows


def normalize_for_ae(array: np.ndarray, low: float, high: float, shape: tuple[int, int, int]) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    finite = array[np.isfinite(array)]
    if not finite.size:
        normalized = np.zeros_like(array)
    else:
        lo, hi = np.percentile(finite, [low, high])
        if hi <= lo or not np.isfinite(hi - lo):
            normalized = np.zeros_like(array)
        else:
            safe = np.nan_to_num(array, nan=float(lo), posinf=float(hi), neginf=float(lo))
            normalized = (np.clip(safe, lo, hi) - lo) / (hi - lo) * 2.0 - 1.0
    result = np.full(shape, -1.0, dtype=np.float32)
    source_slices, target_slices = [], []
    for source_size, target_size in zip(normalized.shape, shape):
        if source_size >= target_size:
            start = (source_size - target_size) // 2
            source_slices.append(slice(start, start + target_size))
            target_slices.append(slice(0, target_size))
        else:
            start = (target_size - source_size) // 2
            source_slices.append(slice(0, source_size))
            target_slices.append(slice(start, start + source_size))
    result[tuple(target_slices)] = normalized[tuple(source_slices)]
    return result


def encode_manifest(
    frame: pd.DataFrame,
    model: HighResAutoencoder,
    root: Path,
    device: torch.device,
    shape: tuple[int, int, int],
    low: float,
    high: float,
) -> np.ndarray:
    values: list[np.ndarray] = []
    with torch.inference_mode():
        for index, row in frame.reset_index(drop=True).iterrows():
            array, _ = load_volume(resolve_path(row["image_path"], root))
            normalized = normalize_for_ae(array, low, high, shape)
            tensor = torch.from_numpy(normalized[None, None]).to(device=device, dtype=torch.float32)
            mu, _ = model.encode(tensor)
            pooled = functional.adaptive_avg_pool3d(mu, output_size=(4, 4, 4)).flatten(1)
            flat = mu.flatten(2)
            summary = torch.cat([
                flat.mean(2), flat.std(2, unbiased=False),
                torch.quantile(flat, 0.05, dim=2), torch.quantile(flat, 0.50, dim=2),
                torch.quantile(flat, 0.95, dim=2),
            ], dim=1)
            values.append(torch.cat([pooled, summary], dim=1).cpu().numpy()[0])
            print(f"[encode] {index + 1}/{len(frame)} {row['subject_id']}", flush=True)
    return np.asarray(values, dtype=np.float64)


def fit_real_projection(real_train: np.ndarray, all_values: list[np.ndarray], components: int) -> list[np.ndarray]:
    mean = real_train.mean(axis=0)
    scale = real_train.std(axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = [(value - mean) / scale for value in all_values]
    _, _, vt = np.linalg.svd(standardized[0], full_matrices=False)
    count = min(components, len(real_train) - 1, vt.shape[0])
    basis = vt[:count].T
    return [value @ basis for value in standardized]


def source_centroids(frame: pd.DataFrame, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    temp = frame.copy()
    temp["_row"] = np.arange(len(temp))
    ids, values = [], []
    for source, group in temp.groupby("source_subject_id", sort=True):
        ids.append(str(source))
        values.append(features[group["_row"].astype(int).to_numpy()].mean(axis=0))
    return np.asarray(ids), np.asarray(values, dtype=np.float64)


def metric_set(real: np.ndarray, synthetic: np.ndarray, nearest_k: int) -> dict[str, Any]:
    real_div, synthetic_div = diversity(real), diversity(synthetic)
    return {
        "fid3d": fid(real, synthetic),
        "kid3d": kid(real, synthetic),
        "mmd_rbf": rbf_mmd(real, synthetic),
        **prdc(real, synthetic, nearest_k),
        "real_diversity_median": real_div,
        "synthetic_diversity_median": synthetic_div,
        "synthetic_to_real_diversity_ratio": synthetic_div / real_div if real_div > 0 else None,
    }


def bootstrap_metrics(real: np.ndarray, synthetic: np.ndarray, repeats: int, seed: int) -> dict[str, list[float | None]]:
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {name: [] for name in ("fid3d", "kid3d", "mmd_rbf", "diversity_ratio")}
    for iteration in range(repeats):
        indices = rng.integers(0, len(real), size=len(real))
        a, b = real[indices], synthetic[indices]
        real_div, synthetic_div = diversity(a), diversity(b)
        values["fid3d"].append(fid(a, b))
        values["kid3d"].append(kid(a, b))
        values["mmd_rbf"].append(rbf_mmd(a, b))
        values["diversity_ratio"].append(synthetic_div / real_div if real_div > 0 else np.nan)
        if (iteration + 1) % 100 == 0:
            print(f"[bootstrap] {iteration + 1}/{repeats}", flush=True)
    return {name + "_ci95": percentile_ci(result) for name, result in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen 3D ADC autoencoder distribution sensitivity analysis.")
    parser.add_argument("--real-manifest", type=Path, required=True)
    parser.add_argument("--synthetic-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--branch", default="lesion_conditioned")
    parser.add_argument("--pca-components", type=int, default=32)
    parser.add_argument("--nearest-k", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260804)
    args = parser.parse_args()
    root, device = args.root, torch.device(args.device)
    real = load_manifest(args.real_manifest)
    synthetic = load_manifest(args.synthetic_manifest)
    if set(real.get("split", pd.Series(dtype=str))) - {"train", "val"}:
        raise RuntimeError("real manifest may contain only train and val; test is forbidden")
    if "test_used" in synthetic and synthetic["test_used"].astype(str).str.lower().isin(["1", "true"]).any():
        raise RuntimeError("synthetic manifest indicates test use")
    synthetic = synthetic[synthetic.get("branch", "") == args.branch].copy().reset_index(drop=True)
    train = real[real["split"] == "train"].copy().reset_index(drop=True)
    val = real[real["split"] == "val"].copy().reset_index(drop=True)
    if len(train) != 56 or len(val) != 10:
        raise RuntimeError(f"expected 56 train and 10 val, got {len(train)} and {len(val)}")
    counts = synthetic.groupby("source_subject_id").size()
    if len(counts) != 56 or not counts.eq(2).all():
        raise RuntimeError("primary analysis requires exactly two variants for each of 56 sources")

    checkpoint = torch_load_compatible(args.checkpoint, device)
    config = checkpoint.get("model_config") or {}
    required = {"input_shape", "base_channels", "latent_channels", "spatial_downsample"}
    if required - set(config):
        raise RuntimeError(f"checkpoint model_config missing {sorted(required - set(config))}")
    shape = tuple(int(value) for value in config["input_shape"])
    model = HighResAutoencoder(shape, int(config["base_channels"]), int(config["latent_channels"]), int(config["spatial_downsample"])).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    training_config = checkpoint.get("config") or {}
    low, high = float(training_config.get("percentile_low", 1.0)), float(training_config.get("percentile_high", 99.0))

    train_raw = encode_manifest(train, model, root, device, shape, low, high)
    val_raw = encode_manifest(val, model, root, device, shape, low, high)
    synthetic_raw = encode_manifest(synthetic, model, root, device, shape, low, high)
    train_features, val_features, synthetic_features = fit_real_projection(
        train_raw, [train_raw, val_raw, synthetic_raw], args.pca_components
    )
    source_ids, centroids = source_centroids(synthetic, synthetic_features)
    train_map = {str(subject): index for index, subject in enumerate(train["subject_id"])}
    if set(source_ids) != set(train_map):
        raise RuntimeError("synthetic sources do not exactly match the 56 real training subjects")
    ordered_real = np.asarray([train_features[train_map[source]] for source in source_ids])
    primary = metric_set(ordered_real, centroids, args.nearest_k)
    secondary = metric_set(train_features, synthetic_features, args.nearest_k)
    intervals = bootstrap_metrics(ordered_real, centroids, args.bootstrap, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "MEDICAL_ENCODER_FEATURES.npz",
        real_features=np.vstack([train_features, val_features]),
        real_subject_ids=np.asarray(list(train["subject_id"]) + list(val["subject_id"])),
        real_splits=np.asarray(["train"] * len(train) + ["val"] * len(val)),
        synthetic_features=synthetic_features,
        synthetic_subject_ids=synthetic["subject_id"].astype(str).to_numpy(),
        synthetic_source_ids=synthetic["source_subject_id"].astype(str).to_numpy(),
        synthetic_sample_ids=synthetic.get("sample_id", synthetic["subject_id"]).astype(str).to_numpy(),
        synthetic_variants=synthetic.get("variant", "").astype(str).to_numpy(),
        synthetic_branches=synthetic.get("branch", "").astype(str).to_numpy(),
    )
    pd.DataFrame({"source_subject_id": source_ids}).to_csv(args.out_dir / "MEDICAL_ENCODER_SOURCE_ORDER.csv", index=False)
    write_json(args.out_dir / "MEDICAL_ENCODER_DISTRIBUTION.json", {
        "status": "PASS_LEARNED_MEDICAL_SENSITIVITY_REQUIRES_INTERPRETATION",
        "analysis_unit": "56 source-subject centroids; two variants averaged within each source",
        "n_real_train": len(train),
        "n_real_val_encoded_for_internal_privacy_only": len(val),
        "n_synthetic": len(synthetic),
        "n_synthetic_sources": len(source_ids),
        "feature_definition": "deterministic mu from frozen Step19B/Step14C 3D ADC autoencoder; 4x4x4 adaptive pooling plus latent moments; real-train z-score and real-train PCA",
        "projected_feature_dim": int(train_features.shape[1]),
        "checkpoint": relative_or_absolute(args.checkpoint, root),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "encoder_implementation_sha256": sha256_file(AE_SCRIPT),
        "primary_source_clustered": primary,
        "primary_case_clustered_ci95": intervals,
        "secondary_all_variants_descriptive_only": secondary,
        "bootstrap_repeats": args.bootstrap,
        "test_accessed": False,
        "claim_boundary": "The encoder is medical and frozen but belongs to the generation pipeline. These are learned-feature sensitivity metrics, not independent foundation-encoder validation or clinical realism proof.",
    })
    print("PASS_LEARNED_MEDICAL_SENSITIVITY_REQUIRES_INTERPRETATION")


if __name__ == "__main__":
    main()
