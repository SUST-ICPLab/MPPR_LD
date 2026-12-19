from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist

from common import load_manifest, load_volume, pooled_features, resolve_path, write_json


def load_features(df: pd.DataFrame, root: Path, feature_size: int) -> np.ndarray:
    values = []
    for _, row in df.iterrows():
        x, _ = load_volume(resolve_path(row["image_path"], root))
        values.append(pooled_features(x, feature_size))
    return np.asarray(values, dtype=np.float64)


def fid(a: np.ndarray, b: np.ndarray) -> float:
    ma, mb = a.mean(0), b.mean(0)
    ca = np.cov(a, rowvar=False) + np.eye(a.shape[1]) * 1e-6
    cb = np.cov(b, rowvar=False) + np.eye(b.shape[1]) * 1e-6
    root = sqrtm(ca @ cb)
    if np.iscomplexobj(root):
        root = root.real
    return float(np.sum((ma - mb) ** 2) + np.trace(ca + cb - 2.0 * root))


def rbf_mmd(a: np.ndarray, b: np.ndarray) -> float:
    all_x = np.vstack([a, b])
    d = cdist(all_x, all_x, metric="sqeuclidean")
    positive = d[d > 0]
    sigma2 = float(np.median(positive)) if positive.size else 1.0
    k = np.exp(-d / max(2.0 * sigma2, 1e-12))
    n, m = len(a), len(b)
    return float(k[:n, :n].mean() + k[n:, n:].mean() - 2.0 * k[:n, n:].mean())


def main() -> None:
    ap = argparse.ArgumentParser(description="Distribution proxy metrics for real-vs-generated 3D MRI.")
    ap.add_argument("--real-manifest", type=Path, required=True)
    ap.add_argument("--synthetic-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--feature-size", type=int, default=16)
    ap.add_argument("--max-real", type=int, default=0)
    ap.add_argument("--max-synthetic", type=int, default=0)
    args = ap.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    real = load_manifest(args.real_manifest)
    syn = load_manifest(args.synthetic_manifest)
    if args.max_real: real = real.head(args.max_real)
    if args.max_synthetic: syn = syn.head(args.max_synthetic)
    a, b = load_features(real, root, args.feature_size), load_features(syn, root, args.feature_size)
    np.savez_compressed(args.out_dir / "DISTRIBUTION_FEATURES.npz", real=a, synthetic=b)
    dist = cdist(a, b)
    payload = {
        "status": "PASS_PROXY_METRICS_REQUIRES_EXPERT_REVIEW",
        "n_real": int(len(a)), "n_synthetic": int(len(b)), "feature_dim": int(a.shape[1]),
        "feature_definition": "deterministic pooled voxel/histogram/gradient proxy; not a clinical embedding",
        "fid_proxy": fid(a, b), "mmd_rbf_proxy": rbf_mmd(a, b),
        "nearest_real_to_synthetic_median": float(np.median(np.min(dist, axis=1))),
        "nearest_synthetic_to_real_median": float(np.median(np.min(dist, axis=0))),
        "real_diversity_median": float(np.median(cdist(a, a)[np.triu_indices(len(a), 1)])) if len(a) > 1 else None,
        "synthetic_diversity_median": float(np.median(cdist(b, b)[np.triu_indices(len(b), 1)])) if len(b) > 1 else None,
        "paired_metrics_authorized": False,
        "warning": "For a top-journal claim, repeat with a frozen 3D medical/self-supervised encoder and report this proxy as sensitivity analysis.",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "DISTRIBUTION_METRICS.json", payload)
    print("PASS_PROXY_METRICS_REQUIRES_EXPERT_REVIEW")


if __name__ == "__main__":
    main()

