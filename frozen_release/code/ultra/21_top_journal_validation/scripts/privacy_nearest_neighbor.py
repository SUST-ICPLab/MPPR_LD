from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from common import load_manifest, load_volume, pooled_features, resolve_path, write_json


def features(df: pd.DataFrame, root: Path) -> np.ndarray:
    return np.asarray([pooled_features(load_volume(resolve_path(p, root))[0], 16)
                       for p in df["image_path"]], dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train-vs-heldout nearest-neighbor leakage audit.")
    ap.add_argument("--synthetic-manifest", type=Path, required=True)
    ap.add_argument("--real-manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--heldout-split", default="external_holdout")
    args = ap.parse_args()
    root = args.root or Path(__file__).resolve().parents[3]
    syn, real = load_manifest(args.synthetic_manifest), load_manifest(args.real_manifest)
    train, heldout = real[real.get("split", "") == args.train_split], real[real.get("split", "") == args.heldout_split]
    if train.empty or heldout.empty:
        raise SystemExit("real manifest must contain both train and external_holdout rows")
    fs, ft, fh = features(syn, root), features(train, root), features(heldout, root)
    train_d, heldout_d = cdist(fs, ft).min(1), cdist(fs, fh).min(1)
    # AUC for the simple distance attack: lower distance predicts membership.
    scores = np.concatenate([-train_d, -heldout_d])
    labels = np.concatenate([np.ones(len(train_d)), np.zeros(len(heldout_d))])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float); ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1; neg = labels == 0
    auc = float((ranks[pos].sum() - len(train_d) * (len(train_d) + 1) / 2) / max(pos.sum() * neg.sum(), 1))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"synthetic_index": np.arange(len(fs)), "nearest_train_distance": train_d,
                  "nearest_external_holdout_distance": heldout_d}).to_csv(args.out_dir / "PRIVACY_NEAREST_NEIGHBOR.csv", index=False)
    write_json(args.out_dir / "PRIVACY_AUDIT.json", {
        "status": "PASS_REQUIRES_PRIVACY_INTERPRETATION",
        "n_synthetic": int(len(fs)), "n_train": int(len(ft)), "n_external_holdout": int(len(fh)),
        "train_nearest_median": float(np.median(train_d)),
        "external_holdout_nearest_median": float(np.median(heldout_d)),
        "distance_attack_auc": auc,
        "feature_definition": "deterministic pooled voxel/histogram/gradient proxy",
        "warning": "This is a screening audit, not a formal differential-privacy guarantee. Thresholds must be pre-registered.",
    })
    print("PASS_REQUIRES_PRIVACY_INTERPRETATION")


if __name__ == "__main__":
    main()

