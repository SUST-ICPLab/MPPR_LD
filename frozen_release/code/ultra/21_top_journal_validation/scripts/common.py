from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import nibabel as nib
import numpy as np
import pandas as pd


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_path(value: str, root: Path | None = None) -> Path:
    p = Path(str(value))
    if p.is_absolute():
        return p
    return (root or repo_root()) / p


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest().upper()


def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).fillna("")
    required = {"subject_id", "image_path"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")
    return df


def load_volume(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(str(path))
    data = np.asarray(img.get_fdata(dtype=np.float32))
    if data.ndim != 3:
        raise ValueError(f"expected 3D NIfTI, got {data.shape}: {path}")
    return data, np.asarray(img.affine, dtype=np.float64)


def robust_normalize(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nz = x[np.abs(x) > 1e-8]
    if nz.size == 0:
        return np.zeros_like(x, dtype=np.float32)
    lo, hi = np.percentile(nz, [1.0, 99.0])
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def pooled_features(x: np.ndarray, size: int = 16) -> np.ndarray:
    """Deterministic voxel features for audit, not a clinical perceptual embedding."""
    y = robust_normalize(x)
    target = (size, size, size)
    # Use nearest index averaging so arbitrary source dimensions are supported.
    grids = [np.array_split(np.arange(n), size) for n in y.shape]
    pooled = np.empty(target, dtype=np.float32)
    for i, ix in enumerate(grids[0]):
        for j, iy in enumerate(grids[1]):
            for k, iz in enumerate(grids[2]):
                pooled[i, j, k] = float(y[np.ix_(ix, iy, iz)].mean())
    hist, _ = np.histogram(y, bins=32, range=(0.0, 1.0), density=True)
    gx, gy, gz = np.gradient(y)
    grad = np.array([np.mean(np.abs(gx)), np.mean(np.abs(gy)), np.mean(np.abs(gz))], dtype=np.float32)
    return np.concatenate([pooled.ravel(), hist.astype(np.float32), grad]).astype(np.float32)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def finite_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def bool_value(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "pass"}


def relative_or_absolute(path: Path, root: Path | None = None) -> str:
    root = root or repo_root()
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")

