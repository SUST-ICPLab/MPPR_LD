from __future__ import annotations

import numpy as np
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist


def fid(a: np.ndarray, b: np.ndarray) -> float:
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    ca = np.cov(a, rowvar=False) + np.eye(a.shape[1]) * 1e-6
    cb = np.cov(b, rowvar=False) + np.eye(b.shape[1]) * 1e-6
    root = sqrtm(ca @ cb)
    if np.iscomplexobj(root):
        root = root.real
    return float(np.sum((ma - mb) ** 2) + np.trace(ca + cb - 2.0 * root))


def kid(a: np.ndarray, b: np.ndarray) -> float:
    dim = float(a.shape[1])
    kaa = (a @ a.T / dim + 1.0) ** 3
    kbb = (b @ b.T / dim + 1.0) ** 3
    kab = (a @ b.T / dim + 1.0) ** 3
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    return float((kaa.sum() - np.trace(kaa)) / (na * (na - 1))
                 + (kbb.sum() - np.trace(kbb)) / (nb * (nb - 1))
                 - 2.0 * kab.mean())


def rbf_mmd(a: np.ndarray, b: np.ndarray) -> float:
    all_x = np.vstack([a, b])
    distances = cdist(all_x, all_x, metric="sqeuclidean")
    positive = distances[distances > 0]
    sigma2 = float(np.median(positive)) if positive.size else 1.0
    kernel = np.exp(-distances / max(2.0 * sigma2, 1e-12))
    na, nb = len(a), len(b)
    kaa, kbb, kab = kernel[:na, :na], kernel[na:, na:], kernel[:na, na:]
    within_a = (kaa.sum() - np.trace(kaa)) / max(na * (na - 1), 1)
    within_b = (kbb.sum() - np.trace(kbb)) / max(nb * (nb - 1), 1)
    return float(within_a + within_b - 2.0 * kab.mean())


def prdc(real: np.ndarray, synthetic: np.ndarray, nearest_k: int = 5) -> dict[str, float]:
    if min(len(real), len(synthetic)) <= nearest_k:
        raise ValueError("nearest_k must be smaller than both sample counts")
    rr = cdist(real, real)
    ss = cdist(synthetic, synthetic)
    rs = cdist(real, synthetic)
    real_radius = np.partition(rr, nearest_k, axis=1)[:, nearest_k]
    synthetic_radius = np.partition(ss, nearest_k, axis=1)[:, nearest_k]
    precision = np.any(rs <= real_radius[:, None], axis=0).mean()
    recall = np.any(rs <= synthetic_radius[None, :], axis=1).mean()
    density = (rs <= real_radius[:, None]).sum(axis=0).mean() / nearest_k
    coverage = (rs.min(axis=1) <= real_radius).mean()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "density": float(density),
        "coverage": float(coverage),
    }


def diversity(values: np.ndarray) -> float:
    if len(values) < 2:
        return float("nan")
    matrix = cdist(values, values)
    return float(np.median(matrix[np.triu_indices(len(values), 1)]))


def percentile_ci(values: list[float] | np.ndarray) -> list[float | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return [None, None]
    return [float(value) for value in np.percentile(array, [2.5, 97.5])]


def auc_lower_is_positive(positive: np.ndarray, negative: np.ndarray) -> float:
    """Mann-Whitney AUC where a lower distance predicts the positive class."""
    from scipy.stats import rankdata

    scores = np.concatenate([-np.asarray(positive), -np.asarray(negative)])
    labels = np.concatenate([np.ones(len(positive)), np.zeros(len(negative))])
    ranks = rankdata(scores, method="average")
    n_pos, n_neg = int(labels.sum()), int((labels == 0).sum())
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
