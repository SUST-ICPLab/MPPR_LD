#!/usr/bin/env python3
"""Dimension-safe entry point for the Step19G heldout smoke audit."""

from __future__ import annotations

import numpy as np

import audit_heldout_smoke_v2 as audit_v2


def spatial_gradient_energy(value: np.ndarray) -> float:
    """Average absolute finite differences over the last three spatial axes."""
    value = np.asarray(value)
    if value.ndim < 3:
        raise RuntimeError("decoded MRI must have at least three spatial dimensions")
    axes = range(value.ndim - 3, value.ndim)
    return float(np.mean([np.abs(np.diff(value, axis=axis)).mean() for axis in axes]))


if __name__ == "__main__":
    audit_v2.energy = spatial_gradient_energy
    audit_v2.main(audit_v2.parser().parse_args())
