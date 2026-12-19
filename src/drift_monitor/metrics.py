from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import ks_2samp

DriftStatus = Literal["OK", "WARNING", "DRIFT"]

EPS = 1e-6


@dataclass(frozen=True)
class FeatureDriftResult:
    psi: float
    ks_statistic: float
    ks_p_value: float
    status: DriftStatus


def _clean_array(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        raise ValueError("Each sample must contain at least 2 finite numeric values.")
    return arr


def calculate_psi(
    reference: list[float] | np.ndarray,
    current: list[float] | np.ndarray,
    bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) using quantile bins from reference."""
    ref = _clean_array(reference)
    cur = _clean_array(current)

    if bins < 2:
        raise ValueError("bins must be >= 2.")

    if np.all(ref == ref[0]):
        if np.all(cur == ref[0]):
            return 0.0
        diff_ratio = np.mean(cur != ref[0])
        return float(np.clip(diff_ratio, 0.0, 1.0) * 10.0)

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.clip(ref_counts / ref.size, EPS, 1.0)
    cur_pct = np.clip(cur_counts / cur.size, EPS, 1.0)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(max(0.0, psi))


def calculate_ks(
    reference: list[float] | np.ndarray,
    current: list[float] | np.ndarray,
) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    ref = _clean_array(reference)
    cur = _clean_array(current)
    res = ks_2samp(ref, cur)
    return float(res.statistic), float(res.pvalue)


def evaluate_feature_drift(
    reference: list[float] | np.ndarray,
    current: list[float] | np.ndarray,
    bins: int = 10,
    psi_warning: float = 0.1,
    psi_drift: float = 0.25,
    alpha: float = 0.05,
) -> FeatureDriftResult:
    """Evaluate drift status combining PSI thresholds and KS-test p-value."""
    psi = calculate_psi(reference, current, bins=bins)
    ks_stat, p_value = calculate_ks(reference, current)

    if psi >= psi_drift or (p_value < alpha and psi >= psi_warning):
        status: DriftStatus = "DRIFT"
    elif psi >= psi_warning or p_value < alpha:
        status = "WARNING"
    else:
        status = "OK"

    return FeatureDriftResult(
        psi=round(psi, 6),
        ks_statistic=round(ks_stat, 6),
        ks_p_value=round(p_value, 6),
        status=status,
    )
