"""Per-feature input drift: population stability index (PSI) and two-sample Kolmogorov-Smirnov.

The reference window is a sample of the training split stored with the
artifact; the current window is either recent scoring traffic or an uploaded
window. The two never overlap: serving traffic is not training data.

Rule per feature:
* PSI over the reference deciles: < 0.10 stable, 0.10-0.25 moderate, >= 0.25 significant.
* KS p-values are Bonferroni-adjusted over the features.
* A feature is flagged as drifted when its PSI is significant, or moderate with
  an adjusted KS p-value below ``KS_ALPHA``. KS alone is not enough: with
  thousands of rows it rejects shifts too small to matter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25
KS_ALPHA = 0.01
N_BINS = 10
MIN_PROPORTION = 1e-4
MIN_CURRENT_ROWS = 30

PsiLevel = Literal["stable", "moderate", "significant"]


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    psi_level: PsiLevel
    ks_statistic: float
    ks_pvalue_adjusted: float
    reference_mean: float
    current_mean: float
    drifted: bool


def psi_level(psi: float) -> PsiLevel:
    if psi >= PSI_SIGNIFICANT:
        return "significant"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "stable"


def _proportions(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
    p = counts / max(len(values), 1)
    return np.maximum(p, MIN_PROPORTION)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def decile_edges(values: np.ndarray) -> np.ndarray:
    """Inner decile edges, each moved halfway between the two distinct reference values around it.

    Count features (``log1p`` of an integer) take few distinct values, so a raw quantile lands exactly
    on one of them. Which bin that whole value then falls into depends on the last rounding digit: the
    reference is stored as CSV with 8 significant digits, live features are full precision and uploads
    have whatever precision the caller wrote, so identical populations used to show PSI above 0.5.
    Midpoints are as far from both neighbours as possible, which makes binning insensitive to rounding.
    """
    distinct = np.unique(values)
    if len(distinct) < 2:
        return np.empty(0)
    quantiles = np.quantile(values, np.linspace(0, 1, N_BINS + 1)[1:-1])
    upper = np.clip(np.searchsorted(distinct, quantiles, side="right"), 1, len(distinct) - 1)
    return np.unique((distinct[upper - 1] + distinct[upper]) / 2)


class DriftReference:
    """Bin edges and reference proportions per feature, fixed once from the reference window."""

    def __init__(self, reference: pd.DataFrame, features: list[str]) -> None:
        if len(reference) < MIN_CURRENT_ROWS:
            raise ValueError("reference window is too small")
        self.features = features
        self.n_rows = len(reference)
        self._values = {f: reference[f].to_numpy(float) for f in features}
        self._edges = {f: decile_edges(v) for f, v in self._values.items()}
        self._expected = {f: _proportions(v, self._edges[f]) for f, v in self._values.items()}

    def compare(self, current: pd.DataFrame) -> list[FeatureDrift]:
        if len(current) < MIN_CURRENT_ROWS:
            raise ValueError(f"current window needs at least {MIN_CURRENT_ROWS} rows, got {len(current)}")
        out = []
        for f in self.features:
            ref, cur = self._values[f], current[f].to_numpy(float)
            value = psi(self._expected[f], _proportions(cur, self._edges[f]))
            ks = stats.ks_2samp(ref, cur)
            p_adj = min(1.0, float(ks.pvalue) * len(self.features))
            level = psi_level(value)
            out.append(
                FeatureDrift(
                    feature=f,
                    psi=value,
                    psi_level=level,
                    ks_statistic=float(ks.statistic),
                    ks_pvalue_adjusted=p_adj,
                    reference_mean=float(ref.mean()),
                    current_mean=float(cur.mean()),
                    drifted=level == "significant" or (level == "moderate" and p_adj < KS_ALPHA),
                )
            )
        return out
