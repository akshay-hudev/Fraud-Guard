"""Model service: scoring, SHAP explanations, CSV parsing and the live drift window."""

from __future__ import annotations

import io
import threading
from collections import deque
from typing import Any

import numpy as np
import pandas as pd
import shap

from fraudguard.artifact import LoadedArtifact
from fraudguard.drift import DriftReference, FeatureDrift
from fraudguard.features import FEATURES

from .errors import APIError

_LABELS = {f.name: f.label for f in FEATURES}
_BOUNDS = {f.name: (f.minimum, f.maximum) for f in FEATURES}


class ModelService:
    def __init__(self, artifact: LoadedArtifact, drift_window_size: int) -> None:
        self.model = artifact.model
        self.metadata = artifact.metadata
        self.features = artifact.metadata.feature_names
        self.threshold = artifact.metadata.threshold
        self.explainer = shap.TreeExplainer(self.model)
        self.drift_reference = DriftReference(artifact.reference, self.features)
        self._window: deque[np.ndarray] = deque(maxlen=drift_window_size)
        self._lock = threading.Lock()
        # Fail at startup, not on the first request, if the explainer and model disagree.
        probe = artifact.reference.iloc[:5].to_numpy(float)
        raw = self.model.decision_function(artifact.reference.iloc[:5])
        if not np.allclose(self._shap(probe).sum(1) + self.base_value, raw, atol=1e-6):
            raise RuntimeError("SHAP values do not add up to the model's log-odds")

    @property
    def version(self) -> str:
        return self.metadata.version

    @property
    def base_value(self) -> float:
        return float(np.ravel(self.explainer.expected_value)[0])

    def _shap(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.explainer.shap_values(X)).reshape(len(X), len(self.features))

    def score(self, X: np.ndarray) -> np.ndarray:
        scores = self.model.predict_proba(pd.DataFrame(X, columns=self.features))[:, 1]
        with self._lock:
            self._window.extend(X)
        return np.asarray(scores, dtype=float)

    def explain(self, x: np.ndarray) -> dict[str, Any]:
        values = self._shap(x.reshape(1, -1))[0]
        order = np.argsort(-np.abs(values), kind="stable")
        return {
            "base_value": self.base_value,
            "output_value": float(self.base_value + values.sum()),
            "contributions": [
                {
                    "feature": self.features[i],
                    "label": _LABELS[self.features[i]],
                    "value": float(x[i]),
                    "shap": float(values[i]),
                }
                for i in order
            ],
        }

    def live_window(self) -> pd.DataFrame:
        with self._lock:
            rows = list(self._window)
        return pd.DataFrame(rows, columns=self.features) if rows else pd.DataFrame(columns=self.features)

    def drift(self, current: pd.DataFrame) -> list[FeatureDrift]:
        return self.drift_reference.compare(current)


def parse_feature_csv(raw: bytes, features: list[str], max_rows: int) -> tuple[pd.DataFrame, list[str]]:
    """Parse and validate an uploaded CSV; return (frame with provider_id + features, ignored columns)."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise APIError(422, "invalid_csv", "File is not UTF-8 text") from exc
    try:
        frame = pd.read_csv(io.StringIO(text), dtype={"provider_id": str}, nrows=max_rows + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise APIError(422, "invalid_csv", "File could not be parsed as CSV") from exc
    if len(frame) == 0:
        raise APIError(422, "invalid_csv", "CSV has no data rows")
    if len(frame) > max_rows:
        raise APIError(413, "too_many_rows", f"CSV has more than {max_rows} data rows")
    frame.columns = [str(c).strip() for c in frame.columns]
    missing = [f for f in features if f not in frame.columns]
    if missing:
        raise APIError(422, "missing_columns", "CSV is missing feature columns", details={"missing": missing})
    ignored = [c for c in frame.columns if c not in features and c != "provider_id"]

    out = pd.DataFrame({f: pd.to_numeric(frame[f], errors="coerce") for f in features})
    problems: list[dict[str, Any]] = []
    for f in features:
        lo, hi = _BOUNDS[f]
        values = out[f].to_numpy(float)
        bad = np.flatnonzero(~np.isfinite(values) | (values < lo) | (values > hi))
        for i in bad[:5]:
            problems.append({"row": int(i) + 1, "column": f, "value": str(frame[f].iloc[i]), "allowed": [lo, hi]})
        if len(problems) >= 20:
            break
    if problems:
        raise APIError(422, "invalid_values", "CSV has missing, non-numeric or out-of-range values", problems)
    if "provider_id" in frame.columns:
        ids = frame["provider_id"].fillna("").astype(str).str.slice(0, 64)
        out.insert(0, "provider_id", ids.where(ids != "", None))
    else:
        out.insert(0, "provider_id", None)
    return out, ignored
