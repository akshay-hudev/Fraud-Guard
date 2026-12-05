"""Unit tests for features, drift statistics, configuration and artifact integrity."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from pydantic import ValidationError

from fraudguard import artifact
from fraudguard.drift import DriftReference, psi
from fraudguard.features import FEATURE_NAMES, graph_features, provider_features

from .conftest import MODEL_DIR, make_settings

# --- features -----------------------------------------------------------------------------------


def test_graph_features_by_hand() -> None:
    # Providers 0 and 1 share patients a and b; provider 2 shares patient c with provider 1.
    B = sp.csr_matrix(np.array([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1]], dtype=float))
    g = graph_features(B)
    assert np.expm1(g["log_n_coproviders"]).round().tolist() == [1, 2, 1]
    assert np.expm1(g["log_n_strong_coproviders"]).round().tolist() == [1, 1, 0]
    assert g["max_jaccard"].tolist() == pytest.approx([2 / 3, 2 / 3, 1 / 4])
    assert g["shared_patient_share"].tolist() == pytest.approx([1.0, 1.0, 0.5])
    assert g["mean_patient_degree"].tolist() == pytest.approx([2.0, 2.0, 1.5])


def _claims() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "provider_id": ["A", "A", "A", "B", "B"],
            "patient_id": [1, 1, 2, 2, 3],
            "claim_amount": [100.0, 200.0, 400.0, 100.0, 100.0],
            "num_procedures": [1, 2, 3, 1, 1],
            "inpatient": [0, 1, 0, 0, 0],
            "provider_specialty": [0, 0, 0, 1, 1],
            "patient_age": [30, 30, 50, 50, 70],
            "patient_chronic_count": [0, 0, 2, 2, 4],
        }
    )


def test_provider_features_by_hand() -> None:
    f = provider_features(_claims())
    assert list(f.columns) == list(FEATURE_NAMES)
    assert f.index.tolist() == ["A", "B"]
    a = f.loc["A"]
    assert a["claims_per_patient"] == pytest.approx(1.5)
    assert a["inpatient_share"] == pytest.approx(1 / 3)
    assert a["mean_procedures"] == pytest.approx(2.0)
    assert a["amount_vs_specialty"] == pytest.approx(0.0)  # A is the only provider of its specialty
    # Patients 1 (2 claims) and 2 (2 claims, one with each provider), counted once per patient.
    assert a["patient_mean_claims"] == pytest.approx(2.0)
    assert a["patient_mean_age"] == pytest.approx(40.0)
    assert a["shared_patient_share"] == pytest.approx(0.5)  # patient 2 also sees B
    assert a["max_jaccard"] == pytest.approx(1 / 3)
    assert f.loc["B", "std_log_amount"] == pytest.approx(0.0)


def test_provider_features_validate_input() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        provider_features(_claims().drop(columns=["patient_age"]))
    with pytest.raises(ValueError, match="positive"):
        provider_features(_claims().assign(claim_amount=0.0))


# --- drift --------------------------------------------------------------------------------------


def test_psi_is_zero_for_identical_proportions() -> None:
    p = np.array([0.2, 0.3, 0.5])
    assert psi(p, p) == 0.0


def test_drift_stable_for_same_distribution_and_flags_shift() -> None:
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(size=4000), "b": rng.exponential(size=4000)})
    reference = DriftReference(ref, ["a", "b"])
    same = reference.compare(pd.DataFrame({"a": rng.normal(size=1000), "b": rng.exponential(size=1000)}))
    assert not any(r.drifted for r in same)
    assert all(r.psi_level == "stable" for r in same)
    shifted = reference.compare(pd.DataFrame({"a": rng.normal(1.0, 1, 1000), "b": rng.exponential(size=1000)}))
    by_name = {r.feature: r for r in shifted}
    assert by_name["a"].drifted and by_name["a"].psi_level == "significant"
    assert not by_name["b"].drifted


def test_psi_ignores_rounding_of_count_features() -> None:
    # log1p of a count takes few distinct values. The stored reference has 8 significant digits, live
    # features are full precision and uploaded CSVs often have 6; none of that is drift.
    counts = np.log1p(np.random.default_rng(1).poisson(5, size=4000))
    reference = DriftReference(pd.DataFrame({"a": [float(f"{v:.8g}") for v in counts]}), ["a"])
    for digits in (17, 6):
        (row,) = reference.compare(pd.DataFrame({"a": [float(f"{v:.{digits}g}") for v in counts[:1000]]}))
        assert row.psi < 0.01
        assert not row.drifted


def test_drift_requires_enough_rows() -> None:
    reference = DriftReference(pd.DataFrame({"a": np.arange(100.0)}), ["a"])
    with pytest.raises(ValueError, match="at least"):
        reference.compare(pd.DataFrame({"a": [1.0, 2.0]}))


# --- configuration ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"jwt_secret": "too-short"},
        {"api_keys": ""},
        {"api_keys": "web:short"},
        {"api_keys": "Web Client:" + "k" * 32},
        {"api_keys": f"a:{'k' * 32},b:{'k' * 32}"},
        {"cors_origins": "*"},
        {"cors_origins": "https://ok.example.com,not-a-url"},
    ],
    ids=["short-secret", "no-keys", "short-key", "bad-client-id", "duplicate-key", "wildcard-cors", "bad-origin"],
)
def test_insecure_or_invalid_config_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_settings(**overrides)


def test_jwt_secret_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JWT_SECRET", raising=False)
    from backend.config import Settings

    with pytest.raises(ValidationError, match="jwt_secret"):
        Settings(_env_file=None, api_keys="web:" + "k" * 32)  # type: ignore[call-arg]


def test_config_parses_keys_and_origins() -> None:
    settings = make_settings(
        api_keys=f"web:{'a' * 24}, cli:{'b' * 24}", cors_origins="https://x.dev/, http://localhost:3000"
    )
    assert settings.clients == {"a" * 24: "web", "b" * 24: "cli"}
    assert settings.cors_origins == ["https://x.dev", "http://localhost:3000"]
    assert "a" * 24 not in repr(settings)  # secrets are masked


# --- artifact -----------------------------------------------------------------------------------


def test_committed_artifact_loads_and_is_consistent() -> None:
    loaded = artifact.load(MODEL_DIR)
    meta = loaded.metadata
    assert meta.feature_names == list(FEATURE_NAMES)
    assert len(loaded.reference) == meta.reference_rows
    seeds = [set(meta.training_data.splits[s].world_seeds) for s in ("train", "val", "test")]
    assert not (seeds[0] & seeds[1] or seeds[0] & seeds[2] or seeds[1] & seeds[2])
    test = meta.metrics["test"]
    assert 0 < test.prevalence < test.average_precision <= 1


def _copy_artifact(tmp_path: Path) -> Path:
    target = tmp_path / "artifact"
    shutil.copytree(MODEL_DIR, target)
    return target


def test_tampered_model_is_rejected(tmp_path: Path) -> None:
    target = _copy_artifact(tmp_path)
    with (target / artifact.MODEL_FILE).open("ab") as fh:
        fh.write(b"\0")
    with pytest.raises(artifact.ArtifactError, match="checksum"):
        artifact.load(target)


def test_other_sklearn_version_is_rejected(tmp_path: Path) -> None:
    target = _copy_artifact(tmp_path)
    meta = json.loads((target / artifact.METADATA_FILE).read_text())
    meta["library_versions"]["scikit-learn"] = "0.0.1"
    (target / artifact.METADATA_FILE).write_text(json.dumps(meta))
    with pytest.raises(artifact.ArtifactError, match="scikit-learn"):
        artifact.load(target)
