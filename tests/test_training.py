"""End-to-end smoke test of the training pipeline on a tiny configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from fraudguard import artifact
from fraudguard.training import SMOKE, train, world_table

pytestmark = pytest.mark.slow


def test_world_table_labels_ring_members_per_window() -> None:
    table = world_table(7, SMOKE.regimes()[0], dict(SMOKE.generator))
    assert table["provider_id"].is_unique
    # Each window has rings_per_period rings of ring_doctors doctors (a ring doctor may file no claim).
    per_window = table.groupby("period")["y"].sum()
    assert (per_window > 0).all()
    assert (per_window <= 2 * 4).all()


def test_smoke_training_writes_a_loadable_artifact(tmp_path: Path) -> None:
    meta = train(SMOKE, tmp_path, "0.0.1-test", jobs=1)
    loaded = artifact.load(tmp_path / "0.0.1-test")
    assert loaded.metadata == meta
    assert loaded.metadata.training_data.source.startswith("synthetic")
    assert {r.feature_set for r in meta.ablation} == {"P+G (served)", "P (aggregates only)"}
    test = meta.metrics["test"]
    assert test.n_positive > 0
    assert 0.0 <= test.average_precision <= 1.0
    assert 0.0 < meta.threshold < 1.0
    # Same inputs, same model: the run is deterministic.
    again = train(SMOKE, tmp_path / "again", "0.0.1-test", jobs=1)
    assert again.model_sha256 == meta.model_sha256
