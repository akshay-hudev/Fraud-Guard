"""Versioned model artifact: ``model.joblib`` + ``metadata.json`` + ``reference.csv``.

The metadata records what was trained, on which data (source, generator
configuration, SHA-256 of every split's feature table), how it was evaluated
and with which library versions. Loading verifies the model file's checksum,
the feature list and the scikit-learn version, because a pickled model is only
guaranteed to behave identically under the version that wrote it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from pydantic import BaseModel, ConfigDict, Field

from .features import FEATURE_NAMES

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
REFERENCE_FILE = "reference.csv"


class ArtifactError(RuntimeError):
    """The artifact is missing, corrupted or incompatible with this code."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FeatureInfo(_Frozen):
    name: str
    group: str
    label: str
    description: str
    minimum: float
    maximum: float


class SplitInfo(_Frozen):
    world_seeds: list[int]
    n_rows: int
    n_providers: int
    n_positive: int
    sha256: str = Field(description="SHA-256 of the split's feature table (CSV with labels)")


class TrainingData(_Frozen):
    source: str
    description: str
    label: str
    unit: str
    regimes: list[dict[str, float]]
    generator_config: dict[str, Any]
    splits: dict[str, SplitInfo]


class EvalMetrics(_Frozen):
    n: int
    n_positive: int
    prevalence: float
    average_precision: float
    roc_auc: float
    brier: float
    precision: float = Field(description="At the decision threshold")
    recall: float = Field(description="At the decision threshold")
    f1: float = Field(description="At the decision threshold")
    budget_fraction: float
    precision_at_budget: float
    recall_at_budget: float


class AblationRow(_Frozen):
    feature_set: str
    features: list[str]
    hyperparameters: dict[str, Any]
    validation_average_precision: float
    test_average_precision: float
    test_roc_auc: float
    test_average_precision_by_volume: dict[str, float]


class Example(_Frozen):
    provider_id: str
    description: str
    is_ring_member: bool
    features: dict[str, float]


class ModelMetadata(_Frozen):
    name: str
    version: str
    created_utc: str
    git_commit: str
    model_class: str
    hyperparameters: dict[str, Any]
    selection: str
    features: list[FeatureInfo]
    threshold: float
    threshold_rule: str
    output: str
    training_data: TrainingData
    metrics: dict[str, EvalMetrics]
    ablation: list[AblationRow]
    library_versions: dict[str, str]
    model_sha256: str
    reference_rows: int
    examples: list[Example]

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(directory: Path, model: Any, metadata: ModelMetadata, reference: pd.DataFrame) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    reference.loc[:, metadata.feature_names].to_csv(directory / REFERENCE_FILE, index=False, float_format="%.8g")
    (directory / METADATA_FILE).write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
    # The model file is written by the caller first so its checksum can go into the metadata.
    if not (directory / MODEL_FILE).exists():
        joblib.dump(model, directory / MODEL_FILE)


class LoadedArtifact:
    def __init__(self, model: Any, metadata: ModelMetadata, reference: pd.DataFrame) -> None:
        self.model = model
        self.metadata = metadata
        self.reference = reference


def load(directory: Path) -> LoadedArtifact:
    meta_path, model_path, ref_path = directory / METADATA_FILE, directory / MODEL_FILE, directory / REFERENCE_FILE
    for path in (meta_path, model_path, ref_path):
        if not path.is_file():
            raise ArtifactError(f"artifact file not found: {path}")
    metadata = ModelMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
    if metadata.feature_names != list(FEATURE_NAMES):
        raise ArtifactError("artifact feature list does not match fraudguard.features.FEATURES")
    trained_with = metadata.library_versions.get("scikit-learn")
    if trained_with != sklearn.__version__:
        raise ArtifactError(f"model was pickled with scikit-learn {trained_with}, runtime has {sklearn.__version__}")
    digest = sha256_file(model_path)
    if digest != metadata.model_sha256:
        raise ArtifactError("model.joblib checksum does not match metadata.model_sha256")
    reference = pd.read_csv(ref_path)
    if list(reference.columns) != metadata.feature_names:
        raise ArtifactError("reference.csv columns do not match the feature list")
    model = joblib.load(model_path)  # trusted: checksum verified against the committed metadata
    return LoadedArtifact(model, metadata, reference)
