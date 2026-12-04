"""Request and response models. Feature fields and bounds come from ``fraudguard.features.FEATURES``."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from fraudguard.artifact import ModelMetadata
from fraudguard.features import FEATURES

ProviderId = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9._:-]+$", description="Caller's identifier")

_feature_fields: dict[str, Any] = {
    spec.name: (float, Field(ge=spec.minimum, le=spec.maximum, title=spec.label, description=spec.description))
    for spec in FEATURES
}
ProviderFeatures = create_model(
    "ProviderFeatures",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    **_feature_fields,
)


class TokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    api_key: str = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 - OAuth2 token type, not a secret
    expires_in: int


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider_id: str | None = ProviderId
    features: ProviderFeatures  # type: ignore[valid-type]
    explain: bool = True


class Contribution(BaseModel):
    feature: str
    label: str
    value: float
    shap: float


class Explanation(BaseModel):
    method: Literal["shap.TreeExplainer"] = "shap.TreeExplainer"
    output: Literal["log-odds"] = "log-odds"
    base_value: float
    output_value: float
    contributions: list[Contribution] = Field(description="All features, largest absolute SHAP value first")


class ScoreResponse(BaseModel):
    provider_id: str | None
    score: float = Field(description="Probability that the provider belongs to an active ring")
    flagged: bool
    threshold: float
    model_version: str
    explanation: Explanation | None = None


class BatchRow(BaseModel):
    row: int = Field(description="1-based data row in the uploaded file")
    provider_id: str | None
    score: float
    flagged: bool


class BatchResponse(BaseModel):
    model_version: str
    threshold: float
    n_rows: int
    n_flagged: int
    ignored_columns: list[str]
    results: list[BatchRow]


class WindowInfo(BaseModel):
    source: str
    rows: int


class FeatureDriftOut(BaseModel):
    feature: str
    psi: float
    psi_level: Literal["stable", "moderate", "significant"]
    ks_statistic: float
    ks_pvalue_adjusted: float
    reference_mean: float
    current_mean: float
    drifted: bool


class DriftResponse(BaseModel):
    model_version: str
    reference: WindowInfo
    current: WindowInfo
    n_drifted: int
    rule: str
    features: list[FeatureDriftOut]


class ModelCard(ModelMetadata):
    """The artifact's metadata as stored, served unchanged."""


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]
    model_version: str | None = None
    detail: str | None = None
