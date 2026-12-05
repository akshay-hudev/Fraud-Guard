"""Service configuration, read from the environment and validated at startup.

There are no insecure defaults: the service refuses to start without a JWT
secret of at least 32 characters and at least one API key.
"""

from __future__ import annotations

import re
from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]
_CLIENT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_ORIGIN = re.compile(r"^https?://[^/\s*]+$")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", frozen=True)

    jwt_secret: SecretStr = Field(min_length=32, description="HMAC key for access tokens")
    api_keys: SecretStr = Field(description="Comma-separated client:key pairs, e.g. web:<random 32+ chars>")
    jwt_ttl_minutes: int = Field(default=30, ge=1, le=1440)
    jwt_issuer: str = "fraudguard-api"
    jwt_audience: str = "fraudguard"

    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    model_dir: Path = REPO_ROOT / "models" / "provider-gbm" / "1.0.0"

    max_upload_bytes: int = Field(default=2_000_000, ge=1_000, le=50_000_000)
    max_batch_rows: int = Field(default=5_000, ge=1, le=100_000)
    drift_window_size: int = Field(default=2_000, ge=30, le=100_000)

    rate_limit_token_per_minute: int = Field(default=10, ge=1)
    rate_limit_score_per_minute: int = Field(default=120, ge=1)
    rate_limit_upload_per_minute: int = Field(default=20, ge=1)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    metrics_enabled: bool = True

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [v.strip().rstrip("/") for v in value.split(",") if v.strip()]
        return value

    @field_validator("cors_origins")
    @classmethod
    def _check_origins(cls, value: list[str]) -> list[str]:
        for origin in value:
            if not _ORIGIN.match(origin):
                raise ValueError(f"CORS origin must be an explicit http(s) origin without wildcards: {origin!r}")
        return value

    @field_validator("api_keys")
    @classmethod
    def _check_api_keys(cls, value: SecretStr) -> SecretStr:
        _parse_api_keys(value.get_secret_value())
        return value

    @cached_property
    def clients(self) -> dict[str, str]:
        """Map of API key -> client id."""
        return _parse_api_keys(self.api_keys.get_secret_value())


def _parse_api_keys(raw: str) -> dict[str, str]:
    keys: dict[str, str] = {}
    for item in (part.strip() for part in raw.split(",")):
        if not item:
            continue
        client, sep, key = item.partition(":")
        if not sep or not _CLIENT_ID.match(client):
            raise ValueError("API_KEYS entries must look like client:key with a lowercase client id")
        if len(key) < 24:
            raise ValueError(f"API key for client {client!r} must be at least 24 characters")
        if key in keys:
            raise ValueError("API keys must be unique")
        keys[key] = client
    if not keys:
        raise ValueError("API_KEYS must contain at least one client:key pair")
    return keys
