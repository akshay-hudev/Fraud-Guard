from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "provider-gbm" / "1.0.0"
SAMPLES = ROOT / "web" / "public" / "samples"
API_KEY = "k" * 32
SECRET = "s" * 48


def make_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "jwt_secret": SECRET,
        "api_keys": f"tests:{API_KEY}",
        "model_dir": MODEL_DIR,
        "log_level": "WARNING",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@pytest.fixture
def client_factory() -> Iterator[Callable[..., TestClient]]:
    clients: list[TestClient] = []

    def build(raise_server_exceptions: bool = True, **overrides: Any) -> TestClient:
        client = TestClient(create_app(make_settings(**overrides)), raise_server_exceptions=raise_server_exceptions)
        client.__enter__()  # run the lifespan (loads the model)
        clients.append(client)
        return client

    yield build
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def client(client_factory: Callable[..., TestClient]) -> TestClient:
    return client_factory()


@pytest.fixture
def auth(client: TestClient) -> dict[str, str]:
    response = client.post("/v1/auth/token", json={"api_key": API_KEY})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture(scope="session")
def metadata() -> dict[str, Any]:
    return json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
