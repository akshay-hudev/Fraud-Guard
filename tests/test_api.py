"""API tests through FastAPI's TestClient (no live server)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

from fraudguard.features import FEATURE_NAMES

from .conftest import API_KEY, SAMPLES, SECRET


def assert_error(response: Any, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()["error"]
    assert body["code"] == code
    assert body["request_id"] == response.headers["x-request-id"]
    return body


def example(metadata: dict[str, Any], ring: bool) -> dict[str, Any]:
    return next(e for e in metadata["examples"] if e["is_ring_member"] is ring)


def csv_upload(path_or_text: Any, name: str = "window.csv") -> dict[str, Any]:
    data = path_or_text.read_bytes() if hasattr(path_or_text, "read_bytes") else path_or_text.encode()
    return {"file": (name, data, "text/csv")}


# --- ops ---------------------------------------------------------------------------------------


def test_health_and_ready(client: TestClient, metadata: dict[str, Any]) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "model_version": metadata["version"], "detail": None}


def test_not_ready_without_model(
    client_factory: Callable[..., TestClient], tmp_path: Any, metadata: dict[str, Any]
) -> None:
    client = client_factory(model_dir=tmp_path)
    assert client.get("/health").status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 503
    assert ready.json()["status"] == "not_ready"
    token = client.post("/v1/auth/token", json={"api_key": API_KEY}).json()["access_token"]
    body = {"features": example(metadata, True)["features"]}
    response = client.post("/v1/score", json=body, headers={"Authorization": f"Bearer {token}"})
    assert_error(response, 503, "model_unavailable")


def test_request_id_is_echoed_or_generated(client: TestClient) -> None:
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["x-request-id"] == "abc-123"
    generated = client.get("/health", headers={"X-Request-ID": "bad id with spaces"}).headers["x-request-id"]
    assert generated != "bad id with spaces"
    assert len(generated) == 32


def test_metrics_endpoint(client: TestClient) -> None:
    client.get("/health")
    body = client.get("/metrics").text
    assert 'fraudguard_http_requests_total{method="GET",route="/health",status="200"}' in body


def test_unknown_route_uses_error_model(client: TestClient) -> None:
    assert_error(client.get("/nope"), 404, "not_found")


def test_unhandled_error_is_json_500_without_internals(
    client_factory: Callable[..., TestClient], metadata: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = client_factory(raise_server_exceptions=False)
    token = client.post("/v1/auth/token", json={"api_key": API_KEY}).json()["access_token"]

    def boom(*_: Any) -> None:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(client.app.state.service, "score", boom)  # type: ignore[attr-defined]
    body = {"features": example(metadata, True)["features"]}
    response = client.post("/v1/score", json=body, headers={"Authorization": f"Bearer {token}"})
    error = assert_error(response, 500, "internal_error")
    assert "secret" not in response.text
    assert "details" not in error


# --- auth --------------------------------------------------------------------------------------


def test_token_rejects_wrong_key(client: TestClient) -> None:
    assert_error(client.post("/v1/auth/token", json={"api_key": "wrong"}), 401, "unauthorized")


def test_token_rejects_key_in_query_or_extra_fields(client: TestClient) -> None:
    assert_error(client.post(f"/v1/auth/token?api_key={API_KEY}"), 422, "validation_error")
    assert_error(client.post("/v1/auth/token", json={"api_key": API_KEY, "role": "admin"}), 422, "validation_error")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/v1/model"),
        ("post", "/v1/score"),
        ("post", "/v1/score/batch"),
        ("get", "/v1/drift"),
        ("post", "/v1/drift"),
    ],
)
def test_protected_routes_require_token(client: TestClient, method: str, path: str) -> None:
    response = getattr(client, method)(path)
    assert_error(response, 401, "unauthorized")
    assert response.headers["www-authenticate"] == "Bearer"


def _token(**claims: Any) -> str:
    now = int(time.time())
    base = {"sub": "tests", "iat": now, "exp": now + 60, "iss": "fraudguard-api", "aud": "fraudguard"}
    base.update(claims)
    return jwt.encode(base, SECRET, algorithm="HS256")


@pytest.mark.parametrize(
    ("token", "message"),
    [
        (_token(exp=int(time.time()) - 10), "Token expired"),
        (_token(aud="someone-else"), "Invalid token"),
        (_token(sub="revoked-client"), "Unknown client"),
        (jwt.encode({"sub": "tests"}, "x" * 48, algorithm="HS256"), "Invalid token"),
        ("not-a-jwt", "Invalid token"),
    ],
)
def test_bad_tokens_are_rejected(client: TestClient, token: str, message: str) -> None:
    response = client.get("/v1/model", headers={"Authorization": f"Bearer {token}"})
    assert assert_error(response, 401, "unauthorized")["message"] == message


def test_token_endpoint_is_rate_limited(client_factory: Callable[..., TestClient]) -> None:
    client = client_factory(rate_limit_token_per_minute=2)
    for _ in range(2):
        assert client.post("/v1/auth/token", json={"api_key": API_KEY}).status_code == 200
    response = client.post("/v1/auth/token", json={"api_key": API_KEY})
    assert_error(response, 429, "rate_limited")
    assert 1 <= int(response.headers["retry-after"]) <= 60


def test_scoring_is_rate_limited_per_client(
    client_factory: Callable[..., TestClient], metadata: dict[str, Any]
) -> None:
    client = client_factory(rate_limit_score_per_minute=3)
    headers = {
        "Authorization": f"Bearer {client.post('/v1/auth/token', json={'api_key': API_KEY}).json()['access_token']}"
    }
    for _ in range(3):
        assert client.get("/v1/model", headers=headers).status_code == 200
    assert_error(client.get("/v1/model", headers=headers), 429, "rate_limited")


def test_cors_allowlist(client_factory: Callable[..., TestClient]) -> None:
    client = client_factory(cors_origins="https://app.example.com")
    preflight = {"Access-Control-Request-Method": "POST"}
    ok = client.options("/v1/score", headers={"Origin": "https://app.example.com", **preflight})
    assert ok.headers["access-control-allow-origin"] == "https://app.example.com"
    denied = client.options("/v1/score", headers={"Origin": "https://evil.example.com", **preflight})
    assert "access-control-allow-origin" not in denied.headers


# --- model card and scoring ---------------------------------------------------------------------


def test_model_card_matches_artifact(client: TestClient, auth: dict[str, str], metadata: dict[str, Any]) -> None:
    card = client.get("/v1/model", headers=auth).json()
    assert card["version"] == metadata["version"]
    assert [f["name"] for f in card["features"]] == list(FEATURE_NAMES)
    assert card["metrics"]["test"]["average_precision"] == metadata["metrics"]["test"]["average_precision"]


@pytest.mark.parametrize("ring", [True, False])
def test_score_returns_probability_and_additive_shap(
    client: TestClient, auth: dict[str, str], metadata: dict[str, Any], ring: bool
) -> None:
    ex = example(metadata, ring)
    response = client.post(
        "/v1/score", json={"provider_id": ex["provider_id"], "features": ex["features"]}, headers=auth
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert 0.0 <= body["score"] <= 1.0
    assert body["flagged"] == (body["score"] >= body["threshold"])
    assert body["provider_id"] == ex["provider_id"]
    explanation = body["explanation"]
    contributions = explanation["contributions"]
    assert sorted(c["feature"] for c in contributions) == sorted(FEATURE_NAMES)
    magnitudes = [abs(c["shap"]) for c in contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)
    # SHAP values add up to the model output in log-odds; the score is its logistic transform.
    total = explanation["base_value"] + sum(c["shap"] for c in contributions)
    assert total == pytest.approx(explanation["output_value"], abs=1e-6)
    assert 1 / (1 + math.exp(-total)) == pytest.approx(body["score"], abs=1e-6)


def test_score_without_explanation(client: TestClient, auth: dict[str, str], metadata: dict[str, Any]) -> None:
    body = {"features": example(metadata, False)["features"], "explain": False}
    assert client.post("/v1/score", json=body, headers=auth).json()["explanation"] is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda f: f.pop("max_jaccard"),
        lambda f: f.update(inpatient_share=1.5),
        lambda f: f.update(log_n_claims=-1),
        lambda f: f.update(unknown_feature=1.0),
        lambda f: f.update(mean_log_amount="high"),
    ],
    ids=["missing", "share-above-one", "negative-count", "unknown-field", "not-a-number"],
)
def test_score_validation(client: TestClient, auth: dict[str, str], metadata: dict[str, Any], mutate: Any) -> None:
    features = dict(example(metadata, True)["features"])
    mutate(features)
    error = assert_error(client.post("/v1/score", json={"features": features}, headers=auth), 422, "validation_error")
    assert error["details"][0]["loc"][:2] == ["body", "features"]


def test_score_rejects_non_finite_numbers(client: TestClient, auth: dict[str, str], metadata: dict[str, Any]) -> None:
    features = dict(example(metadata, True)["features"])
    payload = (
        '{"features": '
        + str(features)
        .replace("'", '"')
        .replace(f'"mean_log_amount": {features["mean_log_amount"]}', '"mean_log_amount": NaN')
        + "}"
    )
    response = client.post("/v1/score", content=payload, headers={**auth, "Content-Type": "application/json"})
    assert_error(response, 422, "validation_error")


# --- batch ------------------------------------------------------------------------------------


def test_batch_scores_every_row(client: TestClient, auth: dict[str, str]) -> None:
    sample = SAMPLES / "providers_holdout.csv"
    n_rows = len(sample.read_text().strip().splitlines()) - 1
    response = client.post("/v1/score/batch", files=csv_upload(sample), headers=auth)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["n_rows"] == n_rows == len(body["results"])
    assert body["n_flagged"] == sum(r["flagged"] for r in body["results"])
    assert body["results"][0]["row"] == 1
    assert body["results"][0]["provider_id"].startswith("w")
    assert body["ignored_columns"] == []


def _csv(rows: list[dict[str, Any]], extra: str = "") -> str:
    header = ",".join(["provider_id", *FEATURE_NAMES]) + (f",{extra}" if extra else "")
    lines = [",".join([str(r.get("provider_id", "")), *[str(r[f]) for f in FEATURE_NAMES]]) for r in rows]
    if extra:
        lines = [line + ",x" for line in lines]
    return "\n".join([header, *lines]) + "\n"


def test_batch_reports_ignored_columns_and_matches_single(
    client: TestClient, auth: dict[str, str], metadata: dict[str, Any]
) -> None:
    ex = example(metadata, True)
    body = client.post(
        "/v1/score/batch", files=csv_upload(_csv([{"provider_id": "p1", **ex["features"]}], extra="note")), headers=auth
    ).json()
    single = client.post("/v1/score", json={"features": ex["features"], "explain": False}, headers=auth).json()
    assert body["ignored_columns"] == ["note"]
    assert body["results"][0]["score"] == pytest.approx(single["score"])


def test_batch_rejects_missing_columns(client: TestClient, auth: dict[str, str]) -> None:
    error = assert_error(
        client.post("/v1/score/batch", files=csv_upload("provider_id,log_n_claims\na,1\n"), headers=auth),
        422,
        "missing_columns",
    )
    assert "max_jaccard" in error["details"]["missing"]


def test_batch_rejects_bad_values_with_row_numbers(
    client: TestClient, auth: dict[str, str], metadata: dict[str, Any]
) -> None:
    good = example(metadata, False)["features"]
    bad = {**good, "inpatient_share": "abc"}
    error = assert_error(
        client.post("/v1/score/batch", files=csv_upload(_csv([good, bad])), headers=auth), 422, "invalid_values"
    )
    assert error["details"][0] == {"row": 2, "column": "inpatient_share", "value": "abc", "allowed": [0.0, 1.0]}


def test_batch_limits(client_factory: Callable[..., TestClient], metadata: dict[str, Any]) -> None:
    client = client_factory(max_batch_rows=2, max_upload_bytes=4_000)
    headers = {
        "Authorization": f"Bearer {client.post('/v1/auth/token', json={'api_key': API_KEY}).json()['access_token']}"
    }
    row = example(metadata, False)["features"]
    assert_error(
        client.post("/v1/score/batch", files=csv_upload(_csv([row] * 3)), headers=headers), 413, "too_many_rows"
    )
    big = "x" * 5_000
    assert_error(client.post("/v1/score/batch", files=csv_upload(big), headers=headers), 413, "payload_too_large")


@pytest.mark.parametrize(
    ("content", "code"),
    [(b"\xff\xfe\x00bad", "invalid_csv"), (b"", "invalid_csv"), (b"provider_id\n", "invalid_csv")],
    ids=["not-utf8", "empty", "header-only"],
)
def test_batch_rejects_unparseable_files(client: TestClient, auth: dict[str, str], content: bytes, code: str) -> None:
    files = {"file": ("x.csv", content, "text/csv")}
    assert_error(client.post("/v1/score/batch", files=files, headers=auth), 422, code)


# --- drift ------------------------------------------------------------------------------------


def test_drift_upload_flags_shifted_window_only(client: TestClient, auth: dict[str, str]) -> None:
    holdout = client.post("/v1/drift", files=csv_upload(SAMPLES / "providers_holdout.csv"), headers=auth).json()
    shifted = client.post("/v1/drift", files=csv_upload(SAMPLES / "providers_shifted.csv"), headers=auth).json()
    assert holdout["reference"]["rows"] == 2000
    assert holdout["current"]["source"] == "uploaded window"
    assert len(holdout["features"]) == len(FEATURE_NAMES)
    # A held-out world draws its own specialty price levels, so absolute amounts may move; nothing else should.
    assert {f["feature"] for f in holdout["features"] if f["drifted"]} <= {"mean_log_amount"}
    assert shifted["n_drifted"] >= 10
    by_name = {f["feature"]: f for f in shifted["features"]}
    # The shifted population files twice as many claims per patient.
    assert by_name["patient_mean_claims"]["drifted"] is True
    assert by_name["patient_mean_claims"]["psi_level"] == "significant"


def test_live_drift_needs_traffic_then_reports(client: TestClient, auth: dict[str, str]) -> None:
    assert_error(client.get("/v1/drift", headers=auth), 409, "insufficient_data")
    client.post("/v1/score/batch", files=csv_upload(SAMPLES / "providers_holdout.csv"), headers=auth)
    live = client.get("/v1/drift", headers=auth)
    assert live.status_code == 200
    assert live.json()["current"]["rows"] > 30


def test_drift_upload_needs_enough_rows(client: TestClient, auth: dict[str, str], metadata: dict[str, Any]) -> None:
    rows = [example(metadata, False)["features"]] * 5
    assert_error(client.post("/v1/drift", files=csv_upload(_csv(rows)), headers=auth), 422, "insufficient_data")
