"""API-key exchange for short-lived JWTs, bearer-token verification and per-client rate limiting."""

from __future__ import annotations

import hmac
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Annotated

import jwt
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .config import Settings
from .errors import APIError

ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class Principal:
    client_id: str


def client_for_key(settings: Settings, api_key: str) -> str | None:
    """Constant-time comparison against every configured key."""
    match = None
    for key, client in settings.clients.items():
        if hmac.compare_digest(key.encode(), api_key.encode()):
            match = client
    return match


def issue_token(settings: Settings, client_id: str) -> str:
    now = int(time.time())
    claims = {
        "sub": client_id,
        "iat": now,
        "nbf": now,
        "exp": now + settings.jwt_ttl_minutes * 60,
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm=ALGORITHM)


def _unauthorized(message: str) -> APIError:
    return APIError(401, "unauthorized", message, headers={"WWW-Authenticate": "Bearer"})


def require_principal(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized("Missing bearer token")
    settings: Settings = request.app.state.settings
    try:
        claims = jwt.decode(
            credentials.credentials,
            settings.jwt_secret.get_secret_value(),
            algorithms=[ALGORITHM],
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized("Token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise _unauthorized("Invalid token") from exc
    if claims["sub"] not in settings.clients.values():
        raise _unauthorized("Unknown client")  # key was revoked after the token was issued
    return Principal(client_id=claims["sub"])


class RateLimiter:
    """Fixed one-minute windows per (bucket, client). In memory: correct for a single instance only."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window = window_seconds
        self._counts: dict[tuple[str, str], tuple[float, int]] = {}
        self._lock = threading.Lock()

    def hit(self, bucket: str, client: str, limit: int) -> float | None:
        """Count one request; return seconds until the window resets if the limit is exceeded."""
        now = time.monotonic()
        with self._lock:
            if len(self._counts) > 10_000:
                self._counts = {k: v for k, v in self._counts.items() if now - v[0] < self.window}
            start, count = self._counts.get((bucket, client), (now, 0))
            if now - start >= self.window:
                start, count = now, 0
            if count >= limit:
                return self.window - (now - start)
            self._counts[(bucket, client)] = (start, count + 1)
            return None


def enforce(request: Request, bucket: str, client: str, limit: int) -> None:
    retry_after = request.app.state.rate_limiter.hit(bucket, client, limit)
    if retry_after is not None:
        raise APIError(
            429,
            "rate_limited",
            f"Rate limit of {limit} requests per minute exceeded",
            headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
        )


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"
