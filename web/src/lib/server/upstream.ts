import "server-only";

/**
 * Server-side client for the FraudGuard API (backend-for-frontend).
 *
 * The browser never sees the API key or the JWT: route handlers exchange
 * FRAUDGUARD_API_KEY for a short-lived token, cache it until shortly before it
 * expires, and forward allow-listed calls to FRAUDGUARD_API_URL.
 */

type CachedToken = { value: string; expiresAt: number };

let cached: CachedToken | null = null;
let pending: Promise<string> | null = null;

export class UpstreamError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

function config(): { url: string; key: string } {
  const url = process.env.FRAUDGUARD_API_URL?.replace(/\/+$/, "");
  const key = process.env.FRAUDGUARD_API_KEY;
  if (!url || !key) {
    throw new UpstreamError(500, "not_configured", "FRAUDGUARD_API_URL and FRAUDGUARD_API_KEY must be set");
  }
  return { url, key };
}

async function fetchToken(url: string, key: string): Promise<string> {
  const response = await fetch(`${url}/v1/auth/token`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ api_key: key }),
    cache: "no-store",
    signal: AbortSignal.timeout(55_000),
  });
  if (!response.ok) {
    throw new UpstreamError(502, "upstream_auth_failed", `API rejected the server's credentials (${response.status})`);
  }
  const body = (await response.json()) as { access_token: string; expires_in: number };
  cached = { value: body.access_token, expiresAt: Date.now() + (body.expires_in - 60) * 1000 };
  return body.access_token;
}

async function token(url: string, key: string, refresh = false): Promise<string> {
  if (!refresh && cached && cached.expiresAt > Date.now()) return cached.value;
  pending ??= fetchToken(url, key).finally(() => {
    pending = null;
  });
  return pending;
}

/** Forward a request to the API with a bearer token; retries once if the token was rejected. */
export async function forward(path: string, init: { method: string; body?: BodyInit; contentType?: string | null; requestId?: string | null }): Promise<Response> {
  const { url, key } = config();
  const send = async (refresh: boolean) => {
    const headers: Record<string, string> = { Authorization: `Bearer ${await token(url, key, refresh)}` };
    if (init.contentType) headers["Content-Type"] = init.contentType;
    if (init.requestId) headers["X-Request-ID"] = init.requestId;
    return fetch(`${url}${path}`, {
      method: init.method,
      headers,
      body: init.body,
      cache: "no-store",
      signal: AbortSignal.timeout(55_000),
    });
  };
  let response = await send(false);
  if (response.status === 401) {
    cached = null;
    response = await send(true);
  }
  return response;
}
