import type { NextRequest } from "next/server";

import { forward, UpstreamError } from "@/lib/server/upstream";

// The API runs on a free instance that sleeps when idle; waking it can take most of a minute.
export const maxDuration = 60;

const ROUTES: Record<string, { GET?: string; POST?: string }> = {
  model: { GET: "/v1/model" },
  score: { POST: "/v1/score" },
  "score/batch": { POST: "/v1/score/batch" },
  drift: { GET: "/v1/drift", POST: "/v1/drift" },
};
const MAX_BODY_BYTES = 2_100_000;

function error(status: number, code: string, message: string): Response {
  return Response.json({ error: { code, message, request_id: null } }, { status });
}

async function handle(request: NextRequest, ctx: RouteContext<"/api/fraudguard/[...path]">): Promise<Response> {
  const { path } = await ctx.params;
  const method = request.method as "GET" | "POST";
  const target = ROUTES[path.join("/")]?.[method];
  if (!target) return error(404, "not_found", "Unknown API route");

  let body: ArrayBuffer | undefined;
  if (method === "POST") {
    const length = Number(request.headers.get("content-length") ?? "0");
    if (length > MAX_BODY_BYTES) return error(413, "payload_too_large", "Upload is too large");
    body = await request.arrayBuffer();
    if (body.byteLength > MAX_BODY_BYTES) return error(413, "payload_too_large", "Upload is too large");
  }

  try {
    const upstream = await forward(target, {
      method,
      body,
      contentType: request.headers.get("content-type"),
      requestId: request.headers.get("x-request-id"),
    });
    const headers = new Headers({ "Content-Type": upstream.headers.get("content-type") ?? "application/json" });
    for (const name of ["x-request-id", "retry-after"]) {
      const value = upstream.headers.get(name);
      if (value) headers.set(name, value);
    }
    return new Response(upstream.body, { status: upstream.status, headers });
  } catch (exc) {
    if (exc instanceof UpstreamError) return error(exc.status, exc.code, exc.message);
    const timedOut = exc instanceof DOMException && exc.name === "TimeoutError";
    return error(
      timedOut ? 504 : 502,
      "upstream_unavailable",
      timedOut ? "The API did not answer in time; it may still be waking up." : "The API could not be reached.",
    );
  }
}

export const GET = handle;
export const POST = handle;
