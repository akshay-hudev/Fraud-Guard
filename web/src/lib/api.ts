/** Types and browser-side helpers for the FraudGuard API, reached through /api/fraudguard (see route.ts). */

export type FeatureInfo = {
  name: string;
  group: "P" | "G";
  label: string;
  description: string;
  minimum: number;
  maximum: number;
};

export type EvalMetrics = {
  n: number;
  n_positive: number;
  prevalence: number;
  average_precision: number;
  roc_auc: number;
  brier: number;
  precision: number;
  recall: number;
  f1: number;
  budget_fraction: number;
  precision_at_budget: number;
  recall_at_budget: number;
};

export type AblationRow = {
  feature_set: string;
  features: string[];
  validation_average_precision: number;
  test_average_precision: number;
  test_roc_auc: number;
  test_average_precision_by_volume: Record<string, number>;
};

export type Example = {
  provider_id: string;
  description: string;
  is_ring_member: boolean;
  features: Record<string, number>;
};

export type SplitInfo = { world_seeds: number[]; n_rows: number; n_providers: number; n_positive: number; sha256: string };

export type ModelCard = {
  name: string;
  version: string;
  created_utc: string;
  git_commit: string;
  model_class: string;
  hyperparameters: Record<string, number | string>;
  selection: string;
  features: FeatureInfo[];
  threshold: number;
  threshold_rule: string;
  output: string;
  training_data: {
    source: string;
    description: string;
    label: string;
    unit: string;
    regimes: Record<string, number>[];
    splits: Record<"train" | "val" | "test", SplitInfo>;
  };
  metrics: Record<"val" | "test", EvalMetrics>;
  ablation: AblationRow[];
  library_versions: Record<string, string>;
  model_sha256: string;
  examples: Example[];
};

export type Contribution = { feature: string; label: string; value: number; shap: number };

export type ScoreResponse = {
  provider_id: string | null;
  score: number;
  flagged: boolean;
  threshold: number;
  model_version: string;
  explanation: { base_value: number; output_value: number; contributions: Contribution[] } | null;
};

export type BatchResponse = {
  model_version: string;
  threshold: number;
  n_rows: number;
  n_flagged: number;
  ignored_columns: string[];
  results: { row: number; provider_id: string | null; score: number; flagged: boolean }[];
};

export type FeatureDrift = {
  feature: string;
  psi: number;
  psi_level: "stable" | "moderate" | "significant";
  ks_statistic: number;
  ks_pvalue_adjusted: number;
  reference_mean: number;
  current_mean: number;
  drifted: boolean;
};

export type DriftResponse = {
  model_version: string;
  reference: { source: string; rows: number };
  current: { source: string; rows: number };
  n_drifted: number;
  rule: string;
  features: FeatureDrift[];
};

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public details: unknown = null,
    public requestId: string | null = null,
  ) {
    super(message);
  }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/fraudguard/${path}`, { ...init, cache: "no-store" });
  } catch {
    throw new ApiError(0, "network_error", "Could not reach the server. Check your connection and try again.");
  }
  const text = await response.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }
  if (!response.ok) {
    const err = (body as { error?: { code?: string; message?: string; details?: unknown; request_id?: string } })?.error;
    throw new ApiError(
      response.status,
      err?.code ?? "error",
      err?.message ?? `Request failed (${response.status})`,
      err?.details ?? null,
      err?.request_id ?? response.headers.get("x-request-id"),
    );
  }
  return body as T;
}

export function uploadCsv<T>(path: string, file: File): Promise<T> {
  const form = new FormData();
  form.append("file", file);
  return api<T>(path, { method: "POST", body: form });
}
