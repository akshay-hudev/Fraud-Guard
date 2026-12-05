# FraudGuard

[![CI](https://github.com/akshay-hudev/Fraud-Guard/actions/workflows/ci.yml/badge.svg)](https://github.com/akshay-hudev/Fraud-Guard/actions/workflows/ci.yml)

Healthcare-insurance fraud detection at the provider level: a research benchmark of 16 methods (gradient boosting
with and without graph features, heterogeneous and fraud-specialised graph neural networks) and a small service that
serves the benchmark's best practical model with SHAP explanations and input-drift monitoring.

**Live demo:** [fraudguard-mu.vercel.app](https://fraudguard-mu.vercel.app) (web app) · API at
[fraudguard-api-wmjp.onrender.com/docs](https://fraudguard-api-wmjp.onrender.com/docs). The API runs on a free
instance that sleeps when idle, so the first request after a pause can take up to a minute.

## The problem

Collusive fraud rings (a few providers billing a pool of recruited patients) leave traces in the claims network that
no single claim shows. Graph neural networks are often proposed for this, but it is unclear when they beat tabular
models. The research in this repository measures that, and the service puts the answer into practice: given one
audit window of a provider's activity, how likely is it that the provider belongs to an active ring?

## What the research found

From the manuscript (`fraud_detection_paper.tex`, under review at *Health Information Science and Systems*;
reproduction steps in [`research/README.md`](research/README.md)):

- **Busy rings are easy.** At the default ring volume (ring patients filing 5.7 times the average), per-entity
  aggregates alone reached average precision 0.89–0.92; graph features added up to 0.10 for dense rings.
- **Graph features matter when rings bill little.** At 4–8 ring claims per month, aggregates fell to 0.05–0.42 while
  engineered graph features reached 0.41–0.92 for denser rings.
- **No pure GNN beat gradient boosting with graph features**, averaged over regimes (upper 95% limits ≤ 0.006) or for
  other ring shapes. Pure GNNs trailed by 0.17–0.57 at low volume, also after a wider search; hybrids gained 0.01;
  GNNs were 0.09–0.23 worse on isolated fraud.
- **Leakage inflates results.** Letting ring members recur between training and test inflated performance by up to
  0.60, so every comparison tests on unseen ring members (enforced by the validity tests in `research/tests`).
- **On public provider-labelled data** (Kaggle, CC0), gradient boosting on provider aggregates was best (AP 0.704),
  also for expert-flagged group fraud; graph features did not add to it there.

## What is served, and why

The served model is the paper's practical conclusion: **scikit-learn `HistGradientBoostingClassifier` on 12 provider
aggregates plus 5 shared-patient graph features** (`fraudguard/features.py`), not a GNN. It is the model family that
was never beaten, it needs no graph at inference time once the features are computed, and it runs in a 512 MB
container with exact SHAP explanations (`shap.TreeExplainer`).

**Training data is synthetic.** The public data used in the paper is not redistributed here, so
`python -m fraudguard.training` trains on worlds from the paper's own benchmark generator
(`research/synth/generator.py`): 72 worlds of 6,000 patients and 300 doctors over four six-month audit windows,
drawn over 18 ring regimes (4/8/16 ring claims per month × ring density 0.1/0.5/0.9 × feature shift 0/1). The unit is a
provider in one audit window; the label is membership of a ring active in that window. The split is **by world**, so
test providers, patients and rings never occur in training. Hyperparameters are chosen on validation average
precision from a 16-point grid; the decision threshold maximises F1 on validation. The run is deterministic (repeat
runs give the same model SHA-256).

Results of artifact `models/provider-gbm/1.0.0` on the test split (18 worlds, 21,249 provider-windows, 5.4% positive),
copied from its `metadata.json`:

| Metric | Value |
|---|---|
| Average precision | 0.874 (chance 0.054) |
| ROC-AUC | 0.970 |
| Precision / recall in the top 5% of scores | 0.853 / 0.788 |
| Precision / recall at the threshold 0.388 | 0.889 / 0.766 |
| Brier score | 0.0145 |

| Test AP by ring claims per month | 4 | 8 | 16 | all |
|---|---|---|---|---|
| Aggregates + graph features (served) | 0.684 | 0.945 | 0.989 | 0.874 |
| Aggregates only (same tuning) | 0.498 | 0.928 | 0.989 | 0.809 |

The pattern matches the paper: the graph features earn their place on low-volume rings.

## Architecture

```mermaid
flowchart LR
  subgraph Offline
    G["research/synth/generator.py<br/>synthetic worlds"] --> F["fraudguard/features.py<br/>provider aggregates + shared-patient graph features"]
    F --> T["python -m fraudguard.training<br/>split by world, grid search, ablation"]
    T --> A[("models/provider-gbm/1.0.0<br/>model.joblib · metadata.json · reference.csv")]
  end
  subgraph "API (Docker, Render)"
    A --> S["FastAPI service<br/>checksum + version check at startup"]
    S --> E["/v1/score · /v1/score/batch<br/>probability + SHAP"]
    S --> D["/v1/drift<br/>PSI + KS vs training reference"]
    S --> M["/v1/model · /health · /ready · /metrics"]
  end
  subgraph "Web (Next.js, Vercel)"
    B["Browser"] --> P["/api/fraudguard/* route handler<br/>holds API key, caches JWT"]
  end
  P -- "Bearer JWT" --> S
```

- **One feature definition.** `fraudguard/features.py` defines every feature once (name, group, bounds,
  description). Training computes them, the API validates input against the same bounds, and the web form is generated
  from the model card.
- **Artifact integrity.** Loading verifies the model file's SHA-256 against `metadata.json`, the feature list and the
  scikit-learn version that pickled it; any mismatch keeps `/ready` at 503 and scoring returns 503, never a fake score.
- **Drift on disjoint windows.** The reference window is a 2,000-row sample of the training split stored with the
  artifact; the current window is either an uploaded CSV or the most recent providers scored by the instance. Per
  feature: PSI over reference deciles (≥ 0.10 moderate, ≥ 0.25 significant) and a Bonferroni-adjusted two-sample KS
  test; a feature counts as drifted if its PSI is significant, or moderate with adjusted KS p < 0.01.
- **No credential in the browser.** The web app calls its own route handler, which exchanges a server-side API key for
  a 30-minute JWT and forwards an allowlist of five routes.

## API

| Method and path | Auth | Purpose |
|---|---|---|
| `POST /v1/auth/token` | API key in JSON body | Short-lived HS256 JWT |
| `GET /v1/model` | Bearer | Model card (the artifact's metadata) |
| `POST /v1/score` | Bearer | One provider: probability, decision, SHAP contributions |
| `POST /v1/score/batch` | Bearer | CSV upload (≤ 2 MB, ≤ 5,000 rows), one score per row |
| `GET /v1/drift` | Bearer | Drift of recent traffic (409 until 30 providers were scored) |
| `POST /v1/drift` | Bearer | Drift of an uploaded window |
| `GET /health`, `GET /ready` | none | Liveness; readiness (503 until the artifact is loaded and verified) |
| `GET /metrics` | none | Prometheus counters and latency histograms |

Errors always look like `{"error": {"code", "message", "request_id", "details"?}}` with a matching status (401, 409,
413, 422, 429, 503, 500 without internals). Every response carries `X-Request-ID`, and every request is logged as one
JSON line with method, route, status and duration. Interactive docs are at `/docs`.

```bash
TOKEN=$(curl -s -X POST localhost:8000/v1/auth/token -H 'Content-Type: application/json' \
  -d '{"api_key": "<your key>"}' | python -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
curl -s -X POST localhost:8000/v1/score/batch -H "Authorization: Bearer $TOKEN" \
  -F file=@web/public/samples/providers_holdout.csv
```

## Setup

Requirements: Python 3.12, Node 20.9+ (22 used in CI), Docker for the image.

```bash
python3.12 -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements/dev.txt
cp .env.example .env                                   # then set JWT_SECRET and API_KEYS (see the comments)

uvicorn backend.main:create_app --factory --port 8000  # API on :8000, docs at /docs

cd web && cp .env.example .env.local                   # FRAUDGUARD_API_KEY = the key after "web:" in API_KEYS
npm ci && npm run dev                                  # web app on :3000
```

Retrain the artifact (about 3 minutes on 4 cores; writes `models/provider-gbm/<version>/` and the sample CSVs):

```bash
python -m fraudguard.training --version 1.0.0 --samples web/public/samples
```

Run the container exactly as it is deployed:

```bash
docker build -t fraudguard-api .
docker run --rm -p 8000:8000 --memory 512m --env-file .env fraudguard-api
```

### Environment variables

API (`backend/config.py`; validated at startup, the process exits on any error):

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `JWT_SECRET` | yes | none | HMAC key for tokens, at least 32 characters |
| `API_KEYS` | yes | none | Comma-separated `client:key` pairs, keys at least 24 characters |
| `CORS_ORIGINS` | no | empty (no CORS) | Comma-separated explicit origins; `*` is rejected |
| `MODEL_DIR` | no | `models/provider-gbm/1.0.0` | Artifact folder |
| `JWT_TTL_MINUTES` | no | 30 | Token lifetime |
| `MAX_UPLOAD_BYTES` / `MAX_BATCH_ROWS` | no | 2000000 / 5000 | Upload limits |
| `DRIFT_WINDOW_SIZE` | no | 2000 | Recent providers kept for `GET /v1/drift` |
| `RATE_LIMIT_TOKEN_PER_MINUTE` | no | 10 | Per client IP (behind a proxy, see `FORWARDED_ALLOW_IPS`) |
| `RATE_LIMIT_SCORE_PER_MINUTE` / `RATE_LIMIT_UPLOAD_PER_MINUTE` | no | 120 / 20 | Per API client |
| `LOG_LEVEL` | no | `INFO` | |
| `METRICS_ENABLED` | no | `true` | Expose `/metrics` |
| `FORWARDED_ALLOW_IPS` | no | `127.0.0.1` | Read by uvicorn: proxies whose `X-Forwarded-For` is trusted for the client IP |

Web (`web/.env.example`; server-side only, never sent to the browser):

| Variable | Meaning |
|---|---|
| `FRAUDGUARD_API_URL` | Base URL of the API, e.g. `https://fraudguard-api.onrender.com` |
| `FRAUDGUARD_API_KEY` | The key of a client listed in the API's `API_KEYS` |

## Testing

```bash
ruff check . && ruff format --check . && mypy      # lint and types (blocking in CI)
python -m pytest tests                              # 63 tests: API via TestClient, core, training smoke run
python -m pytest research/tests                     # research validity tests (needs research/requirements.txt)
cd web && npm run lint && npm run typecheck && npm run build
```

`tests/test_api.py` exercises the app in process through FastAPI's `TestClient` (no live server): token exchange,
expired / forged / revoked tokens, rate limits, CORS allowlist, validation of every boundary (JSON and CSV), SHAP
additivity against the returned score, upload limits, drift on the held-out and shifted windows, readiness without a
model and the JSON 500. `tests/test_training.py` trains a tiny model end to end and checks that the run is
deterministic. CI (`.github/workflows/ci.yml`) runs these, the research validity tests, a container build that must
refuse to start without secrets and must serve a batch and a drift request under a 512 MB limit, and the web build.

## Deployment

Both parts deploy from `main` (links at the top):

- **API on Render** (free web service in Virginia, runtime Docker, `Dockerfile` at the root, health check path
  `/ready`; `render.yaml` describes it). Set `JWT_SECRET` (generated), `API_KEYS=web:<random 32+ chars>` and
  `FORWARDED_ALLOW_IPS` to the proxies in front of the app (Render's internal `10.0.0.0/8`, `127.0.0.1` and
  Cloudflare's published ranges, listed in `render.yaml`), so rate limits and logs see the caller's IP rather than a
  proxy's; a client-supplied `X-Forwarded-For` entry is ignored. On the free instance after a batch, a drift check and single scores: 141 MiB
  memory; single-provider requests with SHAP took 7-8 ms in the service. Measured locally in
  the image under `--memory 512m`: 135 MiB after startup, 137 MiB after batch, drift and 50 single-score requests;
  single-provider requests with SHAP took 24 ms (median) and 55 ms (95th percentile) end to end on a laptop. A free
  instance sleeps when idle, so the first request after a pause can take up to a minute; the web app says so.
- **Web on Vercel** (root directory `web`, framework Next.js, functions in `iad1` next to the API), with
  `FRAUDGUARD_API_URL` and `FRAUDGUARD_API_KEY` set as server-side environment variables. The browser never calls the
  API directly, so `CORS_ORIGINS` can stay empty.

## Repository layout

```
fraudguard/        features, training, artifact schema and loading, drift statistics (no torch)
backend/           FastAPI service: config, auth and rate limits, errors, logging and metrics, routes
web/               Next.js app (model card, scoring, batch, drift) with a server-side API proxy
models/            versioned artifacts (provider-gbm/1.0.0)
tests/             pytest suite for fraudguard and the API
research/          the manuscript's code: synthetic benchmark, 16 methods, Kaggle validation, validity tests
results/           every table, figure and run record behind the manuscript (with provenance)
paper/             manuscript PDFs, the pre-submission audit, review-round analysis plans and run scripts
data/raw/          the small legacy 2,100-claim dataset re-analysed in the manuscript
training/          generator of data/raw (kept as its provenance)
```

The Streamlit dashboard, the earlier 70-endpoint demo API, the legacy training pipeline and the `logs/` and
`archive/` dumps were removed from `main`; they remain available at the tag
[`hiss-submission-v2`](https://github.com/akshay-hudev/Fraud-Guard/tree/hiss-submission-v2). `results/` stays on
`main` because the manuscript's figures, `verify.py` and later research stages read it.

## Limitations

- **The served model has only seen synthetic data.** Its metrics describe the benchmark generator, not real claims;
  on the public data the paper found graph features did not help. Treat scores as a demonstration of the method.
- **Features must be computed upstream.** The API scores provider feature vectors; turning raw claims into them is
  done by `fraudguard.features.provider_features`, which this service does not expose as an endpoint.
- **Ring membership only.** The label is collusive-ring membership; isolated upcoding by a single provider is a
  different task the model was not trained for.
- **Single instance state.** Rate limits and the recent-traffic drift window live in process memory: they reset on
  restart and are per instance. A multi-instance deployment would need a shared store (for example Redis) and a
  persisted feature log. All visitors of the web app share its one API client, and so its rate limits.
- **Pickled model.** The artifact is a joblib pickle, loaded only after its checksum matches the committed metadata;
  it is trusted code, not untrusted input.
- **No alerting.** Drift is computed on request and written to the JSON log; nothing pages anyone or triggers
  retraining.

## License

MIT (see `LICENSE`). The Kaggle data used in the paper is CC0 and is downloaded separately; the group-fraud flags
from RDPGL are GPL-3.0 and are not redistributed.
