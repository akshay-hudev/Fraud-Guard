# Serving image for the FraudGuard API: scikit-learn + SHAP, no torch or PyG.
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY requirements/serve.txt /tmp/serve.txt
RUN /opt/venv/bin/pip install -r /tmp/serve.txt

FROM python:3.12-slim
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MODEL_DIR=/app/models/provider-gbm/1.0.0 \
    PORT=8000
RUN useradd --system --uid 10001 --no-create-home app
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY fraudguard/__init__.py fraudguard/features.py fraudguard/artifact.py fraudguard/drift.py fraudguard/
COPY backend/ backend/
COPY models/provider-gbm/1.0.0/ models/provider-gbm/1.0.0/
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/ready' % os.environ['PORT'], timeout=4)"
# JWT_SECRET and API_KEYS must be provided at run time; the app refuses to start without them.
CMD ["sh", "-c", "exec uvicorn backend.main:create_app --factory --host 0.0.0.0 --port \"$PORT\" --no-access-log"]
