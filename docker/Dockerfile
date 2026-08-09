# =============================================================================
# Sea-ice and Lead Classification — Multi-stage Dockerfile
#
# Stages
# ------
#   base    Python + system libs shared by all stages
#   train   Full training environment (TF, Airflow, ETL tools)
#   serve   Lean inference API (FastAPI + MLflow client only)
#
# Build examples
# --------------
#   docker build --target train -t sic-train:latest -f docker/Dockerfile .
#   docker build --target serve -t sic-serve:latest -f docker/Dockerfile .
#
# Normally you do not build by hand — `make setup` (docker compose up -d --build)
# builds both stages and starts the stack.
#
# Requires BuildKit (the default in Docker 23+) for the pip cache mounts below.
# =============================================================================

# ── Stage 1: base ─────────────────────────────────────────────────────────────
FROM python:3.11-slim AS base

LABEL org.opencontainers.image.source="https://github.com/ucfbsbh/sea-ice-lead-classification"
LABEL org.opencontainers.image.description="Sea-ice and Lead Classification pipeline"

# NOTE: PIP_NO_CACHE_DIR is deliberately NOT set. Every pip layer below uses a
# BuildKit cache mount instead, so wheels persist between builds (fast rebuilds)
# without ever landing in an image layer (no size cost).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Runtime system libraries only. rasterio / netCDF4 / pyproj ship manylinux
# wheels that bundle their own GDAL / HDF5 / PROJ, so the multi-hundred-MB
# -dev packages are not needed.
#   curl      — used by the compose healthchecks
#   libexpat1 — rasterio's bundled GDAL links against it and it is NOT in
#               python:3.11-slim; without it `import rasterio` fails with
#               "libexpat.so.1: cannot open shared object file"
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        libexpat1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Non-root user for security
RUN useradd --create-home --shell /bin/bash sic
RUN chown -R sic:sic /app


# ── Stage 2: train ─────────────────────────────────────────────────────────────
FROM base AS train

# Dependency install.
#
# If requirements-lock.txt exists it is used verbatim — a full `pip freeze` of a
# known-good resolve. That makes the build both fast (no resolution work) and
# reproducible (identical versions every time). Generate/refresh it with:
#
#     docker compose --profile training run --rm train pip freeze > requirements-lock.txt
#
# Otherwise pip resolves requirements.txt from scratch. That path works but is
# slow, and two builds weeks apart can produce different environments.
#
# NOTE: Airflow's published constraints file is deliberately NOT used here.
# The 2.11.2 file is the "eager-upgrade" variant and pins versions that have no
# cp311 distribution at all (scipy==1.17.1, kiwisolver), so it cannot be applied
# to this image. The lock file gives the same determinism without that problem.
COPY requirements.txt requirements-lock.tx[t] ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip \
    && if [ -f requirements-lock.txt ]; then \
           echo "Installing from requirements-lock.txt (pinned)"; \
           pip install -r requirements-lock.txt; \
       else \
           echo "No lock file — resolving requirements.txt"; \
           pip install -r requirements.txt; \
       fi

# Copy source. Only airflow/dags/ is baked in — the rest of airflow/ is mutable
# runtime state (airflow.db, logs, generated airflow.cfg) and is bind-mounted.
COPY --chown=sic:sic src/           src/
COPY --chown=sic:sic configs/       configs/
COPY --chown=sic:sic airflow/dags/  airflow/dags/
COPY --chown=sic:sic tests/         tests/
COPY --chown=sic:sic pytest.ini     .
COPY --chown=sic:sic setup.cfg      .
COPY --chown=sic:sic Makefile       .
COPY --chown=sic:sic pyproject.toml .

# Register src/ as an editable package (matches the documented local setup)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-deps -e .

# Writable runtime dirs (compose bind-mounts over these; they must exist and be
# owned by `sic` so a fresh run without mounts still works)
RUN mkdir -p /app/airflow/logs /app/logs /app/data /app/models /app/reports /mlflow \
    && chown -R sic:sic /app /mlflow

ENV PYTHONPATH=/app

USER sic

# Default: show help; override CMD at runtime
CMD ["python", "-m", "src.models.train", "--help"]


# ── Stage 3: serve ─────────────────────────────────────────────────────────────
FROM base AS serve

# Install lean serving dependencies only.
# Shares the same pip cache as the train stage, so the large wheels (TensorFlow
# in particular) are already downloaded and install from cache, not from PyPI.
COPY requirements-serve.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && pip install -r requirements-serve.txt

COPY --chown=sic:sic src/serving/  src/serving/
COPY --chown=sic:sic src/utils/    src/utils/
COPY --chown=sic:sic src/__init__.py src/__init__.py
# src/models/ is required at *inference* time, not just training: sklearn
# champions (rf, poly, gp) are cloudpickled, and the pickle stores a reference
# to src.models.model.<Class>. Without this the API crashes on startup with
# "ModuleNotFoundError: No module named 'src.models'" as soon as a champion
# exists. model.py only imports numpy + sklearn at module level (TensorFlow and
# GPy are imported lazily inside the classes), so this stays lean.
COPY --chown=sic:sic src/models/   src/models/
COPY --chown=sic:sic configs/      configs/

ENV PYTHONPATH=/app \
    # Override at runtime to point at your MLflow server or local store
    MLFLOW_TRACKING_URI=file:///app/logs/mlflow/mlruns \
    # Registry name matches MODEL_PREFIX_champion registered by train.py
    MLFLOW_REGISTRY_NAME=MLModel \
    API_PORT=8000

USER sic

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["sh", "-c", "uvicorn src.serving.app:app --host 0.0.0.0 --port ${API_PORT}"]
