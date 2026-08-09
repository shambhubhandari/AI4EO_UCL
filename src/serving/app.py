"""
FastAPI serving application — Sea-ice and Lead Classification.

Endpoints
---------
POST /predict        JSON batch — flat (N×189) or nested (N×3×3×21) input.
POST /predict/image  Upload a .npy scene (H×W×21) → PNG spatial map + stats.
GET  /health         Liveness + readiness probe.
GET  /model_info     Metadata about the currently loaded model.

Run locally
-----------
    export PYTHONPATH=$(pwd)
    export MLFLOW_TRACKING_URI=file://$(pwd)/mlruns
    uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload

Or:
    make serve

Example — JSON predict:
    curl -s -X POST http://localhost:8000/predict \\
         -H "Content-Type: application/json" \\
         -d '{"X": [[0.8]*189]}' | python -m json.tool

Example — image predict:
    curl -s -X POST http://localhost:8000/predict/image \\
         -F "file=@data/raw/chunks/S3A_OL_1_EFR____20180307_chunk_2.npy" \\
         | python -m json.tool
"""
from __future__ import annotations

import base64
import io
import logging
import time
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, field_validator
from src.utils.mlflow_utils import (CHAMPION_ALIAS, REGISTRY_NAME,
                                    load_champion_model, setup_mlflow_tracking)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("sic.serving")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PATCH_SIZE = 3  # spatial patch size used during training
N_BANDS = 21  # OLCI spectral bands
N_FEATURES = PATCH_SIZE * PATCH_SIZE * N_BANDS  # 189

# Colours for spatial map PNG (BGR-style tuples for PIL RGBA)
_COLOUR_ICE = (52, 152, 219, 255)  # blue   — sea_ice
_COLOUR_LEAD = (231, 76, 60, 255)  # red    — lead
_COLOUR_NA = (44, 62, 80, 80)  # dark   — no-data / padding

# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    """Batch JSON prediction request. Each row must be 189 floats (3×3×21)."""

    X: List[List[float]]

    @field_validator("X")
    @classmethod
    def validate_input(cls, v):
        if not v:
            raise ValueError("X must not be empty")
        for i, row in enumerate(v):
            if len(row) != N_FEATURES:
                raise ValueError(
                    f"Row {i}: expected {N_FEATURES} features (3×3×21), got {len(row)}"
                )
            if not all(np.isfinite(val) for val in row):
                raise ValueError(f"Row {i}: all feature values must be finite")
        return v


class PredictResponse(BaseModel):
    n_samples: int
    class_labels: List[int]  # 0 = sea_ice, 1 = lead
    class_names: List[str]  # human-readable
    probabilities: Optional[List[List[float]]]  # [[p_ice, p_lead], …] or null
    n_ice: int
    n_lead: int
    ice_fraction: float
    lead_fraction: float
    model: str
    latency_ms: float


class ImagePredictResponse(BaseModel):
    """Response for the /predict/image endpoint."""

    n_patches: int
    n_ice: int
    n_lead: int
    ice_fraction: float
    lead_fraction: float
    map_shape: List[int]  # [H_out, W_out]
    map_png: str  # base64-encoded PNG spatial map
    model: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_uri: Optional[str]


class ModelInfoResponse(BaseModel):
    model_name: str
    model_uri: str
    alias: str
    flat_input: bool
    input_shape: str


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

_state: dict = {}


def _run_inference(X_flat):
    """
    Run the loaded pyfunc model and split output into (labels, probabilities).

    MLflow pyfunc wraps models differently by flavour:
    - Keras  (cnn/nn/vit): predict() returns (N, 2) probability array.
    - sklearn (rf/poly/gp): predict() returns (N,) class labels.

    Returns
    -------
    labels : ndarray shape (N,) — integer class labels
    proba  : ndarray shape (N, 2) or None
    """
    model = _state["model"]
    X_in = X_flat if _state["flat_input"] else X_flat.reshape(-1, PATCH_SIZE, PATCH_SIZE, N_BANDS)

    raw = model.predict(X_in)

    # Normalise: pandas DataFrame → numpy
    if hasattr(raw, "values"):
        raw = raw.values

    raw = np.asarray(raw, dtype=float)

    if raw.ndim == 2 and raw.shape[1] == 2:
        # Keras pyfunc: (N, 2) probability output → derive labels
        proba = raw
        labels = np.argmax(raw, axis=1).astype(int)
    else:
        # sklearn pyfunc: (N,) class labels, no probabilities available
        labels = raw.flatten().astype(int)
        proba = None

    return labels, proba


def _build_spatial_map(label_map):
    """
    Render a (H, W) integer label map as a colour-coded PNG.
    Returns a base64-encoded PNG string.
    """
    from PIL import Image

    H, W = label_map.shape
    rgba = np.full((H, W, 4), _COLOUR_NA, dtype=np.uint8)

    rgba[label_map == 0] = _COLOUR_ICE
    rgba[label_map == 1] = _COLOUR_LEAD

    img = Image.fromarray(rgba, mode="RGBA")

    # Upscale small maps so they are visible in a browser
    scale = max(1, min(4, 800 // max(H, W)))
    if scale > 1:
        img = img.resize((W * scale, H * scale), Image.Resampling.NEAREST)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Lifespan — model loading + warmup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app):
    """Load champion model from MLflow registry; run a warmup prediction."""
    setup_mlflow_tracking()
    _state["model_name"] = REGISTRY_NAME
    try:
        model, uri = load_champion_model(REGISTRY_NAME)
        _state["model"] = model
        _state["model_uri"] = uri

        # Detect flat vs spatial input from MLflow signature
        flat = False
        try:
            sig = model.metadata.signature
            if sig and sig.inputs:
                spec = sig.inputs.inputs[0]
                shape = getattr(spec, "shape", None)
                if shape is not None and len(shape) == 2 and shape[-1] == N_FEATURES:
                    flat = True
        except Exception:
            pass
        _state["flat_input"] = flat

        # Warmup — avoids cold-start latency on first real request
        dummy = np.zeros((1, N_FEATURES), dtype=np.float32)
        try:
            _run_inference(dummy)
            log.info("Warmup prediction OK")
        except Exception as exc:
            log.warning("Warmup prediction failed (non-fatal): %s", exc)

        log.info("Model loaded: %s  (flat_input=%s)", uri, flat)

    except RuntimeError as exc:
        log.warning("Could not load model on startup: %s", exc)
        _state["model"] = None
        _state["model_uri"] = None
        _state["flat_input"] = False

    yield
    _state.clear()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Sea-ice and Lead Classification API",
    description=(
        "Classifies Sentinel-3 OLCI patches as **sea_ice (0)** or **lead (1)**.\n\n"
        "- `POST /predict` — JSON batch (N × 189 floats)\n"
        "- `POST /predict/image` — Upload a `.npy` scene (H × W × 21) for a full spatial map"
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health():
    """Liveness + readiness probe."""
    return HealthResponse(
        status="ok",
        model_loaded=_state.get("model") is not None,
        model_uri=_state.get("model_uri"),
    )


@app.get("/model_info", response_model=ModelInfoResponse)
def model_info():
    """Return metadata about the currently loaded model."""
    if _state.get("model") is None:
        raise HTTPException(status_code=503, detail="No model loaded")
    uri = _state.get("model_uri", "")
    return ModelInfoResponse(
        model_name=_state["model_name"],
        model_uri=uri,
        alias=CHAMPION_ALIAS,
        flat_input=_state["flat_input"],
        input_shape=f"(N, {N_FEATURES})  [flat]"
        if _state["flat_input"]
        else f"(N, {PATCH_SIZE}, {PATCH_SIZE}, {N_BANDS})  [spatial]",
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request):
    """
    Batch classification from JSON feature vectors.

    Each row must be **189 floats** (3 × 3 spatial pixels × 21 OLCI bands,
    row-major order: pixel 0 all bands, pixel 1 all bands, …).

    Returns class labels, per-class probabilities (if available),
    counts, and fractions.
    """
    if _state.get("model") is None:
        raise HTTPException(status_code=503, detail="No model loaded")

    t0 = time.perf_counter()
    X_flat = np.array(request.X, dtype=np.float32)

    labels, proba = _run_inference(X_flat)

    n_ice = int((labels == 0).sum())
    n_lead = int((labels == 1).sum())
    N = len(labels)

    return PredictResponse(
        n_samples=N,
        class_labels=labels.tolist(),
        class_names=["sea_ice" if label == 0 else "lead" for label in labels],
        probabilities=proba.tolist() if proba is not None else None,
        n_ice=n_ice,
        n_lead=n_lead,
        ice_fraction=round(n_ice / N, 4) if N else 0.0,
        lead_fraction=round(n_lead / N, 4) if N else 0.0,
        model=_state.get("model_uri", "unknown"),
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


@app.post("/predict/image", response_model=ImagePredictResponse)
async def predict_image(
    # NOTE: these two annotations are load-bearing, not documentation. FastAPI
    # reads them to build the request schema: without `int`, `stride` arrives as
    # a string and applying ge/le raises TypeError -> HTTP 500 for ANY explicit
    # ?stride= value. Do not remove them.
    file: UploadFile = File(..., description="NumPy .npy file — shape (H, W, 21) float32"),
    stride: int = Query(
        default=1, ge=1, le=10, description="Patch stride (1=dense, 3=non-overlapping)"
    ),
):
    """
    Upload a processed Sentinel-3 OLCI chunk (`.npy`, shape H × W × 21) and
    receive a **colour-coded PNG spatial map** together with classification statistics.

    The server extracts all valid `3×3` patches with the given `stride`,
    runs batch inference, and reconstructs the spatial label map.

    - Blue  → **sea_ice (0)**
    - Red   → **lead (1)**

    The PNG is base64-encoded in the `map_png` field of the JSON response.

    Accepted file: output of `src/data/transform.py` —
        `data/raw/chunks/S3A_OL_1_EFR____*_chunk_N.npy`
    """
    if _state.get("model") is None:
        raise HTTPException(status_code=503, detail="No model loaded")

    # ── Load array ────────────────────────────────────────────────────────────
    if not file.filename.endswith(".npy"):
        raise HTTPException(
            status_code=422,
            detail="Only .npy files are accepted. "
            "Upload the output of src/data/transform.py (shape H×W×21).",
        )
    raw_bytes = await file.read()
    try:
        scene = np.load(io.BytesIO(raw_bytes)).astype(np.float32)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not load .npy file: {exc}")

    if scene.ndim != 3 or scene.shape[2] != N_BANDS:
        raise HTTPException(
            status_code=422,
            detail=f"Expected shape (H, W, {N_BANDS}), got {scene.shape}",
        )
    if not np.isfinite(scene).all():
        raise HTTPException(status_code=422, detail="Array contains NaN or Inf values")

    H, W, _ = scene.shape
    half = PATCH_SIZE // 2  # = 1 for patch_size=3

    # ── Extract patches ───────────────────────────────────────────────────────
    t0 = time.perf_counter()

    # Valid centre pixels (avoids border)
    row_centers = range(half, H - half, stride)
    col_centers = range(half, W - half, stride)
    H_out = len(row_centers)
    W_out = len(col_centers)

    if H_out == 0 or W_out == 0:
        raise HTTPException(
            status_code=422,
            detail=f"Image too small ({H}×{W}) for patch_size={PATCH_SIZE} with stride={stride}.",
        )

    # Pre-allocate patch array
    n_patches = H_out * W_out
    patches = np.empty((n_patches, PATCH_SIZE, PATCH_SIZE, N_BANDS), dtype=np.float32)
    idx = 0
    for r in row_centers:
        for c in col_centers:
            patches[idx] = scene[r - half : r + half + 1, c - half : c + half + 1, :]
            idx += 1

    # ── Batch inference ───────────────────────────────────────────────────────
    BATCH = 2048
    all_labels = []
    X_flat_all = patches.reshape(n_patches, N_FEATURES)

    for start in range(0, n_patches, BATCH):
        chunk = X_flat_all[start : start + BATCH]
        labels_chunk, _ = _run_inference(chunk)
        all_labels.append(labels_chunk)

    labels = np.concatenate(all_labels).reshape(H_out, W_out)

    # ── Statistics ────────────────────────────────────────────────────────────
    n_ice = int((labels == 0).sum())
    n_lead = int((labels == 1).sum())
    total = n_ice + n_lead

    # ── Build PNG map ─────────────────────────────────────────────────────────
    map_png = _build_spatial_map(labels)

    latency = round((time.perf_counter() - t0) * 1000, 1)
    log.info(
        "Image predict: %s — %dx%d scene → %dx%d map, %d patches, " "ice=%.1f%%, latency=%.0fms",
        file.filename,
        H,
        W,
        H_out,
        W_out,
        n_patches,
        100 * n_ice / total if total else 0,
        latency,
    )

    return ImagePredictResponse(
        n_patches=n_patches,
        n_ice=n_ice,
        n_lead=n_lead,
        ice_fraction=round(n_ice / total, 4) if total else 0.0,
        lead_fraction=round(n_lead / total, 4) if total else 0.0,
        map_shape=[H_out, W_out],
        map_png=map_png,
        model=_state.get("model_uri", "unknown"),
        latency_ms=latency,
    )
