"""
api.py

FastAPI serving layer for the toxic comment classifier.

Endpoints:
  POST   /predict            — single comment inference
  POST   /predict/batch      — batch inference
  GET    /health             — liveness + MongoDB connectivity
  GET    /experiments        — query training run history from MongoDB
  GET    /thresholds         — current per-label thresholds
  PATCH  /thresholds         — update a single label threshold

Startup (lifespan):
  - Load ToxicInferenceEngine
  - Call mongo_client.build_indexes()
  - Log startup event
"""

import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

from src.config import settings, LABELS

# ---------------------------------------------------------------------------
# Shared state — populated on startup
# ---------------------------------------------------------------------------

_engine = None  # ToxicInferenceEngine instance


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager (replaces deprecated on_event).
    Runs startup logic before yield, teardown after yield.
    """
    global _engine

    logger.info("Starting Toxic Comment Classifier API …")

    # Build MongoDB indexes
    try:
        from src.mongo_client import build_indexes, async_log_prediction

        build_indexes()
    except Exception as exc:
        logger.warning(f"MongoDB index build failed (is Mongo running?): {exc}")

    # Load inference engine
    try:
        from src.inference import ToxicInferenceEngine

        _engine = ToxicInferenceEngine(model_type="ensemble")
        logger.success("Inference engine loaded (ensemble).")
    except Exception as exc:
        logger.error(f"Failed to load inference engine: {exc}")
        _engine = None

    # Log startup event to Mongo
    try:
        from src.mongo_client import get_async_db

        db = get_async_db()
        await db.events.insert_one(
            {
                "event": "api_startup",
                "model_type": "ensemble",
                "labels": LABELS,
            }
        )
    except Exception as exc:
        logger.debug(f"Startup event log skipped: {exc}")

    yield  # ← application runs here

    logger.info("API shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Toxic Comment Classifier",
    description=(
        "Multi-label toxic comment classification API. "
        "Fine-tuned DistilBERT + BERT/Keras + TF-IDF ensemble."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000, example="You are an idiot!")
    return_probs: bool = Field(False, description="Include raw probabilities in response")


class PredictResponse(BaseModel):
    predictions: dict[str, bool]
    probabilities: dict[str, float] | None = None
    is_any_toxic: bool
    latency_ms: float


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=256)
    return_probs: bool = False


class ThresholdPatchRequest(BaseModel):
    label: str = Field(..., example="threat")
    threshold: float = Field(..., ge=0.0, le=1.0, example=0.3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_engine():
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail="Inference engine not loaded. Check server logs.",
        )
    return _engine


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(req: PredictRequest):
    """
    Classify a single comment across all 6 toxicity labels.
    """
    engine = _require_engine()
    t0 = time.perf_counter()

    results = engine.predict(
        [req.text],
        return_probs=req.return_probs,
        log_to_mongo=True,
    )

    latency_ms = (time.perf_counter() - t0) * 1000
    r = results[0]

    return PredictResponse(
        predictions=r["predictions"],
        probabilities=r.get("probabilities"),
        is_any_toxic=r["is_any_toxic"],
        latency_ms=round(latency_ms, 2),
    )


@app.post("/predict/batch", tags=["Inference"])
async def predict_batch(req: BatchPredictRequest):
    """
    Classify a list of comments. Returns one result dict per input text.
    """
    engine = _require_engine()
    t0 = time.perf_counter()

    results = engine.predict(
        req.texts,
        return_probs=req.return_probs,
        log_to_mongo=True,
    )

    latency_ms = (time.perf_counter() - t0) * 1000

    return {
        "results": results,
        "total": len(results),
        "latency_ms": round(latency_ms, 2),
    }


@app.get("/health", tags=["System"])
async def health():
    """
    Liveness check. Reports model load status and MongoDB connectivity.
    """
    mongo_status = "error"
    try:
        from src.mongo_client import get_async_db

        db = get_async_db()
        await db.command("ping")
        mongo_status = "connected"
    except Exception as exc:
        logger.debug(f"Health check — MongoDB: {exc}")

    return {
        "status": "ok",
        "model_version": _engine.model_type if _engine else "not_loaded",
        "mongo": mongo_status,
        "labels": LABELS,
    }


@app.get("/experiments", tags=["Tracking"])
async def get_experiments(
    model_type: Annotated[str | None, Query(description="Filter by model type")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
):
    """
    Retrieve recent training experiment runs from MongoDB.
    """
    try:
        from src.mongo_client import async_get_experiments

        docs = await async_get_experiments(model_type=model_type, limit=limit)
        return {"experiments": docs, "count": len(docs)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"MongoDB unavailable: {exc}")


@app.get("/thresholds", tags=["Configuration"])
async def get_thresholds():
    """
    Return the current per-label classification thresholds.
    """
    engine = _require_engine()
    return {"thresholds": engine.thresholds}


@app.patch("/thresholds", tags=["Configuration"])
async def update_threshold(req: ThresholdPatchRequest):
    """
    Update the threshold for a single toxicity label.
    The change is persisted to thresholds.json on disk.
    """
    engine = _require_engine()

    if req.label not in LABELS:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown label '{req.label}'. Valid labels: {LABELS}",
        )

    engine.update_threshold(req.label, req.threshold)
    logger.info(f"Threshold updated: {req.label} → {req.threshold}")
    return {"thresholds": engine.thresholds, "updated": req.label}
