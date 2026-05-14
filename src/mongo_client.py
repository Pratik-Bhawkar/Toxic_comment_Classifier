"""
mongo_client.py

All MongoDB interactions — two collections:
  - predictions: stores per-comment inference results
  - experiments: stores training run metadata and metrics

Uses pymongo (sync) for training scripts,
and motor (async) for FastAPI endpoints.
"""

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

import pymongo
from loguru import logger

from src.config import settings

# ---------------------------------------------------------------------------
# Sync client (pymongo) — used by training scripts
# ---------------------------------------------------------------------------


def get_db() -> pymongo.database.Database:
    """Return a synchronous pymongo database handle."""
    client = pymongo.MongoClient(settings.mongo_uri)
    return client[settings.mongo_db]


def build_indexes() -> None:
    """Create indexes on startup. Safe to call repeatedly (idempotent)."""
    db = get_db()

    # predictions collection
    db.predictions.create_index([("timestamp", pymongo.DESCENDING)])
    db.predictions.create_index([("comment_hash", pymongo.ASCENDING)], unique=False)
    db.predictions.create_index([("model_version", pymongo.ASCENDING)])

    # experiments collection
    db.experiments.create_index([("timestamp", pymongo.DESCENDING)])
    db.experiments.create_index([("model_type", pymongo.ASCENDING)])
    db.experiments.create_index([("run_id", pymongo.ASCENDING)], unique=True)

    logger.info("MongoDB indexes created/verified.")


def _hash_comment(text: str) -> str:
    """SHA-256 hash of the raw comment text for deduplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def log_prediction(prediction: dict) -> str:
    """
    Insert a prediction record into the 'predictions' collection.

    Expected keys in prediction dict:
        comment, model_version, label_probs, label_predictions,
        thresholds_used, latency_ms, source
    Returns the inserted document _id as a string.
    """
    db = get_db()
    doc = {
        "comment": prediction["comment"],
        "comment_hash": _hash_comment(prediction["comment"]),
        "timestamp": datetime.now(timezone.utc),
        "model_version": prediction.get("model_version", "unknown"),
        "label_probs": prediction.get("label_probs", {}),
        "label_predictions": prediction.get("label_predictions", {}),
        "thresholds_used": prediction.get("thresholds_used", {}),
        "latency_ms": prediction.get("latency_ms", 0.0),
        "source": prediction.get("source", "api"),
    }
    result = db.predictions.insert_one(doc)
    logger.debug(f"Logged prediction: {result.inserted_id}")
    return str(result.inserted_id)


def log_experiment(run: dict) -> str:
    """
    Insert or update an experiment run in the 'experiments' collection.

    Expected keys: model_type, hyperparams, epoch_metrics, final_metrics, model_path
    Returns the inserted _id as a string.
    """
    db = get_db()
    doc = {
        "run_id": run.get("run_id", str(uuid.uuid4())),
        "timestamp": datetime.now(timezone.utc),
        "model_type": run.get("model_type", "unknown"),
        "hyperparams": run.get("hyperparams", {}),
        "epoch_metrics": run.get("epoch_metrics", []),
        "final_metrics": run.get("final_metrics", {}),
        "model_path": run.get("model_path", ""),
    }
    result = db.experiments.insert_one(doc)
    logger.info(f"Logged experiment run [{doc['run_id']}]: {result.inserted_id}")
    return str(result.inserted_id)


def get_best_run(model_type: str) -> dict | None:
    """
    Return the experiment run with the highest macro_roc_auc for the given model type.
    Returns None if no experiments found.
    """
    db = get_db()
    cursor = db.experiments.find(
        {"model_type": model_type},
        sort=[("final_metrics.macro_roc_auc", pymongo.DESCENDING)],
    ).limit(1)
    results = list(cursor)
    return results[0] if results else None


def get_predictions_by_label(label: str, threshold: float = 0.5) -> list[dict]:
    """
    Return all predictions where the probability for `label` exceeds `threshold`.
    """
    db = get_db()
    query = {f"label_probs.{label}": {"$gte": threshold}}
    return list(db.predictions.find(query).sort("timestamp", pymongo.DESCENDING))


# ---------------------------------------------------------------------------
# Async client (motor) — used by FastAPI endpoints
# ---------------------------------------------------------------------------

_async_client: Any = None
_async_db: Any = None


def get_async_db():
    """
    Return (and lazily create) a motor async database handle.
    Import motor only when this function is called so that training scripts
    that don't have motor installed can still use the sync functions above.
    """
    global _async_client, _async_db
    if _async_db is None:
        try:
            import motor.motor_asyncio  # type: ignore

            _async_client = motor.motor_asyncio.AsyncIOMotorClient(settings.mongo_uri)
            _async_db = _async_client[settings.mongo_db]
            logger.info("Motor async MongoDB client initialised.")
        except ImportError:
            logger.error("motor package not installed. Install with: pip install motor")
            raise
    return _async_db


async def async_log_prediction(prediction: dict) -> str:
    """Async version of log_prediction — use inside FastAPI endpoints."""
    db = get_async_db()
    doc = {
        "comment": prediction["comment"],
        "comment_hash": _hash_comment(prediction["comment"]),
        "timestamp": datetime.now(timezone.utc),
        "model_version": prediction.get("model_version", "unknown"),
        "label_probs": prediction.get("label_probs", {}),
        "label_predictions": prediction.get("label_predictions", {}),
        "thresholds_used": prediction.get("thresholds_used", {}),
        "latency_ms": prediction.get("latency_ms", 0.0),
        "source": prediction.get("source", "api"),
    }
    result = await db.predictions.insert_one(doc)
    return str(result.inserted_id)


async def async_get_experiments(model_type: str | None = None, limit: int = 10) -> list[dict]:
    """Async version of experiment retrieval — use inside FastAPI endpoints."""
    db = get_async_db()
    query = {}
    if model_type:
        query["model_type"] = model_type
    cursor = db.experiments.find(query).sort("timestamp", -1).limit(limit)
    docs = []
    async for doc in cursor:
        doc["_id"] = str(doc["_id"])
        docs.append(doc)
    return docs
