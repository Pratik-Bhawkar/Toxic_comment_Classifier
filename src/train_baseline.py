"""
train_baseline.py

TF-IDF + Logistic Regression baseline for benchmarking.

Pipeline:
  TfidfVectorizer(ngram_range=(1,2), max_features=100_000, sublinear_tf=True)
  -> MultiOutputClassifier(LogisticRegression(C=0.1, max_iter=1000))

Expected macro ROC-AUC: ~0.941
"""

import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import settings, LABELS
from src.mongo_client import log_experiment


def build_pipeline() -> Pipeline:
    """Build the sklearn TF-IDF + LR pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    max_features=100_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    min_df=2,
                ),
            ),
            (
                "clf",
                MultiOutputClassifier(
                    LogisticRegression(
                        C=0.1,
                        max_iter=1_000,
                        solver="lbfgs",
                        class_weight="balanced",
                    ),
                    n_jobs=-1,
                ),
            ),
        ]
    )


def compute_roc_aucs(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """
    Compute per-label and macro ROC-AUC.

    Returns dict with per-label AUCs and 'macro' key.
    """
    aucs = {}
    for i, label in enumerate(LABELS):
        try:
            aucs[label] = roc_auc_score(y_true[:, i], y_prob[:, i])
        except Exception:
            aucs[label] = float("nan")
    aucs["macro"] = float(np.nanmean([aucs[l] for l in LABELS]))
    return aucs


def train() -> None:
    """Full training loop for the sklearn baseline."""
    # ------------------------------------------------------------------ data
    train_path = Path("data/processed/train_clean.parquet")
    val_path = Path("data/processed/val_clean.parquet")

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Processed data not found. Run data_pipeline.py first:\n"
            "  python -m src.data_pipeline"
        )

    logger.info("Loading processed data …")
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    X_train = train_df["comment_text"].tolist()
    y_train = train_df[LABELS].values.astype(float)
    X_val = val_df["comment_text"].tolist()
    y_val = val_df[LABELS].values.astype(float)

    logger.info(f"Train: {len(X_train):,} samples | Val: {len(X_val):,} samples")

    # ----------------------------------------------------------------- train
    logger.info("Training TF-IDF + Logistic Regression baseline …")
    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    # ------------------------------------------------------------------ eval
    logger.info("Evaluating on validation set …")
    y_prob = np.column_stack(
        [est.predict_proba(pipe["tfidf"].transform(X_val))[:, 1]
         for est in pipe["clf"].estimators_]
    )
    aucs = compute_roc_aucs(y_val, y_prob)

    logger.info("Validation ROC-AUC per label:")
    for label in LABELS:
        logger.info(f"  {label:<15}: {aucs[label]:.4f}")
    logger.success(f"Macro ROC-AUC: {aucs['macro']:.4f}")

    # ------------------------------------------------------------------ save
    out_dir = Path("models/sklearn_baseline")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(pipe, model_path)
    logger.success(f"Model saved to {model_path}")

    # ---------------------------------------------------------- log to mongo
    run_id = str(uuid.uuid4())
    try:
        log_experiment(
            {
                "run_id": run_id,
                "model_type": "baseline",
                "hyperparams": {
                    "tfidf_max_features": 100_000,
                    "tfidf_ngram_range": (1, 2),
                    "lr_C": 0.1,
                    "solver": "lbfgs",
                },
                "epoch_metrics": [],
                "final_metrics": {
                    "macro_roc_auc": aucs["macro"],
                    "per_label": {l: aucs[l] for l in LABELS},
                    "threat_f1": None,  # not computed here; see evaluate.py
                },
                "model_path": str(model_path),
            }
        )
        logger.info(f"Logged experiment run [{run_id}] to MongoDB.")
    except Exception as exc:
        logger.warning(f"Could not log to MongoDB (is it running?): {exc}")


if __name__ == "__main__":
    train()
