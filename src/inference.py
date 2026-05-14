"""
inference.py

Unified inference class — used by the FastAPI serving layer,
notebooks, and batch jobs.

Default per-label thresholds (tuned on validation set):
  toxic         → 0.50
  severe_toxic  → 0.50
  obscene       → 0.50
  threat        → 0.35   (lower = fewer false negatives on high-stakes label)
  insult        → 0.50
  identity_hate → 0.40
"""

import json
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger

from src.config import settings, LABELS

# Default thresholds — loaded from disk if thresholds.json exists
_DEFAULT_THRESHOLDS: dict[str, float] = {
    "toxic": 0.5,
    "severe_toxic": 0.5,
    "obscene": 0.5,
    "threat": 0.35,
    "insult": 0.5,
    "identity_hate": 0.4,
}


class ToxicInferenceEngine:
    """
    Loads one or more trained models and provides a unified predict() interface.

    Args:
        model_type:     Which backend to use: 'distilbert' | 'bert_keras' |
                        'baseline' | 'ensemble'.
                        Note: 'bert_keras' now uses PyTorch BERT (bert-base-uncased)
                        since TensorFlow dropped GPU support on native Windows >= 2.11.
        threshold_path: Path to a JSON file with per-label thresholds.
                        Falls back to _DEFAULT_THRESHOLDS if not found.
        device:         'auto' | 'cpu' | 'cuda'.
    """

    def __init__(
        self,
        model_type: Literal["distilbert", "bert_keras", "baseline", "ensemble"] = "ensemble",
        threshold_path: str | None = None,
        device: str = "auto",
    ):
        self.model_type = model_type
        self.device = device

        # ----- thresholds -----
        thresh_path = Path(threshold_path) if threshold_path else settings.threshold_config
        if thresh_path.exists():
            self.thresholds = json.loads(thresh_path.read_text())
            logger.info(f"Loaded thresholds from {thresh_path}")
        else:
            self.thresholds = dict(_DEFAULT_THRESHOLDS)
            logger.info("Using default per-label thresholds.")

        # ----- models -----
        self._pytorch_model = None       # DistilBERT
        self._bert_model = None          # BERT (PyTorch, replaces Keras)
        self._sklearn_model = None
        self._tokenizer_pt = None
        self._tokenizer_bert = None

        self._load_models()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_models(self) -> None:
        if self.model_type in ("distilbert", "ensemble"):
            self._load_pytorch()

        if self.model_type in ("bert_keras", "ensemble"):
            self._load_keras()

        if self.model_type in ("baseline", "ensemble"):
            self._load_sklearn()

    def _load_pytorch(self) -> None:
        model_dir = settings.model_path
        head_path = model_dir / "classifier_head.pt"

        if not head_path.exists():
            logger.warning(
                f"DistilBERT checkpoint not found at {model_dir}. "
                "Train it first with: python -m src.train_pytorch"
            )
            return

        try:
            import torch
            from transformers import DistilBertTokenizerFast

            from src.train_pytorch import DistilBertToxic

            tokenizer = DistilBertTokenizerFast.from_pretrained(str(model_dir))
            model = DistilBertToxic("distilbert-base-uncased", num_labels=len(LABELS))
            model.load_state_dict(torch.load(head_path, map_location="cpu"))

            if self.device == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                dev = self.device

            model.to(torch.device(dev))
            model.eval()
            self._pytorch_model = model
            self._tokenizer_pt = tokenizer
            self._torch_device = dev
            logger.info(f"DistilBERT loaded on {dev}.")
        except Exception as exc:
            logger.warning(f"Could not load DistilBERT: {exc}")

    def _load_keras(self) -> None:
        """Load PyTorch BERT model (bert-base-uncased) saved by train_keras.py."""
        model_dir = settings.keras_model_path
        head_path = model_dir / "classifier_head.pt"

        if not head_path.exists():
            logger.warning(
                f"BERT (PyTorch) checkpoint not found at {model_dir}. "
                "Train it first with: python -m src.train_keras"
            )
            return
        try:
            import torch
            from transformers import BertTokenizerFast

            from src.train_keras import BertToxic

            tokenizer = BertTokenizerFast.from_pretrained(str(model_dir))
            model = BertToxic("bert-base-uncased", num_labels=len(LABELS))
            model.load_state_dict(torch.load(head_path, map_location="cpu"))

            if self.device == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                dev = self.device

            model.to(torch.device(dev))
            model.eval()
            self._bert_model = model
            self._tokenizer_bert = tokenizer
            self._bert_device = dev
            logger.info(f"BERT (PyTorch) loaded on {dev}.")
        except Exception as exc:
            logger.warning(f"Could not load BERT model: {exc}")

    def _load_sklearn(self) -> None:
        model_path = settings.sklearn_model_path
        if not model_path.exists():
            logger.warning(
                f"sklearn model not found at {model_path}. "
                "Train it first with: python -m src.train_baseline"
            )
            return
        try:
            import joblib

            self._sklearn_model = joblib.load(model_path)
            logger.info("sklearn baseline model loaded.")
        except Exception as exc:
            logger.warning(f"Could not load sklearn model: {exc}")

    # ------------------------------------------------------------------
    # Internal: per-model inference
    # ------------------------------------------------------------------

    def _predict_pytorch(self, texts: list[str]) -> np.ndarray:
        import torch

        all_probs = []
        batch_size = 32
        device = torch.device(self._torch_device)

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self._tokenizer_pt(
                batch,
                max_length=settings.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._pytorch_model(
                    enc["input_ids"].to(device),
                    enc["attention_mask"].to(device),
                )
            all_probs.append(torch.sigmoid(logits).cpu().numpy())

        return np.vstack(all_probs).astype(np.float32)

    def _predict_keras(self, texts: list[str]) -> np.ndarray:
        """Run inference with PyTorch BERT (replaces old Keras inference)."""
        import torch

        all_probs = []
        batch_size = 32
        device = torch.device(self._bert_device)

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self._tokenizer_bert(
                batch,
                max_length=settings.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._bert_model(
                    enc["input_ids"].to(device),
                    enc["attention_mask"].to(device),
                )
            all_probs.append(torch.sigmoid(logits).cpu().numpy())

        return np.vstack(all_probs).astype(np.float32)

    def _predict_sklearn(self, texts: list[str]) -> np.ndarray:
        pipe = self._sklearn_model
        tfidf_feats = pipe["tfidf"].transform(texts)
        probs = np.column_stack(
            [est.predict_proba(tfidf_feats)[:, 1] for est in pipe["clf"].estimators_]
        )
        return probs.astype(np.float32)

    def _get_raw_probs(self, texts: list[str]) -> np.ndarray:
        """Dispatch to the correct model(s) and return (N, 6) probability array."""
        preds = []

        if self.model_type in ("distilbert", "ensemble") and self._pytorch_model:
            preds.append(self._predict_pytorch(texts))

        if self.model_type in ("bert_keras", "ensemble") and self._bert_model:
            preds.append(self._predict_keras(texts))

        if self.model_type in ("baseline", "ensemble") and self._sklearn_model:
            preds.append(self._predict_sklearn(texts))

        if not preds:
            raise RuntimeError(
                "No models loaded. Ensure at least one model checkpoint exists."
            )

        return np.mean(preds, axis=0)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        texts: str | list[str],
        return_probs: bool = False,
        log_to_mongo: bool = True,
    ) -> list[dict]:
        """
        Run inference on one or more comment strings.

        Args:
            texts:        Single string or list of strings.
            return_probs: Include raw probabilities in output.
            log_to_mongo: Write predictions to MongoDB 'predictions' collection.

        Returns:
            List of dicts, one per input:
              {
                "text": str,
                "predictions": {"toxic": bool, ...},
                "probabilities": {"toxic": float, ...},   # only if return_probs
                "is_any_toxic": bool,
              }
        """
        if isinstance(texts, str):
            texts = [texts]

        t0 = time.perf_counter()
        probs = self._get_raw_probs(texts)
        latency_ms = (time.perf_counter() - t0) * 1000

        results = []
        for i, text in enumerate(texts):
            prob_dict = {label: float(probs[i, j]) for j, label in enumerate(LABELS)}
            pred_dict = {
                label: prob_dict[label] >= self.thresholds.get(label, 0.5)
                for label in LABELS
            }
            is_any_toxic = any(pred_dict.values())

            result: dict = {
                "text": text,
                "predictions": pred_dict,
                "is_any_toxic": is_any_toxic,
            }
            if return_probs:
                result["probabilities"] = prob_dict

            results.append(result)

            # Log first item's latency to Mongo (batch: total latency for all)
            if log_to_mongo:
                try:
                    from src.mongo_client import log_prediction

                    log_prediction(
                        {
                            "comment": text,
                            "model_version": self.model_type,
                            "label_probs": prob_dict,
                            "label_predictions": pred_dict,
                            "thresholds_used": self.thresholds,
                            "latency_ms": latency_ms / len(texts),
                            "source": "api",
                        }
                    )
                except Exception as exc:
                    logger.debug(f"Mongo log skipped: {exc}")

        return results

    def update_threshold(self, label: str, threshold: float) -> None:
        """
        Update the in-memory threshold for a single label and persist to JSON.

        Args:
            label:     One of the 6 toxicity label names.
            threshold: New threshold value in [0, 1].
        """
        if label not in LABELS:
            raise ValueError(f"Unknown label '{label}'. Valid labels: {LABELS}")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"Threshold must be in [0, 1], got {threshold}.")

        self.thresholds[label] = threshold
        thresh_path = settings.threshold_config
        thresh_path.parent.mkdir(parents=True, exist_ok=True)
        thresh_path.write_text(json.dumps(self.thresholds, indent=2))
        logger.info(f"Threshold for '{label}' updated to {threshold} and saved.")

    def batch_predict_csv(
        self, csv_path: str, output_path: str, text_col: str = "comment_text"
    ) -> pd.DataFrame:
        """
        Read a CSV, run inference, append prediction columns, and save results CSV.

        Args:
            csv_path:    Input CSV path (must have a text column).
            output_path: Output CSV path.
            text_col:    Name of the text column in the input CSV.

        Returns:
            DataFrame with original columns + prediction + probability columns appended.
        """
        df = pd.read_csv(csv_path)
        logger.info(f"Batch inference on {len(df):,} rows from {csv_path} …")

        texts = df[text_col].fillna("").tolist()
        results = self.predict(texts, return_probs=True, log_to_mongo=False)

        for label in LABELS:
            df[f"pred_{label}"] = [r["predictions"][label] for r in results]
            df[f"prob_{label}"] = [r["probabilities"][label] for r in results]

        df["is_any_toxic"] = [r["is_any_toxic"] for r in results]

        df.to_csv(output_path, index=False)
        logger.success(f"Batch predictions saved → {output_path}")
        return df
