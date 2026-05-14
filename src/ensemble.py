"""
ensemble.py

Combines predictions from all three models:
  - DistilBERT (PyTorch)                       → models/distilbert/
  - BERT-base-uncased (PyTorch, via train_keras) → models/bert_keras/
  - TF-IDF + Logistic Regression (sklearn)      → models/sklearn_baseline/

Note: The original TF/Keras BERT was replaced with a PyTorch BERT since
TensorFlow >= 2.11 has no GPU support on native Windows.

Supports two strategies:
  1. SIMPLE AVERAGE   — mean of the three probability arrays
  2. STACKED META     — per-label LogisticRegression trained on OOF predictions
"""

import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.linear_model import LogisticRegression

from src.config import settings, LABELS


class EnsembleClassifier:
    """
    Unified ensemble of DistilBERT, BERT/Keras, and sklearn baseline.

    Args:
        pytorch_model:  Loaded DistilBertToxic instance (or None).
        keras_model:    Loaded tf.keras.Model instance (or None).
        sklearn_model:  Loaded sklearn Pipeline instance (or None).
        strategy:       'average' | 'stacked'.
        device:         PyTorch device string ('cpu', 'cuda', 'auto').
    """

    def __init__(
        self,
        pytorch_model=None,
        keras_model=None,
        sklearn_model=None,
        strategy: Literal["average", "stacked"] = "average",
        device: str = "auto",
    ):
        self.pytorch_model = pytorch_model
        self.keras_model = keras_model
        self.sklearn_model = sklearn_model
        self.strategy = strategy
        self.meta_learners: list[LogisticRegression] = []

        if device == "auto":
            import torch
            self._torch_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._torch_device = device

        # Per-label thresholds (loaded / set separately)
        self.thresholds: dict[str, float] = {
            "toxic": 0.5,
            "severe_toxic": 0.5,
            "obscene": 0.5,
            "threat": 0.35,
            "insult": 0.5,
            "identity_hate": 0.4,
        }

    # ------------------------------------------------------------------
    # Internal: get probabilities from each sub-model
    # ------------------------------------------------------------------

    def _pytorch_proba(self, texts: list[str]) -> np.ndarray:
        """Run DistilBERT inference. Returns (N, 6) float32 array."""
        import torch
        from transformers import DistilBertTokenizerFast

        tokenizer = DistilBertTokenizerFast.from_pretrained(str(settings.model_path))
        model = self.pytorch_model
        model.eval()
        device = torch.device(self._torch_device)
        model.to(device)

        all_probs = []
        batch_size = 32

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                max_length=settings.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(
                    enc["input_ids"].to(device),
                    enc["attention_mask"].to(device),
                )
            all_probs.append(torch.sigmoid(logits).cpu().numpy())

        return np.vstack(all_probs)

    def _keras_proba(self, texts: list[str]) -> np.ndarray:
        """Run BERT (PyTorch) inference. Returns (N, 6) float32 array.

        train_keras.py now saves a PyTorch BertToxic model (bert-base-uncased)
        to the keras_model_path directory. This method loads and runs it.
        """
        import torch
        from transformers import BertTokenizerFast

        from src.train_keras import BertToxic

        model_dir = settings.keras_model_path
        tokenizer = BertTokenizerFast.from_pretrained(str(model_dir))
        model = BertToxic("bert-base-uncased", num_labels=len(LABELS))
        model.load_state_dict(
            torch.load(model_dir / "classifier_head.pt", map_location=self._torch_device)
        )
        device = torch.device(self._torch_device)
        model.to(device)
        model.eval()

        all_probs = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                max_length=settings.max_seq_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(
                    enc["input_ids"].to(device),
                    enc["attention_mask"].to(device),
                )
            all_probs.append(torch.sigmoid(logits).cpu().numpy())

        return np.vstack(all_probs).astype(np.float32)

    def _sklearn_proba(self, texts: list[str]) -> np.ndarray:
        """Run sklearn pipeline inference. Returns (N, 6) float32 array."""
        pipe = self.sklearn_model
        tfidf_features = pipe["tfidf"].transform(texts)
        probs = np.column_stack(
            [est.predict_proba(tfidf_features)[:, 1] for est in pipe["clf"].estimators_]
        )
        return probs.astype(np.float32)

    def _collect_proba(self, texts: list[str]) -> list[np.ndarray]:
        """Collect probability arrays from all available sub-models."""
        preds = []
        if self.pytorch_model is not None:
            try:
                preds.append(self._pytorch_proba(texts))
            except Exception as exc:
                logger.warning(f"PyTorch model inference failed: {exc}")

        if self.keras_model is not None:
            try:
                preds.append(self._keras_proba(texts))
            except Exception as exc:
                logger.warning(f"Keras model inference failed: {exc}")

        if self.sklearn_model is not None:
            try:
                preds.append(self._sklearn_proba(texts))
            except Exception as exc:
                logger.warning(f"sklearn model inference failed: {exc}")

        if not preds:
            raise RuntimeError(
                "No sub-models available. Load at least one model before calling predict_proba()."
            )
        return preds

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """
        Return probability array of shape (N, 6) using the configured strategy.

        Args:
            texts: List of raw comment strings.

        Returns:
            np.ndarray of shape (len(texts), 6) with probabilities per label.
        """
        preds = self._collect_proba(texts)

        if self.strategy == "average":
            return np.mean(preds, axis=0)

        elif self.strategy == "stacked":
            if not self.meta_learners:
                logger.warning(
                    "Meta-learners not fitted yet — falling back to simple average. "
                    "Call fit_meta() first."
                )
                return np.mean(preds, axis=0)

            # Stack sub-model probabilities as features (N, num_models * 6)
            stacked = np.hstack(preds)  # (N, num_models * 6)
            final_probs = np.column_stack(
                [meta.predict_proba(stacked)[:, 1] for meta in self.meta_learners]
            )
            return final_probs.astype(np.float32)

        else:
            raise ValueError(f"Unknown strategy: {self.strategy!r}. Use 'average' or 'stacked'.")

    def fit_meta(
        self,
        val_texts: list[str],
        val_labels: np.ndarray,
    ) -> None:
        """
        Train one LogisticRegression meta-learner per label on OOF / val predictions.

        Args:
            val_texts:  List of text strings from the validation set.
            val_labels: Ground-truth labels — shape (N, 6).
        """
        logger.info("Fitting stacked meta-learners on validation set …")
        preds = self._collect_proba(val_texts)
        stacked = np.hstack(preds)  # (N, num_models * 6)

        self.meta_learners = []
        for i, label in enumerate(LABELS):
            clf = LogisticRegression(max_iter=1_000, C=1.0)
            clf.fit(stacked, val_labels[:, i])
            self.meta_learners.append(clf)
            logger.info(f"  Fitted meta-learner for '{label}'.")

        logger.success("All meta-learners fitted.")

    def save(self, path: str) -> None:
        """Serialise meta-learners and thresholds to disk."""
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)

        if self.meta_learners:
            joblib.dump(self.meta_learners, out / "meta_learners.joblib")
            logger.info(f"Meta-learners saved to {out / 'meta_learners.joblib'}")

        thresholds_path = out / "ensemble_thresholds.json"
        thresholds_path.write_text(json.dumps(self.thresholds, indent=2))
        logger.info(f"Thresholds saved to {thresholds_path}")

    def load(self, path: str) -> None:
        """Load previously saved meta-learners and thresholds from disk."""
        src = Path(path)

        meta_path = src / "meta_learners.joblib"
        if meta_path.exists():
            self.meta_learners = joblib.load(meta_path)
            logger.info(f"Loaded {len(self.meta_learners)} meta-learners from {meta_path}")

        thresholds_path = src / "ensemble_thresholds.json"
        if thresholds_path.exists():
            self.thresholds = json.loads(thresholds_path.read_text())
            logger.info(f"Loaded thresholds: {self.thresholds}")
