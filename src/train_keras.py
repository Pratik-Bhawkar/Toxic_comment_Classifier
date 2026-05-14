"""
train_keras.py  (rewritten as PyTorch BERT trainer)

Fine-tune bert-base-uncased for multi-label toxic comment classification
using PyTorch + HuggingFace Transformers.

NOTE: Originally designed for TF/Keras, but:
  - TensorFlow >= 2.11 has NO GPU support on native Windows.
  - TFBertModel was removed from transformers >= 4.50.
Rewritten to use PyTorch so the RTX 4060 GPU is fully utilised.

Architecture:
  - bert-base-uncased (110M params — larger & complementary to DistilBERT)
  - Linear(768, 6) head + Sigmoid at inference time
  - BCEWithLogitsLoss with pos_weight for class imbalance
  - AdamW + linear warmup + cosine decay
  - FP16 via torch.amp.GradScaler
"""

import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from loguru import logger
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    BertModel,
    BertTokenizerFast,
    get_linear_schedule_with_warmup,
)

from src.config import settings, LABELS
from src.mongo_client import log_experiment


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class BertToxic(nn.Module):
    """
    BERT (bert-base-uncased) with a multi-label classification head.
    Returns raw logits — use BCEWithLogitsLoss during training.
    Apply sigmoid at inference time.
    """

    def __init__(self, model_name: str = "bert-base-uncased", num_labels: int = 6):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0]  # CLS token
        return self.classifier(self.dropout(pooled))  # raw logits


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class BertToxicDataset(Dataset):
    """PyTorch Dataset wrapping a tokenised dataframe."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: BertTokenizerFast,
        max_length: int = 128,
    ):
        self.texts = df["comment_text"].tolist()
        self.labels = df[LABELS].values.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def compute_pos_weights(df: pd.DataFrame) -> torch.Tensor:
    """Compute per-label positive weights = (num_negative / num_positive)."""
    weights = []
    for label in LABELS:
        pos = df[label].sum()
        neg = len(df) - pos
        weights.append(neg / max(pos, 1))
    return torch.tensor(weights, dtype=torch.float32)


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        logger.info("Using CUDA GPU.")
        return torch.device("cuda")
    logger.warning("CUDA not available — training on CPU (slow).")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Training + evaluation epochs
# ---------------------------------------------------------------------------


def train_epoch(
    model: BertToxic,
    loader: DataLoader,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    scheduler,
    criterion: nn.BCEWithLogitsLoss,
    device: torch.device,
) -> float:
    """One training epoch. Returns mean loss."""
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc="  train", leave=False):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()

        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def eval_epoch(
    model: BertToxic,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate model. Returns per-label ROC-AUC and macro average."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="  eval ", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids, attention_mask)
            all_logits.append(logits.cpu())
            all_labels.append(batch["labels"])

    probs = torch.sigmoid(torch.cat(all_logits)).numpy()
    labels = torch.cat(all_labels).numpy()

    aucs: dict[str, float] = {}
    for i, label in enumerate(LABELS):
        try:
            aucs[label] = roc_auc_score(labels[:, i], probs[:, i])
        except Exception:
            aucs[label] = float("nan")
    aucs["macro"] = float(np.nanmean([aucs[l] for l in LABELS]))
    return aucs


# ---------------------------------------------------------------------------
# Main train function
# ---------------------------------------------------------------------------


def train() -> None:
    """Full BERT fine-tuning loop (PyTorch on GPU)."""
    device = _get_device()

    # ------------------------------------------------------------------ data
    train_path = Path("data/processed/train_clean.parquet")
    val_path = Path("data/processed/val_clean.parquet")

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Processed data not found. Run:\n  python -m src.data_pipeline"
        )

    logger.info("Loading processed data …")
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    # --------------------------------------------------------------- tokenise
    model_name = "bert-base-uncased"
    logger.info(f"Loading tokeniser: {model_name}")
    tokenizer = BertTokenizerFast.from_pretrained(model_name)

    train_ds = BertToxicDataset(train_df, tokenizer, settings.max_seq_len)
    val_ds = BertToxicDataset(val_df, tokenizer, settings.max_seq_len)

    train_loader = DataLoader(
        train_ds,
        batch_size=settings.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=settings.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    # --------------------------------------------------------------- model
    logger.info(f"Initialising BertToxic from {model_name} …")
    model = BertToxic(model_name, num_labels=len(LABELS)).to(device)

    pos_weights = compute_pos_weights(train_df).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    optimizer = AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=0.01
    )
    total_steps = len(train_loader) * settings.epochs
    warmup_steps = int(total_steps * settings.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler(device=device.type, enabled=device.type == "cuda")

    # --------------------------------------------------------------- loop
    run_id = str(uuid.uuid4())
    best_auc = 0.0
    epoch_metrics_log: list[dict] = []
    out_dir = Path(settings.keras_model_path)  # reuse existing config path
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, settings.epochs + 1):
        logger.info(f"── Epoch {epoch}/{settings.epochs} ──")
        train_loss = train_epoch(
            model, train_loader, optimizer, scaler, scheduler, criterion, device
        )
        val_aucs = eval_epoch(model, val_loader, device)

        logger.info(f"  train_loss = {train_loss:.4f}")
        logger.info(f"  val macro ROC-AUC = {val_aucs['macro']:.4f}")
        for label in LABELS:
            logger.info(f"    {label:<15}: {val_aucs[label]:.4f}")

        epoch_metrics_log.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_roc_auc": val_aucs["macro"],
                "per_label_auc": {l: val_aucs[l] for l in LABELS},
            }
        )

        if val_aucs["macro"] > best_auc:
            best_auc = val_aucs["macro"]
            model.bert.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            torch.save(model.state_dict(), out_dir / "classifier_head.pt")
            logger.success(f"  ✓ New best checkpoint (macro AUC {best_auc:.4f}) saved.")

    # ---------------------------------------------------------- log to mongo
    try:
        log_experiment(
            {
                "run_id": run_id,
                "model_type": "bert_pytorch",
                "hyperparams": {
                    "model_name": model_name,
                    "max_seq_len": settings.max_seq_len,
                    "batch_size": settings.batch_size,
                    "epochs": settings.epochs,
                    "learning_rate": settings.learning_rate,
                    "warmup_ratio": settings.warmup_ratio,
                    "fp16": settings.fp16,
                },
                "epoch_metrics": epoch_metrics_log,
                "final_metrics": {
                    "macro_roc_auc": best_auc,
                    "per_label": {l: epoch_metrics_log[-1]["per_label_auc"][l] for l in LABELS},
                    "threat_f1": None,
                },
                "model_path": str(out_dir),
            }
        )
    except Exception as exc:
        logger.warning(f"Could not log to MongoDB: {exc}")

    logger.success(f"Training complete. Best macro ROC-AUC: {best_auc:.4f}")


if __name__ == "__main__":
    train()
