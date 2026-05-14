"""
evaluate.py

Generates all evaluation plots and metrics for the toxic comment classifier.

Usage:
    python -m src.evaluate --model_type ensemble
    python -m src.evaluate --model_type baseline
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import LABELS

# ── Style ──────────────────────────────────────────────────────────────────
PALETTE = sns.color_palette("tab10", n_colors=len(LABELS) + 1)
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. ROC Curves
# ---------------------------------------------------------------------------


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: list[str] = LABELS,
    save_path: str = "reports/roc_curves.png",
    title: str = "ROC Curves",
    baseline_y_prob: np.ndarray | None = None,
) -> None:
    """
    Plot one ROC curve per label + macro average.
    Optionally overlay baseline model curves for comparison.

    Args:
        y_true:          Ground-truth labels, shape (N, num_labels).
        y_prob:          Model probabilities, shape (N, num_labels).
        labels:          List of label names.
        save_path:       Where to write the PNG.
        title:           Plot title.
        baseline_y_prob: Optional baseline probs for side-by-side comparison.
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    macro_tprs: list[np.ndarray] = []
    base_fpr = np.linspace(0, 1, 300)

    for i, label in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        auc = roc_auc_score(y_true[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, color=PALETTE[i], lw=1.5, label=f"{label} (AUC={auc:.3f})")
        macro_tprs.append(np.interp(base_fpr, fpr, tpr))

        if baseline_y_prob is not None:
            fpr_b, tpr_b, _ = roc_curve(y_true[:, i], baseline_y_prob[:, i])
            ax.plot(fpr_b, tpr_b, color=PALETTE[i], lw=1, linestyle="--", alpha=0.5)

    # Macro average
    mean_tpr = np.mean(macro_tprs, axis=0)
    macro_auc = np.mean(
        [roc_auc_score(y_true[:, i], y_prob[:, i]) for i in range(len(labels))]
    )
    ax.plot(
        base_fpr, mean_tpr, "k-", lw=2.5, label=f"Macro avg (AUC={macro_auc:.3f})"
    )
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.success(f"ROC curves saved → {save_path}")


# ---------------------------------------------------------------------------
# 2. Confusion Matrices
# ---------------------------------------------------------------------------


def plot_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str] = LABELS,
    save_path: str = "reports/confusion_matrices.png",
) -> None:
    """
    2×3 grid of normalised confusion matrices (one per label).

    Args:
        y_true:    Ground-truth binary labels, shape (N, num_labels).
        y_pred:    Predicted binary labels, shape (N, num_labels).
        labels:    Label names.
        save_path: Output PNG path.
    """
    nrows, ncols = 2, 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 9))
    axes = axes.flatten()

    for i, label in enumerate(labels):
        cm = confusion_matrix(y_true[:, i], y_pred[:, i], normalize="true")
        disp = ConfusionMatrixDisplay(cm, display_labels=["Clean", "Toxic"])
        disp.plot(ax=axes[i], colorbar=False, cmap="Blues", values_format=".2f")
        axes[i].set_title(label, fontweight="bold")

    fig.suptitle("Normalised Confusion Matrices", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.success(f"Confusion matrices saved → {save_path}")


# ---------------------------------------------------------------------------
# 3. Threshold Analysis
# ---------------------------------------------------------------------------


def plot_threshold_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label: str,
    save_path: str | None = None,
) -> float:
    """
    Sweep threshold 0.05 → 0.95 and plot Precision, Recall, F1.
    Marks the threshold that maximises F1.

    Args:
        y_true:    Ground-truth binary array for one label, shape (N,).
        y_prob:    Model probabilities for one label, shape (N,).
        label:     Label name (for title).
        save_path: Output PNG path. Defaults to reports/threshold_{label}.png.

    Returns:
        Optimal threshold (best F1).
    """
    if save_path is None:
        save_path = f"reports/threshold_{label}.png"

    thresholds = np.linspace(0.05, 0.95, 91)
    precisions, recalls, f1s = [], [], []

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        p, r, f = _prf(y_true, y_pred)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    best_idx = int(np.argmax(f1s))
    best_thr = thresholds[best_idx]
    best_f1 = f1s[best_idx]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, precisions, label="Precision", lw=2)
    ax.plot(thresholds, recalls, label="Recall", lw=2)
    ax.plot(thresholds, f1s, label="F1", lw=2, color="red")
    ax.axvline(best_thr, ls="--", color="gray", alpha=0.7,
               label=f"Best thr={best_thr:.2f} (F1={best_f1:.3f})")

    ax.set_xlabel("Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Threshold Analysis — {label}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.success(f"Threshold analysis saved → {save_path}")
    logger.info(f"  {label}: optimal threshold = {best_thr:.2f}  (F1 = {best_f1:.4f})")
    return float(best_thr)


def _prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Return (precision, recall, f1) safely."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-9)
    return p, r, f


# ---------------------------------------------------------------------------
# 4. Evaluation Report
# ---------------------------------------------------------------------------


def generate_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Generate per-label and macro metrics as a DataFrame.

    Args:
        y_true:     Ground-truth labels, shape (N, 6).
        y_prob:     Model probabilities, shape (N, 6).
        model_name: Name used in saved CSV filename.
        thresholds: Per-label thresholds (defaults to 0.5 for all).

    Returns:
        DataFrame with columns: label, roc_auc, f1, precision, recall, support.
    """
    if thresholds is None:
        thresholds = {l: 0.5 for l in LABELS}

    rows = []
    for i, label in enumerate(LABELS):
        thr = thresholds.get(label, 0.5)
        y_pred = (y_prob[:, i] >= thr).astype(int)
        auc = roc_auc_score(y_true[:, i], y_prob[:, i])
        f1 = f1_score(y_true[:, i], y_pred, zero_division=0)
        p, r, _ = _prf(y_true[:, i], y_pred)
        rows.append(
            {
                "label": label,
                "roc_auc": round(auc, 4),
                "f1": round(f1, 4),
                "precision": round(p, 4),
                "recall": round(r, 4),
                "support": int(y_true[:, i].sum()),
                "threshold": thr,
            }
        )

    df = pd.DataFrame(rows)

    # Macro row
    macro = df[["roc_auc", "f1", "precision", "recall"]].mean()
    macro_row = pd.DataFrame(
        [
            {
                "label": "MACRO",
                "roc_auc": round(macro["roc_auc"], 4),
                "f1": round(macro["f1"], 4),
                "precision": round(macro["precision"], 4),
                "recall": round(macro["recall"], 4),
                "support": int(y_true.sum()),
                "threshold": None,
            }
        ]
    )
    df = pd.concat([df, macro_row], ignore_index=True)

    csv_path = REPORT_DIR / f"report_{model_name}.csv"
    df.to_csv(csv_path, index=False)
    logger.success(f"Evaluation report saved → {csv_path}")
    print(df.to_string(index=False))
    return df


# ---------------------------------------------------------------------------
# 5. Model Comparison Bar Chart
# ---------------------------------------------------------------------------


def compare_models(
    baseline_metrics: dict[str, float],
    finetuned_metrics: dict[str, float],
    save_path: str = "reports/model_comparison.png",
) -> None:
    """
    Bar chart comparing baseline vs fine-tuned ROC-AUC per label.
    Highlights the 'threat' label improvement.

    Args:
        baseline_metrics:  Dict of {label: roc_auc} including 'macro'.
        finetuned_metrics: Dict of {label: roc_auc} including 'macro'.
        save_path:         Output PNG path.
    """
    plot_labels = LABELS + ["macro"]
    baseline_vals = [baseline_metrics.get(l, 0) for l in plot_labels]
    finetuned_vals = [finetuned_metrics.get(l, 0) for l in plot_labels]

    x = np.arange(len(plot_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars_b = ax.bar(x - width / 2, baseline_vals, width, label="Baseline (TF-IDF + LR)",
                    color="#6baed6", edgecolor="white")
    bars_f = ax.bar(x + width / 2, finetuned_vals, width, label="Fine-tuned (Ensemble)",
                    color="#2171b5", edgecolor="white")

    # Highlight threat label
    threat_idx = plot_labels.index("threat")
    bars_b[threat_idx].set_color("#fc8d59")
    bars_f[threat_idx].set_color("#d7301f")

    ax.set_xticks(x)
    ax.set_xticklabels(plot_labels, fontsize=10)
    ax.set_ylabel("ROC-AUC", fontsize=12)
    ax.set_ylim(0.85, 1.0)
    ax.set_title("Baseline vs Fine-tuned ROC-AUC (threat label highlighted)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.success(f"Model comparison chart saved → {save_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_model_probs(model_type: str, val_df: pd.DataFrame):
    """Load a trained model and return (y_true, y_prob, thresholds)."""
    from src.inference import ToxicInferenceEngine

    engine = ToxicInferenceEngine(model_type=model_type)
    texts = val_df["comment_text"].tolist()
    results = engine.predict(texts, return_probs=True, log_to_mongo=False)

    y_prob = np.array(
        [[r["probabilities"][l] for l in LABELS] for r in results]
    )
    y_true = val_df[LABELS].values
    return y_true, y_prob, engine.thresholds


def main():
    parser = argparse.ArgumentParser(description="Evaluate toxic comment classifier")
    parser.add_argument(
        "--model_type",
        default="ensemble",
        choices=["distilbert", "bert_keras", "baseline", "ensemble"],
    )
    parser.add_argument("--val_path", default="data/processed/val_clean.parquet")
    args = parser.parse_args()

    val_df = pd.read_parquet(args.val_path)
    logger.info(f"Loaded {len(val_df):,} validation samples.")

    y_true, y_prob, thresholds = _load_model_probs(args.model_type, val_df)

    plot_roc_curves(
        y_true, y_prob,
        save_path=f"reports/roc_{args.model_type}.png",
        title=f"ROC Curves — {args.model_type}",
    )

    y_pred = np.array(
        [[1 if y_prob[i, j] >= thresholds.get(LABELS[j], 0.5) else 0
          for j in range(len(LABELS))]
         for i in range(len(y_true))]
    )
    plot_confusion_matrices(
        y_true, y_pred,
        save_path=f"reports/confusion_{args.model_type}.png",
    )

    for label in LABELS:
        idx = LABELS.index(label)
        plot_threshold_analysis(y_true[:, idx], y_prob[:, idx], label)

    generate_report(y_true, y_prob, args.model_type, thresholds)


if __name__ == "__main__":
    main()
