"""
Evaluation and visualization utilities for Online Shoppers Purchasing Intention models.

Why we do NOT rely on accuracy alone:
Because only ~15.5% of sessions end in a purchase (Revenue=True), a naive model
predicting False every time gets ~84.5% accuracy while catching 0 buyers.
Therefore we evaluate every model on Precision, Recall, F1-score, ROC-AUC,
and Confusion Matrices, selecting the best model by F1-score (with ROC-AUC tie-break).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

# Clean, consistent visual theme across all plots
sns.set_theme(style="whitegrid", context="notebook")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """Compute core binary classification metrics, confusion matrix, and report."""
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        target_names=["No Purchase (False)", "Purchase (True)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def select_best_model_name(
    results: dict[str, dict[str, Any]],
    metric_group: str = "test_metrics",
    primary_metric: str = "f1_score",
    tiebreaker_metric: str = "roc_auc",
) -> str:
    """
    Pick the top model based on primary_metric (default F1-score)
    with tiebreaker_metric (default ROC-AUC).
    """
    if not results:
        raise ValueError("Cannot select best model from an empty results dictionary.")

    return max(
        results.keys(),
        key=lambda name: (
            results[name][metric_group][primary_metric],
            results[name][metric_group][tiebreaker_metric],
        ),
    )


def plot_model_comparison(
    models_summary: dict[str, dict[str, Any]],
    output_path: Path | str,
    metric_group: str = "test_metrics",
    title: str = "Model Performance Comparison (Untouched Test Set)",
) -> None:
    """Save a grouped bar chart comparing key metrics across all trained models."""
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    model_names = list(models_summary.keys())

    x = np.arange(len(model_names))
    bar_width = 0.15
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]

    fig, ax = plt.subplots(figsize=(max(12, len(model_names) * 1.6), 6.2))
    for i, (metric, label, color) in enumerate(zip(metrics, metric_labels, colors)):
        values = [models_summary[name][metric_group][metric] for name in model_names]
        offset = (i - (len(metrics) - 1) / 2) * bar_width
        bars = ax.bar(x + offset, values, width=bar_width, label=label, color=color)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.012,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper right", ncol=5, frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    y_true: np.ndarray,
    model_probabilities: dict[str, np.ndarray],
    output_path: Path | str,
    title: str = "ROC Curves — Untouched Test Set",
) -> None:
    """Plot overlaid ROC curves with AUC scores for all models."""
    fig, ax = plt.subplots(figsize=(9, 6.8))
    palette = sns.color_palette("tab10", n_colors=len(model_probabilities))

    # Sort legend by descending AUC
    sorted_items = sorted(
        model_probabilities.items(),
        key=lambda item: roc_auc_score(y_true, item[1]),
        reverse=True,
    )

    for (name, proba), color in zip(sorted_items, palette):
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, lw=2.0, color=color, label=f"{name} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.4, label="Random Baseline (AUC = 0.5000)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    confusion_matrices: dict[str, np.ndarray | list[list[int]]],
    output_path: Path | str,
    title: str = "Confusion Matrices — Untouched Test Set",
) -> None:
    """Plot a grid of annotated confusion matrices showing counts and row percentages."""
    n_models = len(confusion_matrices)
    ncols = min(4, n_models)
    nrows = int(np.ceil(n_models / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.9 * nrows))
    axes_flat = np.array(axes).reshape(-1)

    for ax, (name, cm_raw) in zip(axes_flat, confusion_matrices.items()):
        cm = np.array(cm_raw)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100

        annot = np.array(
            [
                [f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)" for c in range(2)]
                for r in range(2)
            ]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: False", "Pred: True"],
            yticklabels=["Actual: False", "Actual: True"],
            ax=ax,
            linewidths=0.6,
            linecolor="white",
        )
        ax.set_title(name, fontsize=10, fontweight="bold", pad=8)
        ax.tick_params(labelsize=8.5)

    # Hide any unused subplot slots
    for ax in axes_flat[n_models:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    title: str,
    output_path: Path | str,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """
    Plot horizontal bar chart of the top N most important features.
    Returns the top N features as a JSON-friendly list.
    """
    indices = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] for i in indices]
    top_values = [float(importances[i]) for i in indices]

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    y_pos = np.arange(len(top_names))[::-1]
    colors = sns.color_palette("viridis", n_colors=len(top_names))

    bars = ax.barh(y_pos, top_values, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=9.5)
    ax.set_xlabel("Importance Score")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    max_val = max(top_values) if top_values else 1.0
    for bar, val in zip(bars, top_values):
        ax.text(
            val + max_val * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, max_val * 1.15)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return [
        {"feature": name, "importance": round(val, 6)}
        for name, val in zip(top_names, top_values)
    ]


def plot_mlp_training_history(
    history: dict[str, list[float]],
    best_epoch: int,
    output_path: Path | str,
) -> None:
    """Plot training vs validation Loss and ROC-AUC curves for the Keras MLP."""
    epochs = np.arange(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Loss curve
    axes[0].plot(epochs, history["loss"], label="Train Loss", lw=2.0)
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss", lw=2.0)
    axes[0].axvline(best_epoch, color="red", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("MLP Binary Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # AUC curve
    axes[1].plot(epochs, history["auc"], label="Train AUC", lw=2.0)
    axes[1].plot(epochs, history["val_auc"], label="Validation AUC", lw=2.0)
    axes[1].axvline(best_epoch, color="red", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("MLP ROC-AUC Across Epochs", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.suptitle("TensorFlow/Keras MLP Training History", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
