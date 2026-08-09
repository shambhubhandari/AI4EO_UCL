"""
Visualisation entry point — Sea-ice and Lead Classification.

Generates:
  - Class distribution bar chart (sea_ice vs lead)
  - Confusion matrix for each model (from saved predictions)

All plots are saved to the reports directory.

Usage
-----
    python src/visualization/visualize.py \\
        --data data/processed/ml_dataset.npz \\
        --models_dir models/ \\
        --reports_dir reports/ \\
        --predictions_dir data/predictions
"""

import argparse
import logging
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

logger = logging.getLogger(__name__)

CLASS_NAMES = ["sea_ice", "lead"]
MODEL_TYPES = ["cnn", "rf", "vit", "poly", "nn", "gp"]


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------


def plot_class_distribution(y, save_path):
    """Bar chart showing the number of sea-ice and lead samples."""
    counts = [int(np.sum(y == 0)), int(np.sum(y == 1))]
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(CLASS_NAMES, counts, color=["steelblue", "darkorange"], width=0.5)
    ax.set_xlabel("Class")
    ax.set_ylabel("Sample count")
    ax.set_title("Class Distribution")
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Class distribution saved: {save_path}")


def plot_confusion_matrix(
    y_true, y_pred, model_type, save_path
):
    """2×2 confusion matrix with sea_ice / lead axis labels."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=CLASS_NAMES,
        cmap="Blues",
        ax=ax,
    )
    ax.set_title(f"{model_type} — Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Confusion matrix saved: {save_path}")


# ---------------------------------------------------------------------------
# Main visualise function
# ---------------------------------------------------------------------------


def visualize(
    data_path, models_dir, reports_dir, predictions_dir=None
):
    """
    Generate all visualisation artefacts for the current pipeline run.

    Parameters
    ----------
    data_path : str
        Path to ml_dataset.npz (keys: 'X', 'y').
    models_dir : str
        Directory containing saved model files (unused here, kept for
        pipeline interface consistency).
    reports_dir : str
        Directory where generated plot files are saved.
    predictions_dir : str, optional
        Directory containing <model>_preds.npz files.
    """
    if predictions_dir is None:
        predictions_dir = reports_dir

    fig_dir = os.path.join(reports_dir, "figures", "evaluation")
    os.makedirs(fig_dir, exist_ok=True)

    data = np.load(data_path)
    y = data["y"].astype(np.int8)

    # ── Class distribution ────────────────────────────────────────────────────
    try:
        plot_class_distribution(
            y,
            save_path=os.path.join(fig_dir, "class_distribution.png"),
        )
    except Exception as exc:
        logger.warning(f"Class distribution plot failed: {exc}")

    # ── Per-model confusion matrix ────────────────────────────────────────────
    for model_name in MODEL_TYPES:
        pred_path = os.path.join(predictions_dir, f"{model_name}_preds.npz")
        if not os.path.exists(pred_path):
            logger.warning(f"Prediction file not found: {pred_path}")
            continue

        preds = np.load(pred_path)
        y_pred = preds["y_pred"].astype(np.int8)

        # Align lengths (y comes from the full dataset; y_pred from full inference)
        n = min(len(y), len(y_pred))
        try:
            plot_confusion_matrix(
                y[:n],
                y_pred[:n],
                model_type=model_name,
                save_path=os.path.join(fig_dir, f"confusion_matrix_{model_name}.png"),
            )
        except Exception as exc:
            logger.warning(f"Confusion matrix failed for {model_name}: {exc}")

    logger.info(f"Visualisation complete.  Reports saved to: {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate classification visualisation reports.")
    parser.add_argument("--data", required=True, help="Path to ml_dataset.npz")
    parser.add_argument("--models_dir", default="models/")
    parser.add_argument("--reports_dir", default="reports/")
    parser.add_argument("--predictions_dir", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)8s | %(message)s")
    visualize(args.data, args.models_dir, args.reports_dir, args.predictions_dir)
