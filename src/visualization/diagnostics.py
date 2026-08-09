"""
Training and model diagnostics — Sea-ice and Lead Classification.

Produces a suite of diagnostic plots from saved predictions and MLflow run data:

  1.  ROC curves            — all models on the same axes
  2.  PR curves             — all models on the same axes
  3.  Per-class F1 heatmap  — ice vs lead F1 per model
  4.  Overfitting gap       — train-val accuracy/F1 bars per model
  5.  Training loss curves  — per Keras model (CNN / MLP / ViT)
  6.  Training accuracy curves
  7.  RF band importance    — top-21 spectral bands
  8.  Calibration curves    — reliability diagrams for all models
  9.  Learning curve (RF)   — accuracy vs training size
  10. Spectral signatures   — mean ± std TOA BRF per class

Usage
-----
    python src/visualization/diagnostics.py \\
        --data        data/processed/ml_dataset.npz \\
        --preds_dir   data/predictions \\
        --models_dir  models/ \\
        --output_dir  reports/figures/diagnostics

    make diagnose
"""

import argparse
import json
import os
import warnings

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["cnn", "rf", "vit", "poly", "nn", "gp"]
COLORS = ["#2ECC71", "#E74C3C", "#9B59B6", "#3498DB", "#F39C12", "#1ABC9C"]
CLASS_NAMES = ["sea_ice", "lead"]


# ── helpers ──────────────────────────────────────────────────────────────────


def _load_preds(preds_dir, model_type):
    """Load y_pred and y_prob arrays; return (y_pred, y_prob) or (None, None)."""
    path = os.path.join(preds_dir, f"{model_type}_preds.npz")
    if not os.path.exists(path):
        return None, None
    d = np.load(path)
    y_pred = d["y_pred"]
    y_prob = d["y_prob"] if "y_prob" in d else None
    return y_pred, y_prob


def _load_history(eval_dir, model_type):
    """Load training history JSON from evaluation dir."""
    path = os.path.join(eval_dir, f"training_history_{model_type}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {path}")


# ── 1 + 2.  ROC and PR curves ─────────────────────────────────────────────────


def plot_roc_pr(y_true, preds_dir, output_dir):
    from sklearn.metrics import (auc, average_precision_score,
                                 precision_recall_curve, roc_curve)

    fig_roc, ax_roc = plt.subplots(figsize=(7, 6))
    fig_pr, ax_pr = plt.subplots(figsize=(7, 6))

    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves — all models")

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curves — all models")

    for model_type, color in zip(MODELS, COLORS):
        _, y_prob = _load_preds(preds_dir, model_type)
        if y_prob is None:
            continue
        try:
            prob_lead = y_prob[:, 1]
        except (IndexError, TypeError):
            continue

        fpr, tpr, _ = roc_curve(y_true, prob_lead)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(
            fpr,
            tpr,
            color=color,
            lw=1.5,
            label=f"{model_type.upper()}  AUC={roc_auc:.3f}",
        )

        prec, rec, _ = precision_recall_curve(y_true, prob_lead)
        ap = average_precision_score(y_true, prob_lead)
        ax_pr.plot(rec, prec, color=color, lw=1.5, label=f"{model_type.upper()}  AP={ap:.3f}")

    ax_roc.legend(fontsize=8)
    ax_pr.legend(fontsize=8)
    _savefig(fig_roc, os.path.join(output_dir, "roc_curves.png"))
    _savefig(fig_pr, os.path.join(output_dir, "pr_curves.png"))


# ── 3.  Per-class F1 heatmap ──────────────────────────────────────────────────


def plot_perclass_f1(y_true, preds_dir, output_dir):
    from sklearn.metrics import f1_score

    models_found, f1_ice, f1_lead = [], [], []
    for m in MODELS:
        y_pred, _ = _load_preds(preds_dir, m)
        if y_pred is None:
            continue
        models_found.append(m.upper())
        f1_ice.append(f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0))
        f1_lead.append(f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0))

    if not models_found:
        return

    data = np.array([f1_ice, f1_lead])  # (2, n_models)
    fig, ax = plt.subplots(figsize=(max(5, len(models_found) * 1.2), 3))
    im = ax.imshow(data, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(models_found)))
    ax.set_xticklabels(models_found)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["F1 sea_ice", "F1 lead"])
    ax.set_title("Per-class F1 by model")
    for i in range(2):
        for j in range(len(models_found)):
            ax.text(
                j,
                i,
                f"{data[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=9,
                color="black",
            )
    fig.colorbar(im, ax=ax)
    _savefig(fig, os.path.join(output_dir, "perclass_f1_heatmap.png"))


# ── 4.  Overfitting gap ───────────────────────────────────────────────────────


def plot_overfit_gap(eval_dir, output_dir):
    """Compare train vs val accuracy for all models."""
    train_accs, val_accs, model_labels = [], [], []

    for m in MODELS:
        val_path = os.path.join(eval_dir, f"classification_report_{m}.json")
        if not os.path.exists(val_path):
            continue
        with open(val_path) as f:
            rep = json.load(f)
        val_accs.append(rep.get("accuracy", float("nan")))
        model_labels.append(m.upper())

        # Priority 1: train_metrics_{m}.json (written by train.py for all models)
        train_path = os.path.join(eval_dir, f"train_metrics_{m}.json")
        if os.path.exists(train_path):
            with open(train_path) as f:
                tm = json.load(f)
            train_accs.append(tm.get("train_acc", float("nan")))
        else:
            # Fallback: last epoch accuracy from training_history (Keras only)
            hist = _load_history(eval_dir, m)
            if hist and "accuracy" in hist:
                train_accs.append(hist["accuracy"][-1])
            else:
                train_accs.append(float("nan"))

    if not model_labels:
        return

    x = np.arange(len(model_labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(model_labels) * 1.2), 5))
    bars_t = ax.bar(x - width / 2, train_accs, width, label="Train acc", color="#3498DB")
    bars_v = ax.bar(x + width / 2, val_accs, width, label="Val acc", color="#E74C3C")
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Train vs Val Accuracy")
    ax.legend()
    for bar in list(bars_t) + list(bars_v):
        h = bar.get_height()
        if not np.isnan(h):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.005,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    _savefig(fig, os.path.join(output_dir, "overfitting_gap.png"))


# ── 5.  Training curves — combined 2×3 grid (loss / accuracy × CNN / MLP / ViT) ─


def plot_training_curves(eval_dir, output_dir):
    """
    Single 2-row × N-column figure: row 0 = loss, row 1 = accuracy.
    One column per available Keras model (CNN / MLP / ViT).
    Replaces the previous per-model files and the stale combined accuracy/loss PNGs.
    """
    keras_models = ["cnn", "nn", "vit"]
    MODEL_LABELS = {"cnn": "CNN", "nn": "MLP", "vit": "ViT"}
    histories = {m: _load_history(eval_dir, m) for m in keras_models}
    found = [(m, histories[m]) for m in keras_models if histories[m] is not None]
    if not found:
        return

    n_cols = len(found)
    fig, axes = plt.subplots(2, n_cols, figsize=(5 * n_cols, 8), sharex="col")
    if n_cols == 1:
        axes = axes.reshape(2, 1)  # keep 2-D indexing

    fig.suptitle(
        "Keras Model Training History  (loss top · accuracy bottom)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    for col, (m, hist) in enumerate(found):
        epochs = range(1, len(hist["loss"]) + 1)
        best_epoch = int(np.argmin(hist["val_loss"])) + 1  # 1-based
        label = MODEL_LABELS[m]

        ax_l = axes[0, col]
        ax_a = axes[1, col]

        # ── Loss (top row) ────────────────────────────────────────────────────
        ax_l.plot(epochs, hist["loss"], color="#3498DB", lw=1.8, label="Train")
        ax_l.plot(
            epochs,
            hist["val_loss"],
            color="#E74C3C",
            lw=1.8,
            linestyle="--",
            label="Val",
        )
        ax_l.axvline(
            best_epoch,
            color="gray",
            linestyle=":",
            lw=1.2,
            label=f"Best ep {best_epoch}",
        )
        ax_l.set_title(label, fontsize=12, fontweight="bold")
        ax_l.set_ylabel("Loss" if col == 0 else "")
        ax_l.legend(fontsize=8)
        ax_l.grid(True, alpha=0.3)

        # ── Accuracy (bottom row) ─────────────────────────────────────────────
        ax_a.plot(epochs, hist["accuracy"], color="#3498DB", lw=1.8, label="Train")
        ax_a.plot(
            epochs,
            hist["val_accuracy"],
            color="#E74C3C",
            lw=1.8,
            linestyle="--",
            label="Val",
        )
        ax_a.axvline(best_epoch, color="gray", linestyle=":", lw=1.2)
        ax_a.set_xlabel("Epoch")
        ax_a.set_ylabel("Accuracy" if col == 0 else "")
        ax_a.set_ylim(0, 1.05)
        ax_a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax_a.legend(fontsize=8)
        ax_a.grid(True, alpha=0.3)

    fig.tight_layout()
    _savefig(fig, os.path.join(output_dir, "training_history_all.png"))

    # Remove stale per-model and split accuracy/loss files left by older runs
    import glob as _glob

    stale = (
        [os.path.join(output_dir, f"training_history_{m}.png") for m in keras_models]
        + _glob.glob(os.path.join(output_dir, "training_accuracy_curves.png"))
        + _glob.glob(os.path.join(output_dir, "training_loss_curves.png"))
    )
    for p in stale:
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


# ── 7.  RF band importance ────────────────────────────────────────────────────

# OLCI band centre wavelengths (nm), bands 1–21
OLCI_WAVELENGTHS = [
    400,
    412,
    443,
    490,
    510,
    560,
    620,
    665,
    674,
    681,
    709,
    754,
    761,
    764,
    767,
    779,
    865,
    885,
    900,
    940,
    1020,
]


def plot_rf_band_importance(models_dir, output_dir):
    """
    Horizontal bar chart of RF spectral band importances, sorted descending.
    Mean importance averaged over the 9 spatial pixels per band.
    Error bars show ±1 std of per-tree importances across the ensemble.
    """
    rf_path = os.path.join(models_dir, "rf", "model.pkl")
    if not os.path.exists(rf_path):
        rf_path = os.path.join(models_dir, "model_rf.pkl")
    if not os.path.exists(rf_path):
        print("  RF model not found — skipping band importance plot")
        return

    try:
        import joblib

        clf = joblib.load(rf_path)
        rf = clf.model if hasattr(clf, "model") else clf
        # Per-tree importances: shape (n_estimators, 189)
        tree_imp = np.array([t.feature_importances_ for t in rf.estimators_])
        # Reshape to (n_estimators, 9, 21) and average over spatial pixels
        tree_band = tree_imp.reshape(len(rf.estimators_), 9, 21).mean(axis=1)
        imp_mean = tree_band.mean(axis=0)  # (21,)
        imp_std = tree_band.std(axis=0)  # (21,)
    except Exception as exc:
        print(f"  Could not load RF model: {exc}")
        return

    # Sort by importance descending
    order = np.argsort(imp_mean)[::-1]
    sorted_imp = imp_mean[order]
    sorted_std = imp_std[order]
    sorted_wl = [OLCI_WAVELENGTHS[i] for i in order]
    sorted_labels = [f"Oa{order[i]+1:02d}  {sorted_wl[i]} nm" for i in range(21)]

    # Colour bars by wavelength region
    def _band_colour(wl):
        if wl < 500:
            return "#8E44AD"  # violet/blue
        if wl < 600:
            return "#27AE60"  # green
        if wl < 700:
            return "#E74C3C"  # red
        return "#95A5A6"  # NIR — grey

    colours = [_band_colour(w) for w in sorted_wl]

    fig, ax = plt.subplots(figsize=(8, 9))
    y_pos = np.arange(21)
    ax.barh(
        y_pos,
        sorted_imp,
        xerr=sorted_std,
        color=colours,
        align="center",
        ecolor="#2C3E50",
        capsize=3,
        height=0.7,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_labels, fontsize=9)
    ax.invert_yaxis()  # most important at top
    ax.set_xlabel("Mean Decrease in Impurity (MDI)", fontsize=10)
    ax.set_title(
        "Random Forest — Spectral Band Importance\n"
        "(mean ± std across 100 trees, averaged over 3×3 spatial pixels)",
        fontsize=11,
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.grid(True, axis="x", alpha=0.3)
    # Legend for colour coding
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="#8E44AD", label="Blue/Violet (400–500 nm)"),
        Patch(facecolor="#27AE60", label="Green (500–600 nm)"),
        Patch(facecolor="#E74C3C", label="Red (600–700 nm)"),
        Patch(facecolor="#95A5A6", label="NIR (>700 nm)"),
    ]
    ax.legend(handles=legend_elements, fontsize=8, loc="lower right")
    _savefig(fig, os.path.join(output_dir, "rf_band_importance.png"))


# ── 7b.  RF OOB score vs number of trees ─────────────────────────────────────


def plot_rf_oob_curve(X, y, output_dir):
    """
    RF Out-Of-Bag (OOB) accuracy as a function of the number of trees.

    OOB score is the RF equivalent of a validation curve during training:
    each tree is evaluated only on samples it did not see during fitting.
    This shows when adding more trees stops improving generalisation.

    Poly and GP have no equivalent iterative training signal:
    - Poly (LogisticRegression with lbfgs): single-pass convex optimisation
    - GP: closed-form kernel solution on a 500-sample subset
    """
    import warnings

    from sklearn.ensemble import RandomForestClassifier

    print("  Computing RF OOB curve (100 trees) …")
    X_flat = X.reshape(len(X), -1)

    # Track OOB accuracy as n_trees grows using warm_start.
    # class_weight omitted — dataset is balanced 50/50.
    # The "Some inputs do not have OOB scores" warning from sklearn is an
    # expected artefact of warm_start incremental fitting; suppress it.
    n_trees_range = list(range(10, 101))
    oob_scores = []

    clf = RandomForestClassifier(
        n_estimators=10,
        warm_start=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Some inputs do not have OOB scores")
        for n in n_trees_range:
            clf.set_params(n_estimators=n)
            clf.fit(X_flat, y)
            oob_scores.append(clf.oob_score_)

    oob_scores = np.array(oob_scores)
    best_n = n_trees_range[np.argmax(oob_scores)]
    best_score = max(oob_scores)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n_trees_range, oob_scores, color="#E74C3C", lw=2, label="OOB accuracy")
    ax.axvline(
        best_n,
        color="gray",
        linestyle="--",
        lw=1.2,
        label=f"Best: {best_n} trees  (OOB acc = {best_score:.4f})",
    )
    ax.axhline(best_score, color="gray", linestyle=":", lw=0.8)
    ax.set_xlabel("Number of Trees", fontsize=11)
    ax.set_ylabel("OOB Accuracy", fontsize=11)
    ax.set_title(
        "Random Forest — OOB Score vs Number of Trees\n"
        "(OOB = each tree evaluated on samples not used in its bootstrap)",
        fontsize=11,
    )
    ax.set_xlim(10, 100)
    ax.set_ylim(0.85, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2%}"))
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Annotate: note that Poly/GP have no equivalent curve
    fig.text(
        0.5,
        0.01,
        "Note: Poly (logistic regression) and GP have no iterative training signal — "
        "Poly converges in a single lbfgs pass; GP is a closed-form kernel solution.",
        ha="center",
        fontsize=8,
        color="gray",
        style="italic",
    )
    plt.subplots_adjust(bottom=0.10)

    _savefig(fig, os.path.join(output_dir, "rf_oob_curve.png"))


# ── 8.  Calibration curves ────────────────────────────────────────────────────


def plot_calibration(y_true, preds_dir, output_dir):
    from sklearn.calibration import calibration_curve

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect")
    ax.set_xlabel("Mean predicted probability (lead)")
    ax.set_ylabel("Fraction of positives (lead)")
    ax.set_title("Calibration Curves")

    for model_type, color in zip(MODELS, COLORS):
        _, y_prob = _load_preds(preds_dir, model_type)
        if y_prob is None:
            continue
        try:
            prob_lead = y_prob[:, 1]
        except (IndexError, TypeError):
            continue
        try:
            frac_pos, mean_pred = calibration_curve(
                y_true, prob_lead, n_bins=10, strategy="uniform"
            )
            ax.plot(mean_pred, frac_pos, "s-", color=color, lw=1.5, label=model_type.upper())
        except Exception:
            pass

    ax.legend(fontsize=8)
    _savefig(fig, os.path.join(output_dir, "calibration_curves.png"))


# ── 9.  Learning curve (RF) ───────────────────────────────────────────────────


def plot_learning_curve(X, y, output_dir):
    """
    Standard sklearn-style learning curve for Random Forest.
    Shows train score, cross-validation score, and the generalisation gap
    as a function of training set size (in actual sample counts).
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import learning_curve

    print("  Computing RF learning curve (may take ~30s) …")
    clf = RandomForestClassifier(
        n_estimators=50, random_state=42, n_jobs=-1, class_weight="balanced"
    )
    train_sizes_frac = np.linspace(0.05, 1.0, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sizes, train_scores, cv_scores = learning_curve(
            clf,
            X.reshape(len(X), -1),
            y,
            train_sizes=train_sizes_frac,
            cv=5,
            scoring="f1",
            n_jobs=-1,
            shuffle=True,
            random_state=42,
        )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    cv_mean = cv_scores.mean(axis=1)
    cv_std = cv_scores.std(axis=1)
    gap = train_mean - cv_mean

    fig, axes = plt.subplots(
        2, 1, figsize=(8, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    fig.suptitle("Learning Curve — Random Forest (F1, 5-fold CV)", fontsize=13, fontweight="bold")

    # ── Top panel: train + CV scores ─────────────────────────────────────────
    ax = axes[0]
    ax.plot(sizes, train_mean, "o-", color="#3498DB", lw=2, label="Training score")
    ax.fill_between(
        sizes,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.15,
        color="#3498DB",
    )
    ax.plot(sizes, cv_mean, "s-", color="#E74C3C", lw=2, label="Cross-validation score")
    ax.fill_between(sizes, cv_mean - cv_std, cv_mean + cv_std, alpha=0.15, color="#E74C3C")

    # Mark the full-training-set point
    ax.axvline(
        sizes[-1],
        color="gray",
        linestyle=":",
        lw=1.2,
        label=f"Full training set ({sizes[-1]:,} samples)",
    )
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_ylim(0.5, 1.02)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── Bottom panel: generalisation gap ─────────────────────────────────────
    ax2 = axes[1]
    ax2.fill_between(sizes, 0, gap, alpha=0.4, color="#F39C12", label="Train − CV gap")
    ax2.plot(sizes, gap, "o-", color="#F39C12", lw=1.5)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("Number of training samples", fontsize=11)
    ax2.set_ylabel("Gap (train − CV)", fontsize=10)
    ax2.set_ylim(bottom=0)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9)

    _savefig(fig, os.path.join(output_dir, "learning_curve_rf.png"))


# ── 10.  Spectral signatures ──────────────────────────────────────────────────


def plot_spectral_signatures(X, y, output_dir):
    """Mean ± std TOA BRF spectrum per class (centre pixel of each patch)."""
    centre = X[:, 1, 1, :]  # (N, 21) — centre of 3×3 patch
    fig, ax = plt.subplots(figsize=(10, 5))
    for cls, label, color in [(0, "sea_ice", "#3498DB"), (1, "lead", "#E74C3C")]:
        mask = y == cls
        mu = centre[mask].mean(axis=0)
        std = centre[mask].std(axis=0)
        ax.plot(OLCI_WAVELENGTHS, mu, color=color, lw=2, label=label)
        ax.fill_between(OLCI_WAVELENGTHS, mu - std, mu + std, color=color, alpha=0.2)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("TOA BRF")
    ax.set_title("Spectral Signatures — mean ± 1 std (centre pixel)")
    ax.legend()
    _savefig(fig, os.path.join(output_dir, "spectral_signatures.png"))


# ── main ──────────────────────────────────────────────────────────────────────


def run_all(
    data_path,
    preds_dir,
    models_dir,
    output_dir,
    eval_dir="reports/metrics",
):
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nDiagnostics → {output_dir}/\n{'─'*50}")

    data = np.load(data_path)
    X = data["X"].astype(np.float32)  # (N, 3, 3, 21)
    y = data["y"].astype(np.int8)  # (N,)

    print("1/10  ROC and PR curves …")
    plot_roc_pr(y, preds_dir, output_dir)

    print("3/10  Per-class F1 heatmap …")
    plot_perclass_f1(y, preds_dir, output_dir)

    print("4/10  Overfitting gap …")
    plot_overfit_gap(eval_dir, output_dir)

    print("5/10  Training curves (combined 2×3 grid) …")
    plot_training_curves(eval_dir, output_dir)

    print("7/10  RF band importance …")
    plot_rf_band_importance(models_dir, output_dir)

    print("7b/10 RF OOB curve (sklearn training equivalent) …")
    plot_rf_oob_curve(X, y, output_dir)

    print("8/10  Calibration curves …")
    plot_calibration(y, preds_dir, output_dir)

    print("9/10  Learning curve (RF) …")
    plot_learning_curve(X, y, output_dir)

    print("10/10 Spectral signatures …")
    plot_spectral_signatures(X, y, output_dir)

    print(f"\nAll diagnostics saved to {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate training diagnostics.")
    parser.add_argument("--data", default="data/processed/ml_dataset.npz")
    parser.add_argument("--preds_dir", default="data/predictions")
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--output_dir", default="reports/figures/diagnostics")
    parser.add_argument(
        "--eval_dir",
        default="reports/metrics",
        help="Directory containing classification_report_*.json, "
        "train_metrics_*.json and training_history_*.json "
        "(reports/metrics/ by default)",
    )
    args = parser.parse_args()
    run_all(args.data, args.preds_dir, args.models_dir, args.output_dir, args.eval_dir)
