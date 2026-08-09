"""
Spatial classification map — actual vs predicted.

Layout (3 rows × 4 cols)
------------------------
Row 1 : False-colour RGB  |  Ground Truth  |  RF (champion)  |  RF Error Map
Row 2 : POLY              |  CNN           |  NN             |  ViT
Row 3 : RF Lead-probability heatmap (full width, with colorbar)

For each model panel the title shows:  Accuracy / F1 / κ

The error map uses a standard 4-class colour scheme:
    Correct Ice  (TN) — light blue
    Correct Lead (TP) — dark blue
    False Lead   (FP) — orange  (ice predicted as lead)
    Missed Lead  (FN) — red     (lead predicted as ice)

Usage
-----
    python src/visualization/spatial_map.py
    make spatial-map
    make spatial-map SKIP=""          # include GP (slow)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_NAMES = ["rf", "poly", "gp", "cnn", "nn", "vit"]
FLAT_MODELS = {"rf", "poly", "gp", "nn"}
BATCH_SIZE = 4_000

# OLCI band indices (0-based) for false-colour RGB
# Red=Band 8 (665 nm), Green=Band 6 (560 nm), Blue=Band 3 (442 nm)
RGB_BANDS = (7, 5, 2)

# Binary classification colour map
CLR_ICE = "#A8D8EA"  # sea ice  — steel blue
CLR_LEAD = "#1B4F72"  # lead     — deep navy

# 4-class error map colours
CLR_TN = "#A8D8EA"  # correct ice
CLR_TP = "#1B4F72"  # correct lead
CLR_FP = "#E67E22"  # false lead  (orange)
CLR_FN = "#C0392B"  # missed lead (red)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_mask(mask_path):
    """Return binary (H, W) int8 at mask native resolution — never resized."""
    bgr = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")
    r, g, b = bgr[:, :, 2], bgr[:, :, 1], bgr[:, :, 0]
    return ((r > 200) & (g > 200) & (b < 100)).astype(np.int8)


FILL_VALUE = 3.0  # OLCI uses π as fill; mask anything ≥ this
DEFAULT_ROI = [100, 700, 300, 1000]  # [x1, y1, x2, y2] from reference notebook


def _load_roi_coords():
    """Read roi_coords from configs/data.yaml, falling back to DEFAULT_ROI."""
    try:
        cfg_path = PROJECT_ROOT / "configs" / "data.yaml"
        import yaml

        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        coords = cfg.get("processing", {}).get("roi_coords", DEFAULT_ROI)
        return list(coords)
    except Exception:
        return DEFAULT_ROI


def make_rgb(roi, mask_H, mask_W):
    """
    Build a (H, W, 3) uint8 false-colour image directly from the ROI.

    The ROI already has shape (H, W, 21) matching the mask — no rescaling.
    Applies a per-channel 2–98 percentile stretch excluding fill values (π).
    """
    assert roi.shape[:2] == (
        mask_H,
        mask_W,
    ), f"ROI {roi.shape[:2]} != mask ({mask_H}, {mask_W})"

    rgb = np.zeros((mask_H, mask_W, 3), dtype=np.float32)
    for i, b in enumerate(RGB_BANDS):
        band = roi[:, :, b].astype(np.float32)
        valid = band < FILL_VALUE
        vals = band[valid]
        lo, hi = (np.percentile(vals, 2), np.percentile(vals, 98)) if vals.size else (0, 1)
        stretched = np.clip((band - lo) / max(hi - lo, 1e-6), 0, 1)
        stretched[~valid] = 1.0  # fill pixels → white
        rgb[:, :, i] = stretched

    rgb = np.power(rgb, 0.7)  # mild gamma — brightens arctic scene
    return (rgb * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Patch extraction — aligned to mask native resolution
# ---------------------------------------------------------------------------


def extract_patches(
    roi,
    patch_size=3,
):
    """
    Extract (patch_size × patch_size × 21) patches from the ROI.

    The ROI has already been cropped to exactly match the mask so patches
    are extracted with a direct 1-pixel-border exclusion — identical to the
    reference notebook::

        for i in range(1, roi.shape[0]-1):
            for j in range(1, roi.shape[1]-1):
                patch = roi[i-1:i+2, j-1:j+2, :]

    Returns (patches, roi_coords) where roi_coords are (row, col) in the ROI.
    """
    H, W, _ = roi.shape
    half = patch_size // 2
    patches, coords = [], []
    for r in range(half, H - half):
        for c in range(half, W - half):
            patches.append(roi[r - half : r + half + 1, c - half : c + half + 1, :])
            coords.append((r, c))
    return np.array(patches, dtype=np.float32), coords


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------


def predict_model(
    model_type,
    models_dir,
    patches,
):
    N = len(patches)
    model_dir = Path(models_dir) / model_type
    pkl_path = model_dir / "model.pkl"
    keras_path = model_dir / "model.keras"

    if model_type in FLAT_MODELS:
        X = patches.reshape(N, -1)
        if pkl_path.exists():
            import joblib

            clf = joblib.load(str(pkl_path))
            preds, probas = [], []
            for s in range(0, N, BATCH_SIZE):
                b = X[s : s + BATCH_SIZE]
                preds.append(clf.predict(b))
                if hasattr(clf, "predict_proba"):
                    probas.append(clf.predict_proba(b))
            y_pred = np.concatenate(preds).astype(np.int8)
            y_prob = np.concatenate(probas).astype(np.float32) if probas else None
        else:
            import tensorflow as tf

            clf = tf.keras.models.load_model(str(keras_path))
            y_prob = clf.predict(X, verbose=0, batch_size=BATCH_SIZE).astype(np.float32)
            y_pred = np.argmax(y_prob, axis=1).astype(np.int8)
    else:
        import tensorflow as tf

        clf = tf.keras.models.load_model(str(keras_path))
        y_prob = clf.predict(patches, verbose=0, batch_size=BATCH_SIZE).astype(np.float32)
        y_pred = np.argmax(y_prob, axis=1).astype(np.int8)

    return y_pred, y_prob


def to_map(arr, coords, H, W, fill=np.nan):
    out = np.full((H, W), fill)
    for (r, c), v in zip(coords, arr):
        out[r, c] = v
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def metrics(
    y_true, y_pred_float, valid_mask
):
    # Only use pixels that have predictions (not NaN) AND are in valid_mask
    has_pred = valid_mask & ~np.isnan(y_pred_float)
    yt = y_true[has_pred].ravel().astype(np.int8)
    yp = y_pred_float[has_pred].ravel().astype(np.int8)
    acc = float(np.mean(yt == yp)) * 100
    f1 = float(f1_score(yt, yp, zero_division=0)) * 100
    kappa = float(cohen_kappa_score(yt, yp))
    return acc, f1, kappa


# ---------------------------------------------------------------------------
# Axes helpers
# ---------------------------------------------------------------------------


def _binary_cmap():
    return mcolors.ListedColormap([CLR_ICE, CLR_LEAD])


def _show_rgb(ax, rgb, title):
    ax.imshow(rgb, interpolation="nearest", aspect="auto")
    ax.set_title(title, fontsize=9, fontweight="bold", pad=4)
    ax.axis("off")


def _show_class_map(ax, label_map, title):
    """Render binary label map; NaN pixels stay white."""
    masked = np.ma.masked_invalid(label_map)
    cmap = _binary_cmap()
    cmap.set_bad("white")
    ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    ax.set_title(title, fontsize=8.5, fontweight="bold", pad=4)
    ax.axis("off")


def _show_error_map(ax, gt, pred_map, valid, title):
    """
    4-class error map:
        0 = TN (correct ice)   → CLR_TN
        1 = TP (correct lead)  → CLR_TP
        2 = FP (false lead)    → CLR_FP
        3 = FN (missed lead)   → CLR_FN
    """
    err = np.full(gt.shape, np.nan)
    tn = valid & (gt == 0) & (pred_map == 0)
    err[tn] = 0
    tp = valid & (gt == 1) & (pred_map == 1)
    err[tp] = 1
    fp = valid & (gt == 0) & (pred_map == 1)
    err[fp] = 2
    fn = valid & (gt == 1) & (pred_map == 0)
    err[fn] = 3

    cmap = mcolors.ListedColormap([CLR_TN, CLR_TP, CLR_FP, CLR_FN])
    cmap.set_bad("white")
    masked = np.ma.masked_invalid(err)
    ax.imshow(masked, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest", aspect="auto")
    ax.set_title(title, fontsize=8.5, fontweight="bold", pad=4)
    ax.axis("off")


def _show_prob_map(ax, prob_map, title, fig):
    masked = np.ma.masked_invalid(prob_map)
    im = ax.imshow(masked, cmap="RdYlBu_r", vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.04, fraction=0.046, label="P(lead)")
    ax.set_title(title, fontsize=9, fontweight="bold", pad=4)
    ax.axis("off")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def make_spatial_map(
    chunk_path,
    mask_path,
    models_dir,
    out_path,
    patch_size=3,
    skip_models=None,
    champion="rf",
    roi_coords=None,
):
    skip_models = skip_models or []
    if roi_coords is None:
        roi_coords = _load_roi_coords()
    x1, y1, x2, y2 = roi_coords

    print(f"Loading chunk : {chunk_path}")
    chunk_full = np.load(chunk_path)
    print(f"  Full shape : {chunk_full.shape}  (H × W × bands)")

    # Crop to the annotated ROI — matches the IRIS mask exactly
    roi = chunk_full[y1:y2, x1:x2, :]
    print(f"  ROI [{x1},{y1},{x2},{y2}] → {roi.shape}")

    print(f"Loading mask  : {mask_path}")
    gt = load_mask(mask_path)
    H, W = gt.shape
    print(f"  Mask  : {H}×{W} px  |  " f"ice={int(np.sum(gt==0)):,}  lead={int(np.sum(gt==1)):,}")

    if roi.shape[:2] != (H, W):
        raise ValueError(
            f"ROI shape {roi.shape[:2]} ≠ mask shape ({H}, {W}). "
            "Check roi_coords in configs/data.yaml."
        )

    print("Building false-colour composite ...")
    rgb_img = make_rgb(roi, H, W)  # pass roi, not full chunk

    print("Extracting patches ...")
    patches, coords = extract_patches(roi, patch_size)
    print(f"  {len(patches):,} patches  (= {H-2}×{W-2} interior pixels)")

    valid_mask = np.zeros((H, W), dtype=bool)
    for r, c in coords:
        valid_mask[r, c] = True

    # ── Predict ──────────────────────────────────────────────────────────────
    pred_maps: dict[str, np.ndarray] = {}  # int8 label map (H, W)
    prob_maps: dict[str, np.ndarray] = {}  # float32 lead-prob (H, W)

    for mtype in MODEL_NAMES:
        if mtype in skip_models:
            print(f"  [{mtype}] skipped")
            continue
        print(f"  Predicting [{mtype}] ...", end=" ", flush=True)
        try:
            y_pred, y_prob = predict_model(mtype, models_dir, patches)
            pred_maps[mtype] = to_map(y_pred, coords, H, W, fill=np.nan)
            if y_prob is not None:
                prob_maps[mtype] = to_map(y_prob[:, 1], coords, H, W, fill=np.nan)
            print("done")
        except Exception as exc:
            print(f"FAILED — {exc}")

    # ── Layout ───────────────────────────────────────────────────────────────
    # Row 0 : False-colour | Ground Truth | Champion | Champion Error Map
    # Row 1+: Other model predictions (4 per row)
    # Last  : Lead-probability heatmap (same orientation, full width)
    ncols = 4
    other_models = [m for m in MODEL_NAMES if m in pred_maps and m != champion]
    n_model_rows = max(1, (len(other_models) + ncols - 1) // ncols)
    total_rows = 1 + n_model_rows + 1  # ref row + model rows + prob row

    fig = plt.figure(figsize=(ncols * 4.2, total_rows * 3.5), facecolor="white")
    gs = gridspec.GridSpec(
        total_rows,
        ncols,
        figure=fig,
        hspace=0.30,
        wspace=0.08,
    )

    # Row 0 ── reference panels ───────────────────────────────────────────────
    _show_rgb(fig.add_subplot(gs[0, 0]), rgb_img, "False Colour (RGB: 665 / 560 / 442 nm)")

    _show_class_map(
        fig.add_subplot(gs[0, 1]),
        gt.astype(float),
        f"Ground Truth (IRIS)\n" f"ice={int(np.sum(gt==0)):,}  lead={int(np.sum(gt==1)):,}",
    )

    if champion in pred_maps:
        champ_float = pred_maps[champion]
        champ_int = np.full((H, W), -1, dtype=np.int8)
        champ_int[valid_mask] = champ_float[valid_mask].astype(np.int8)
        acc, f1, kap = metrics(gt, champ_float, valid_mask)
        _show_class_map(
            fig.add_subplot(gs[0, 2]),
            champ_float,
            f"{champion.upper()}  ★ champion\n" f"Acc {acc:.1f}%  F1 {f1:.1f}%  κ {kap:.3f}",
        )
        _show_error_map(
            fig.add_subplot(gs[0, 3]),
            gt,
            champ_int,
            valid_mask,
            f"{champion.upper()} Error Map",
        )

    # Rows 1+ ── other model predictions ──────────────────────────────────────
    for i, mtype in enumerate(other_models):
        row = 1 + i // ncols
        col = i % ncols
        lmap = pred_maps[mtype]
        acc, f1, kap = metrics(gt, lmap, valid_mask)
        _show_class_map(
            fig.add_subplot(gs[row, col]),
            lmap,
            f"{mtype.upper()}\n" f"Acc {acc:.1f}%  F1 {f1:.1f}%  κ {kap:.3f}",
        )

    # hide unused cells in last model row
    used = len(other_models) % ncols
    if used:
        for col in range(used, ncols):
            fig.add_subplot(gs[n_model_rows, col]).axis("off")

    # Last row ── lead-probability heatmap (same orientation as maps above) ───
    prob_row = 1 + n_model_rows
    if champion in prob_maps:
        ax_prob = fig.add_subplot(gs[prob_row, :])
        masked = np.ma.masked_invalid(prob_maps[champion])
        im = ax_prob.imshow(
            masked,
            cmap="RdYlBu_r",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            aspect="auto",
        )
        cb = fig.colorbar(im, ax=ax_prob, orientation="vertical", fraction=0.012, pad=0.01)
        cb.set_label("P(lead)", fontsize=9)
        ax_prob.set_title(
            f"{champion.upper()} Lead Probability  (same spatial frame as maps above)",
            fontsize=9,
            fontweight="bold",
            pad=4,
        )
        ax_prob.set_xlabel("Column →", fontsize=8)
        ax_prob.set_ylabel("Row →", fontsize=8)
        ax_prob.tick_params(labelsize=7)

    # ── Legends ───────────────────────────────────────────────────────────────
    cls_legend = [
        mpatches.Patch(color=CLR_ICE, label="Sea ice (class 0)"),
        mpatches.Patch(color=CLR_LEAD, label="Lead (class 1)"),
    ]
    err_legend = [
        mpatches.Patch(color=CLR_TN, label="Correct ice (TN)"),
        mpatches.Patch(color=CLR_TP, label="Correct lead (TP)"),
        mpatches.Patch(color=CLR_FP, label="False lead (FP)"),
        mpatches.Patch(color=CLR_FN, label="Missed lead (FN)"),
    ]
    fig.legend(
        handles=cls_legend + err_legend,
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, -0.01),
        fontsize=8.5,
        frameon=True,
        edgecolor="#cccccc",
    )

    fig.suptitle(
        "Sentinel-3 OLCI — Sea-ice vs Lead Spatial Classification\n"
        f"Scene: S3A 2018-03-07  |  Patch: {patch_size}×{patch_size}×21 bands  |  "
        f"Mask: {H}×{W} px",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"\nSaved → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _find(directory, pattern, idx=0):
    hits = sorted(Path(directory).glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No {pattern} found in {directory}")
    if idx >= len(hits):
        raise FileNotFoundError(
            f"mask_chunk_idx={idx} out of range — only {len(hits)} chunk(s) in {directory}"
        )
    return str(hits[idx])


if __name__ == "__main__":
    # Load mask_chunk_idx from config so the correct chunk is used by default
    try:
        import yaml

        with open(PROJECT_ROOT / "configs" / "data.yaml") as _f:
            _cfg = yaml.safe_load(_f)
        _default_chunk_idx = _cfg.get("processing", {}).get("mask_chunk_idx", 0)
    except Exception:
        _default_chunk_idx = 0

    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", default="")
    parser.add_argument("--mask", default="")
    parser.add_argument("--raw_dir", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--mask_dir", default=str(PROJECT_ROOT / "data" / "external" / "masks"))
    parser.add_argument("--models_dir", default=str(PROJECT_ROOT / "models"))
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "reports" / "figures" / "spatial_map.png"),
    )
    parser.add_argument("--champion", default="rf")
    parser.add_argument(
        "--skip",
        nargs="*",
        default=["gp"],
        help="Models to skip (default: gp). Use --skip with no args to include all.",
    )
    args = parser.parse_args()

    make_spatial_map(
        chunk_path=args.chunk or _find(args.raw_dir, "**/*.npy", idx=_default_chunk_idx),
        mask_path=args.mask or _find(args.mask_dir, "*.png"),
        models_dir=args.models_dir,
        out_path=args.output,
        skip_models=args.skip or [],
        champion=args.champion,
    )
