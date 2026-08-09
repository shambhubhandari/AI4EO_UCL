"""
Exploratory Data Analysis — Sea-ice and Lead Classification.

Runs six sequential analysis sections and writes plots to reports/figures/eda/:

  inspect     Raw/interim data overview (S2/S3 bands; skips if files absent)
  validate    K-Means feature validation on S2 bands (skips if files absent)
  analyze     Processed ml_dataset.npz: class distribution, band correlations,
              spectral signatures (sea ice vs lead)
  baselines   Per-band statistics written to baseline_stats.json
  insights    Feature–target scatter, box plots, scatter matrix for top bands
  footprint   Sentinel-3 scene geographic footprint from geo_coordinates.nc

Usage
-----
    python src/visualization/eda.py          # all sections
    python src/visualization/eda.py inspect  # single section

Or via Makefile:
    make eda
"""

import argparse
import json
import logging
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)8s | %(message)s")
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
PLOT_DPI = 150
SUBSAMPLE_LIMIT = 100_000
BAND_NAMES = [f"Oa{i+1:02d}" for i in range(21)]

# Project root: this file lives at src/visualization/eda.py → root is ../../
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.config_loader import load_config

config = load_config()
PATHS = config.get("paths", {})
OUT_DIR = os.path.join(PROJECT_ROOT, "reports", "figures", "eda")
INTERIM = os.path.join(PROJECT_ROOT, PATHS.get("interim_data_dir", "data/interim"))
PROCESSED = os.path.join(PROJECT_ROOT, PATHS.get("processed_data_dir", "data/processed"))
RAW_DIR = os.path.join(PROJECT_ROOT, PATHS.get("raw_data_dir", "data/raw"))


def _subsample(*arrays, limit=SUBSAMPLE_LIMIT):
    """Randomly subsample parallel arrays to at most `limit` rows."""
    n = arrays[0].shape[0]
    if n <= limit:
        return arrays
    idx = np.random.choice(n, limit, replace=False)
    return tuple(a[idx] for a in arrays)


# ---------------------------------------------------------------------------
# Section 1 — Inspect raw/interim data
# ---------------------------------------------------------------------------


def inspect(output_dir=OUT_DIR):
    """Plot S2 RGB composite and S3 Band-1 scatter from interim data."""
    os.makedirs(output_dir, exist_ok=True)
    s2_path = os.path.join(INTERIM, "s2_zoomed_data.npz")
    s3_path = os.path.join(INTERIM, "s3_zoomed_data.npz")

    if not os.path.exists(s2_path) or not os.path.exists(s3_path):
        logger.warning("inspect: interim S2/S3 files not found — skipping.")
        return

    s2 = np.load(s2_path)
    s2_b = s2["band_data"]
    s2_x = s2["x"]
    s2_y = s2["y"]
    s3 = np.load(s3_path)
    s3_b = s3["reflectance"]
    s3_x = s3["x"]
    s3_y = s3["y"]

    logger.info(f"S2 shape={s2_b.shape}  S3 shape={s3_b.shape}")

    # S2 RGB composite (bands 0,1,2 → B4,B3,B2)
    rgb = s2_b[:, :3].astype(float)
    p2, p98 = np.percentile(rgb, (2, 98), axis=0)
    for i in range(3):
        rgb[:, i] = np.clip((rgb[:, i] - p2[i]) / (p98[i] - p2[i] + 1e-9), 0, 1)
    sx, sy, sc = _subsample(s2_x, s2_y, rgb)

    plt.figure(figsize=(10, 8))
    plt.scatter(sx, sy, c=sc, s=1, alpha=0.8)
    plt.title("Sentinel-2 RGB Composite (Zoomed)")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.axis("equal")
    plt.savefig(os.path.join(output_dir, "inspect_s2_rgb.png"), dpi=PLOT_DPI)
    plt.close()

    # S3 Band-1
    plt.figure(figsize=(10, 8))
    plt.scatter(s3_x, s3_y, c=s3_b[:, 0], cmap="viridis", s=10)
    plt.colorbar(label="TOA Reflectance")
    plt.title("Sentinel-3 Band 1 (Zoomed)")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.axis("equal")
    plt.savefig(os.path.join(output_dir, "inspect_s3_band1.png"), dpi=PLOT_DPI)
    plt.close()
    logger.info(f"inspect: plots saved to {output_dir}")


# ---------------------------------------------------------------------------
# Section 2 — Validate features (K-Means on S2)
# ---------------------------------------------------------------------------


def validate(output_dir=OUT_DIR):
    """K-Means cluster validation on S2 bands; overlays S3 grid."""
    os.makedirs(output_dir, exist_ok=True)
    s2_path = os.path.join(INTERIM, "s2_zoomed_data.npz")
    s3_path = os.path.join(INTERIM, "s3_zoomed_data.npz")

    if not os.path.exists(s2_path):
        logger.warning("validate: interim S2 file not found — skipping.")
        return

    from sklearn.cluster import KMeans

    s2 = np.load(s2_path)
    s2_b = s2["band_data"]
    s2_x = s2["x"]
    s2_y = s2["y"]
    n_clusters = config.get("processing", {}).get("feature_engineering", {}).get("n_clusters", 2)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(s2_b)
    c0_mean = kmeans.cluster_centers_[0].mean()
    c1_mean = kmeans.cluster_centers_[1].mean()
    water_cluster = 0 if c0_mean < c1_mean else 1
    ice_cluster = 1 - water_cluster

    # Band histograms
    plt.figure(figsize=(12, 4))
    for i, band_name in enumerate(["B4", "B3", "B2"]):
        plt.subplot(1, 3, i + 1)
        plt.hist(
            s2_b[labels == water_cluster, i],
            bins=50,
            alpha=0.5,
            label="Water",
            color="blue",
            density=True,
        )
        plt.hist(
            s2_b[labels == ice_cluster, i],
            bins=50,
            alpha=0.5,
            label="Ice",
            color="cyan",
            density=True,
        )
        plt.title(f"Band {band_name}")
        plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "validate_kmeans_clusters.png"), dpi=PLOT_DPI)
    plt.close()

    # Spatial clusters + S3 overlay
    label_colors = np.where(labels == water_cluster, 0, 1)
    sx, sy, sc = _subsample(s2_x, s2_y, label_colors)
    plt.figure(figsize=(10, 8))
    plt.scatter(sx, sy, c=sc, cmap="coolwarm", s=1, alpha=0.5)
    plt.title("S2 Ice/Water Classification (Blue=Water, Red=Ice)")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.axis("equal")
    if os.path.exists(s3_path):
        s3 = np.load(s3_path)
        plt.scatter(s3["x"], s3["y"], c="black", marker="x", s=1, alpha=0.3, label="S3 Centers")
        plt.legend()
    plt.savefig(os.path.join(output_dir, "validate_spatial_clusters.png"), dpi=PLOT_DPI)
    plt.close()
    logger.info(f"validate: plots saved to {output_dir}")


# ---------------------------------------------------------------------------
# Section 3 — Analyze processed patches
# ---------------------------------------------------------------------------


def analyze(output_dir=OUT_DIR):
    """Class distribution, band correlation matrix, and spectral signatures."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(PROCESSED, "ml_dataset.npz")
    if not os.path.exists(path):
        logger.warning("analyze: ml_dataset.npz not found — skipping.")
        return

    data = np.load(path)
    X = data["X"]  # (N, 3, 3, 21)
    y = data["y"]
    X_b = X.mean(axis=(1, 2))  # (N, 21) spatial mean

    logger.info(f"analyze: X={X.shape}  y={y.shape}")

    # Class distribution
    plt.figure(figsize=(6, 5))
    plt.hist(y, bins=[-0.5, 0.5, 1.5], color="skyblue", edgecolor="black", rwidth=0.8)
    plt.xticks([0, 1], ["Sea Ice (0)", "Lead (1)"])
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.savefig(os.path.join(output_dir, "analyze_class_distribution.png"), dpi=PLOT_DPI)
    plt.close()

    # Band correlation matrix (21×21)
    corr = np.corrcoef(X_b, rowvar=False)
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation Coefficient")
    plt.title("OLCI Band Correlation Matrix (Oa01–Oa21)")
    plt.xticks(range(21), BAND_NAMES, rotation=90, fontsize=7)
    plt.yticks(range(21), BAND_NAMES, fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "analyze_band_correlation.png"), dpi=PLOT_DPI)
    plt.close()

    # Spectral signatures: sea ice vs lead
    ice_mask = y == 0
    lead_mask = y == 1
    mu_ice = X_b[ice_mask].mean(axis=0)
    std_ice = X_b[ice_mask].std(axis=0)
    mu_lead = X_b[lead_mask].mean(axis=0)
    std_lead = X_b[lead_mask].std(axis=0)
    bands = np.arange(1, 22)

    plt.figure(figsize=(10, 6))
    plt.plot(bands, mu_ice, label="Sea Ice (0)", color="cyan", marker="o")
    plt.fill_between(bands, mu_ice - std_ice, mu_ice + std_ice, color="cyan", alpha=0.2)
    plt.plot(bands, mu_lead, label="Lead (1)", color="blue", marker="o")
    plt.fill_between(bands, mu_lead - std_lead, mu_lead + std_lead, color="blue", alpha=0.2)
    plt.title("Mean Spectral Signature: Sea Ice vs Lead")
    plt.xlabel("Sentinel-3 Band")
    plt.ylabel("TOA Reflectance")
    plt.xticks(bands)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "analyze_spectral_signatures.png"), dpi=PLOT_DPI)
    plt.close()
    logger.info(f"analyze: plots saved to {output_dir}")


# ---------------------------------------------------------------------------
# Section 4 — Baseline statistics
# ---------------------------------------------------------------------------


def baselines(output_dir=OUT_DIR):
    """Write per-band summary statistics to baseline_stats.json."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(PROCESSED, "ml_dataset.npz")
    if not os.path.exists(path):
        logger.warning("baselines: ml_dataset.npz not found — skipping.")
        return

    X_raw = np.load(path)["X"]  # (N, 3, 3, 21)
    X = X_raw.mean(axis=(1, 2))  # (N, 21)
    logger.info(f"baselines: {X.shape[0]} samples, {X.shape[1]} bands")

    stats = {
        "n_samples": int(X.shape[0]),
        "patch_shape": list(X_raw.shape[1:]),
        "n_bands": X.shape[1],
        "bands": [
            {
                "band_index": i,
                "name": BAND_NAMES[i],
                "mean": float(X[:, i].mean()),
                "std": float(X[:, i].std()),
                "min": float(X[:, i].min()),
                "max": float(X[:, i].max()),
            }
            for i in range(X.shape[1])
        ],
    }
    out = os.path.join(output_dir, "baseline_stats.json")
    with open(out, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"baselines: stats written to {out}")


# ---------------------------------------------------------------------------
# Section 5 — Advanced spectral insights
# ---------------------------------------------------------------------------


def insights(output_dir=OUT_DIR):
    """Feature–target scatter, box plots, and scatter matrix for top bands."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(PROCESSED, "ml_dataset.npz")
    if not os.path.exists(path):
        logger.warning("insights: ml_dataset.npz not found — skipping.")
        return

    import pandas as pd

    data = np.load(path)
    X_b = data["X"].mean(axis=(1, 2))  # (N, 21)
    y = data["y"]

    df = pd.DataFrame(X_b, columns=BAND_NAMES)
    df["label"] = y
    df["Category"] = df["label"].map({0: "Sea Ice", 1: "Lead"})

    # Top-3 bands most correlated with label
    top3 = (
        df.corr(numeric_only=True)["label"]
        .drop(["label", "Category"], errors="ignore")
        .abs()
        .nlargest(3)
        .index.tolist()
    )
    logger.info(f"insights: top-3 correlated bands = {top3}")

    # Feature–target scatter
    plt.figure(figsize=(15, 5))
    for i, band in enumerate(top3):
        corr_val = abs(df[band].corr(df["label"]))
        plt.subplot(1, 3, i + 1)
        plt.scatter(df[band], df["label"], alpha=0.2, s=5)
        plt.title(f"{band} vs label  (|r|={corr_val:.2f})")
        plt.xlabel(f"{band} Reflectance")
        plt.ylabel("Class (0=Ice, 1=Lead)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "insights_feature_scatter.png"), dpi=PLOT_DPI)
    plt.close()

    # Box plots for representative bands (low / mid / high index)
    selected = ["Oa02", "Oa10", "Oa17"]
    plt.figure(figsize=(15, 6))
    for i, band in enumerate(selected):
        plt.subplot(1, 3, i + 1)
        plt.boxplot(
            [df[df["Category"] == "Sea Ice"][band], df[df["Category"] == "Lead"][band]],
            tick_labels=["Sea Ice", "Lead"],
        )
        plt.title(f"{band} by Class")
        plt.ylabel("Reflectance")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "insights_boxplots.png"), dpi=PLOT_DPI)
    plt.close()

    # Scatter matrix (top-3 + label)
    pd.plotting.scatter_matrix(df[top3 + ["label"]], alpha=0.1, figsize=(10, 10), diagonal="kde")
    plt.savefig(os.path.join(output_dir, "insights_scatter_matrix.png"), dpi=PLOT_DPI)
    plt.close()
    logger.info(f"insights: plots saved to {output_dir}")


# ---------------------------------------------------------------------------
# Section 6 — Sentinel-3 scene footprint
# ---------------------------------------------------------------------------


def footprint(output_dir=OUT_DIR):
    """Plot the geographic boundary of the raw .SEN3 scene."""
    os.makedirs(output_dir, exist_ok=True)

    # Find first .SEN3 directory
    sen3_path = None
    for root, dirs, _ in os.walk(RAW_DIR):
        for d in dirs:
            if d.endswith(".SEN3"):
                sen3_path = os.path.join(root, d)
                break
        if sen3_path:
            break

    if not sen3_path:
        logger.warning("footprint: no .SEN3 scene found in data/raw/ — skipping.")
        return

    coords = os.path.join(sen3_path, "geo_coordinates.nc")
    if not os.path.exists(coords):
        logger.warning(f"footprint: geo_coordinates.nc not found in {sen3_path} — skipping.")
        return

    try:
        from netCDF4 import Dataset

        ds = Dataset(coords)
        lon = ds.variables["longitude"][:]
        lat = ds.variables["latitude"][:]
    except Exception as exc:
        logger.error(f"footprint: failed to read geo_coordinates.nc: {exc}")
        return

    step = 10
    lons = np.concatenate([lon[0, ::step], lon[::step, -1], lon[-1, ::-step], lon[::-step, 0]])
    lats = np.concatenate([lat[0, ::step], lat[::step, -1], lat[-1, ::-step], lat[::-step, 0]])

    plt.figure(figsize=(10, 8))
    plt.fill(lons, lats, color="skyblue", alpha=0.3, label="S3 scene footprint")
    plt.plot(lons, lats, color="steelblue", linewidth=1.5)
    plt.xlabel("Longitude (°)")
    plt.ylabel("Latitude (°)")
    plt.title("Sentinel-3 Scene Footprint (Barents Sea, 2018-03-07)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(
        os.path.join(output_dir, "footprint_s3_scene.png"),
        dpi=PLOT_DPI,
        bbox_inches="tight",
    )
    plt.close()
    logger.info(f"footprint: saved to {output_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SECTIONS = {
    "inspect": inspect,
    "validate": validate,
    "analyze": analyze,
    "baselines": baselines,
    "insights": insights,
    "footprint": footprint,
}


def main():
    parser = argparse.ArgumentParser(
        description="Run EDA sections for the Sea-ice and Lead Classification pipeline."
    )
    parser.add_argument(
        "section",
        nargs="?",
        choices=list(SECTIONS),
        default=None,
        help="Single section to run (default: all in order).",
    )
    parser.add_argument(
        "--output",
        default=OUT_DIR,
        help=f"Output directory for plots (default: {OUT_DIR})",
    )
    args = parser.parse_args()

    to_run = [args.section] if args.section else list(SECTIONS)
    for name in to_run:
        logger.info(f"=== EDA: {name} ===")
        SECTIONS[name](output_dir=args.output)
    logger.info("EDA complete.")


if __name__ == "__main__":
    main()
