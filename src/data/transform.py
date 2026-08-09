# -*- coding: utf-8 -*-
"""
Data transformation pipeline — Sea-ice and Lead Classification.

Two public functions cover the Extract→Transform stages:

  load_raw(sen3_dir)                   → TOA BRF chunks saved as .npy files
  engineer_features(chunk_path,
                    mask_path, **cfg)  → (X, y) patch arrays

The final Load stage (chunks + mask → ml_dataset.npz) lives in load.py.

CLI
---
  python src/data/transform.py process-raw --input <.SEN3 dir> --output_dir data/interim
"""

import json
import os
from pathlib import Path

import click
import numpy as np

# ============================================================================
# PART 1: Raw (.SEN3) → Interim (TOA BRF chunks)
# ============================================================================


def _compute_toa_brf(sen3_dir):
    """
    Read a Sentinel-3 .SEN3 directory and compute per-pixel TOA BRF for all
    21 OLCI bands.

    Parameters
    ----------
    sen3_dir : str
        Path to a .SEN3 directory containing instrument_data.nc,
        tie_geometries.nc, and Oa{01..21}_radiance.nc files.

    Returns
    -------
    ndarray, shape (H, W, 21), float32
        TOA BRF = (π × radiance) / (solar_flux[detector_index] × cos(SZA))
    """
    import netCDF4 as nc
    import numpy as np

    sen3 = Path(sen3_dir)

    # --- Solar geometry ---
    with nc.Dataset(str(sen3 / "tie_geometries.nc")) as ds:
        sza_tie = ds.variables["SZA"][:]  # (tie_rows, tie_cols)

    # Expand SZA from tie-point grid to full pixel grid
    with nc.Dataset(str(sen3 / "instrument_data.nc")) as ds:
        det_idx = ds.variables["detector_index"][:]  # (rows, cols)
        solar_flux = ds.variables["solar_flux"][:]  # (n_bands, n_detectors)

    H, W = det_idx.shape

    # Bilinear interpolation of SZA tie-points onto full grid
    tie_rows, tie_cols = sza_tie.shape
    row_scale = (tie_rows - 1) / max(H - 1, 1)
    col_scale = (tie_cols - 1) / max(W - 1, 1)
    from scipy.ndimage import zoom

    sza_full = zoom(np.array(sza_tie), (1.0 / row_scale, 1.0 / col_scale), order=1, mode="nearest")
    sza_full = sza_full[:H, :W]  # trim to exact pixel grid
    cos_sza = np.cos(np.deg2rad(sza_full.astype(np.float32)))
    cos_sza = np.clip(cos_sza, 1e-4, None)  # avoid division by zero

    # --- Read radiances and compute TOA BRF band by band ---
    toa_brf = np.empty((H, W, 21), dtype=np.float32)
    for band_idx in range(21):
        band_name = f"Oa{band_idx + 1:02d}_radiance.nc"
        with nc.Dataset(str(sen3 / band_name)) as ds:
            radiance = ds.variables[f"Oa{band_idx + 1:02d}_radiance"][:].astype(np.float32)

        # solar_flux shape: (n_bands, n_detectors) — index per pixel
        sf = solar_flux[band_idx][det_idx]  # (H, W)
        sf = np.clip(sf.astype(np.float32), 1e-4, None)

        toa_brf[:, :, band_idx] = (np.pi * radiance) / (sf * cos_sza)

    return toa_brf


def load_raw(sen3_dir, n_chunks=5, chunk_dir="data/raw/chunks"):
    """
    Load a Sentinel-3 .SEN3 directory, compute TOA BRF, split into horizontal
    chunks, and save each chunk as a .npy file.

    Parameters
    ----------
    sen3_dir : str
        Path to a .SEN3 directory.
    n_chunks : int
        Number of horizontal (axis=1) chunks per scene.
    chunk_dir : str
        Output directory for .npy chunk files.

    Returns
    -------
    chunk_paths : list of str
        Paths to the saved .npy files.
    meta : dict
        Scene metadata (scene name, shape, n_chunks, chunk_dir).
    """
    print(f"Loading raw data from {sen3_dir} ...")
    scene_name = Path(sen3_dir).stem

    toa_brf = _compute_toa_brf(sen3_dir)
    H, W, B = toa_brf.shape
    print(f"  TOA BRF shape: {H} × {W} × {B}")

    Path(chunk_dir).mkdir(parents=True, exist_ok=True)
    chunks = np.array_split(toa_brf, n_chunks, axis=1)
    chunk_paths = []
    for i, chunk in enumerate(chunks):
        cpath = os.path.join(chunk_dir, f"{scene_name}_chunk_{i}.npy")
        np.save(cpath, chunk.astype(np.float32))
        chunk_paths.append(cpath)

    meta = {
        "scene_name": scene_name,
        "full_shape": [H, W, B],
        "n_chunks": n_chunks,
        "chunk_dir": chunk_dir,
    }
    print(f"  Saved {len(chunk_paths)} chunk(s) to {chunk_dir}")
    return chunk_paths, meta


def process_raw_to_interim(input_path, output_dir, **kwargs):
    """
    Load a .SEN3 scene, compute TOA BRF chunks, and save an interim manifest.

    Parameters
    ----------
    input_path : str
        Path to a .SEN3 directory.
    output_dir : str
        Where to write interim_data.npz (stores chunk paths + metadata).
    **kwargs
        Optional overrides: n_chunks, chunk_dir, mask_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    n_chunks = kwargs.get("n_chunks", 5)
    chunk_dir = kwargs.get("chunk_dir", "data/raw/chunks")

    chunk_paths, meta = load_raw(input_path, n_chunks=n_chunks, chunk_dir=chunk_dir)

    if not chunk_paths:
        raise RuntimeError(
            "Interim dataset is empty after chunking. "
            "Check that the .SEN3 directory contains valid netCDF4 files."
        )

    # Save a small manifest so create_features can find the chunks + masks
    manifest = {"chunk_paths": chunk_paths, "meta": meta}
    out_path = os.path.join(output_dir, "interim_data.npz")
    np.savez(out_path, manifest=np.array([json.dumps(manifest)]))
    print(f"Interim manifest saved: {out_path}  ({len(chunk_paths)} chunks)")


# ============================================================================
# PART 2: Interim → Processed (patch extraction + balancing)
# ============================================================================


def _load_mask(mask_path):
    """
    Load an IRIS mask PNG at its native resolution and convert to binary labels.

    IRIS colour convention:
        Yellow pixels (R≈255, G≈255, B≈0) → lead     → label 1
        White  pixels (R≈255, G≈255, B≈255) → sea ice → label 0

    The mask must NOT be resized — it annotates a specific pixel-space ROI within
    the chunk (defined by roi_coords in configs/data.yaml).  Resizing destroys the
    spatial alignment.

    Returns
    -------
    ndarray, shape (mask_H, mask_W), int8  — 0=sea_ice, 1=lead
    """
    import cv2

    mask_bgr = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    if mask_bgr is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")

    # Yellow in BGR: B≈0, G≈255, R≈255  →  lead = 1
    r, g, b = mask_bgr[:, :, 2], mask_bgr[:, :, 1], mask_bgr[:, :, 0]
    return ((r > 200) & (g > 200) & (b < 100)).astype(np.int8)


def engineer_features(
    image_chunk_path,
    mask_path,
    patch_size=3,
    n_bands=21,
    roi_coords=None,
    **cfg,
):
    """
    Extract (patch_size × patch_size × n_bands) spectral patches from a TOA BRF
    chunk and the corresponding binary labels from an IRIS mask, then balance
    the two classes by undersampling the majority.

    The IRIS mask annotates a specific sub-region of the chunk.  ``roi_coords``
    specifies that region as [x1, y1, x2, y2] in pixel space so that::

        roi = chunk[y1:y2, x1:x2]   # shape (y2-y1, x2-x1, 21)

    must equal the mask's native (H, W).  If ``roi_coords`` is not supplied the
    full chunk is used (legacy behaviour — only correct if mask was annotated
    on the whole chunk).

    Parameters
    ----------
    image_chunk_path : str
        Path to a .npy file containing a (H_chunk, W_chunk, 21) TOA BRF chunk.
    mask_path : str
        Path to an IRIS mask.png.
    patch_size : int
        Spatial size of each patch (default 3 → 3×3×21 patches).
    n_bands : int
        Number of spectral bands (default 21).
    roi_coords : list of [x1, y1, x2, y2], optional
        Pixel-space bounding box of the annotated ROI within the chunk.
        Reads from configs/data.yaml ``processing.roi_coords`` when not given.

    Returns
    -------
    X : ndarray, shape (N, patch_size, patch_size, n_bands), float32
    y : ndarray, shape (N,), int8
    """
    chunk_full = np.load(image_chunk_path).astype(np.float32)  # (H, W, 21)

    # ── Crop to the annotated ROI ────────────────────────────────────────────
    if roi_coords is not None:
        x1, y1, x2, y2 = roi_coords
        chunk = chunk_full[y1:y2, x1:x2, :]
    else:
        chunk = chunk_full  # fallback: full chunk (requires mask same size)

    H, W, B = chunk.shape

    binary_mask = _load_mask(mask_path)

    if binary_mask.shape != (H, W):
        raise ValueError(
            f"Mask shape {binary_mask.shape} does not match ROI shape ({H}, {W}). "
            "Check roi_coords in configs/data.yaml."
        )

    half = patch_size // 2
    # Valid pixel centres (exclude border)
    patches = []
    labels = []
    for r in range(half, H - half):
        for c in range(half, W - half):
            patch = chunk[r - half : r + half + 1, c - half : c + half + 1, :]  # (P, P, 21)
            patches.append(patch)
            labels.append(binary_mask[r, c])

    X = np.array(patches, dtype=np.float32)  # (N, P, P, 21)
    y = np.array(labels, dtype=np.int8)  # (N,)

    # Class balancing — undersample majority
    n_ice = int(np.sum(y == 0))
    n_lead = int(np.sum(y == 1))
    n_min = min(n_ice, n_lead)
    if n_min == 0:
        print("  Warning: one class has zero samples; returning unbalanced data.")
        return X, y

    rng = np.random.default_rng(cfg.get("random_state", 42))
    ice_idx = np.where(y == 0)[0]
    lead_idx = np.where(y == 1)[0]
    sel_ice = rng.choice(ice_idx, size=n_min, replace=False)
    sel_lead = rng.choice(lead_idx, size=n_min, replace=False)
    sel = np.concatenate([sel_ice, sel_lead])
    rng.shuffle(sel)

    print(f"  Patches: {len(X)} → balanced {len(sel)} " f"(ice={n_min}, lead={n_min})")
    return X[sel], y[sel]


# ============================================================================
# CLI
# ============================================================================


@click.group()
def cli():
    """Sea-ice and Lead Data Transformation Pipeline."""
    pass


@cli.command()
@click.option(
    "--input",
    "input_path",
    type=click.Path(),
    required=True,
    help="Path to a .SEN3 directory.",
)
@click.option(
    "--output_dir",
    type=click.Path(),
    required=True,
    help="Where to write interim_data.npz and chunks.",
)
def process_raw(input_path, output_dir):
    """Transform .SEN3 scene → TOA BRF chunks (interim)."""
    from src.utils.config_loader import load_config

    cfg = load_config()
    ing = cfg.get("ingestion", {})
    process_raw_to_interim(
        input_path,
        output_dir,
        n_chunks=ing.get("n_chunks", 5),
        chunk_dir=ing.get("chunk_dir", "data/raw/chunks"),
    )


if __name__ == "__main__":
    cli()
