# -*- coding: utf-8 -*-
"""
Data loading module — Sea-ice and Lead Classification.

Transforms interim chunks + IRIS mask into the final ML dataset.

  build_ml_dataset(interim_path, output_path, ...)
      Reads the interim_data.npz manifest written by transform.py,
      extracts (N, 3, 3, 21) spectral patches from each TOA BRF chunk
      paired with the IRIS mask labels, balances the two classes, and
      saves data/processed/ml_dataset.npz.

CLI
---
  python src/data/load.py \\
      --input  data/interim/interim_data.npz \\
      --output data/processed/ml_dataset.npz
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_ml_dataset(
    interim_path,
    output_path,
    mask_dir="data/external/masks",
    patch_size=3,
    n_bands=21,
    random_state=42,
    max_samples=0,
    roi_coords=None,
    mask_chunk_idx=None,
    **cfg,
):
    """
    Load the interim manifest, extract patches from the annotated chunk
    paired with the IRIS mask, and save ml_dataset.npz.

    Parameters
    ----------
    interim_path : str
        Path to interim_data.npz written by transform.py process-raw.
    output_path : str
        Destination for ml_dataset.npz (keys: 'X' and 'y').
    mask_dir : str
        Directory containing mask.png file(s).
    patch_size : int
        Spatial window size (default 3).
    n_bands : int
        Number of spectral bands (default 21).
    random_state : int
        RNG seed for class balancing.
    max_samples : int
        Cap the final balanced dataset to this many samples (0 = no cap).
    roi_coords : list of [x1, y1, x2, y2], optional
        Pixel-space bounding box of the IRIS-annotated ROI within the chunk.
        Passed through to engineer_features.
    mask_chunk_idx : int, optional
        0-based index of the chunk that the IRIS mask annotates.
        Only this chunk is processed for patch extraction.
        If None, all chunks are processed (legacy behaviour — incorrect if the
        mask annotates only one specific chunk).
    """
    from src.data.transform import engineer_features

    print(f"Loading interim manifest from {interim_path} ...")
    interim = np.load(interim_path, allow_pickle=True)
    manifest = json.loads(str(interim["manifest"][0]))
    chunk_paths = manifest["chunk_paths"]

    # Restrict to the annotated chunk if mask_chunk_idx is specified
    if mask_chunk_idx is not None:
        if mask_chunk_idx >= len(chunk_paths):
            raise ValueError(
                f"mask_chunk_idx={mask_chunk_idx} out of range "
                f"(only {len(chunk_paths)} chunks in manifest)"
            )
        selected = [chunk_paths[mask_chunk_idx]]
        print(f"  mask_chunk_idx={mask_chunk_idx} → using chunk: {selected[0]}")
    else:
        selected = chunk_paths
        print(
            f"  No mask_chunk_idx set — processing all {len(selected)} chunks "
            "(WARNING: mask likely annotates only one chunk)"
        )

    # Locate mask — accept a single mask.png or per-scene file
    mask_candidates = sorted(Path(mask_dir).glob("*.png"))
    if not mask_candidates:
        raise FileNotFoundError(
            f"No mask PNG found in {mask_dir}. " "Place your IRIS mask.png there and re-run."
        )
    mask_path = str(mask_candidates[0])
    print(f"  Using mask: {mask_path}")

    all_X, all_y = [], []
    for cpath in selected:
        if not os.path.exists(cpath):
            print(f"  Warning: chunk not found, skipping: {cpath}")
            continue
        X_chunk, y_chunk = engineer_features(
            cpath,
            mask_path,
            patch_size=patch_size,
            n_bands=n_bands,
            random_state=random_state,
            roi_coords=roi_coords,
        )
        all_X.append(X_chunk)
        all_y.append(y_chunk)

    if not all_X:
        raise RuntimeError("No valid chunks could be processed.")

    X = np.concatenate(all_X, axis=0).astype(np.float32)
    y = np.concatenate(all_y, axis=0).astype(np.int8)

    if max_samples and max_samples < len(y):
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(y), size=max_samples, replace=False)
        idx.sort()
        X, y = X[idx], y[idx]
        print(
            f"  Capped to {max_samples} samples (ice={int(np.sum(y==0))}, lead={int(np.sum(y==1))})"
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, X=X, y=y)
    print(
        f"ML dataset saved: {output_path}  "
        f"(N={len(y)}, ice={int(np.sum(y==0))}, lead={int(np.sum(y==1))})"
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    # Make project root importable when running as a script
    ROOT = Path(__file__).resolve().parent.parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    from src.utils.config_loader import load_config

    cfg = load_config()
    ing = cfg.get("ingestion", {})
    proc = cfg.get("processing", {})

    parser = argparse.ArgumentParser(
        description="Build ml_dataset.npz from interim chunks + IRIS mask."
    )
    parser.add_argument(
        "--input",
        default="data/interim/interim_data.npz",
        help="Path to interim_data.npz (default: data/interim/interim_data.npz)",
    )
    parser.add_argument(
        "--output",
        default="data/processed/ml_dataset.npz",
        help="Output path for ml_dataset.npz (default: data/processed/ml_dataset.npz)",
    )
    parser.add_argument(
        "--mask_dir",
        default=ing.get("mask_dir", "data/external/masks"),
        help="Directory containing IRIS mask.png (default: from configs/data.yaml)",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=proc.get("patch_size", 3),
        help="Spatial patch size (default: from configs/data.yaml)",
    )
    parser.add_argument(
        "--n_bands",
        type=int,
        default=proc.get("n_bands", 21),
        help="Number of spectral bands (default: from configs/data.yaml)",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=proc.get("random_state", 42),
        help="RNG seed for class balancing (default: from configs/data.yaml)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=proc.get("max_samples", 0),
        help="Cap dataset to this many samples after balancing (0 = no cap)",
    )
    parser.add_argument(
        "--roi_coords",
        type=int,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        default=proc.get("roi_coords", None),
        help="Pixel-space ROI [x1 y1 x2 y2] within the annotated chunk",
    )
    parser.add_argument(
        "--mask_chunk_idx",
        type=int,
        default=proc.get("mask_chunk_idx", None),
        help="0-based index of the chunk the IRIS mask annotates (default: from configs/data.yaml)",
    )

    args = parser.parse_args()
    build_ml_dataset(
        interim_path=args.input,
        output_path=args.output,
        mask_dir=args.mask_dir,
        patch_size=args.patch_size,
        n_bands=args.n_bands,
        random_state=args.random_state,
        max_samples=args.max_samples,
        roi_coords=args.roi_coords,
        mask_chunk_idx=args.mask_chunk_idx,
    )
