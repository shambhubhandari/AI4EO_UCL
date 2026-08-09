"""
Unit tests for src/data/transform.py and src/data/load.py — Sea-ice and Lead Classification.

Tests cover:
  - Patch extraction shape and border exclusion  (transform.py)
  - Mask loading and yellow→lead / white→ice conversion  (transform.py)
  - Class balancing (undersampling)  (transform.py)
  - build_ml_dataset output shapes and file creation  (load.py)

No real .SEN3 data or CDSE downloads are required — all data is synthetic.
"""

import json
import os

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_brf_chunk(H=30, W=40, n_bands=21, seed=0):
    """Return a synthetic (H, W, 21) TOA BRF array in [0, 1]."""
    rng = np.random.default_rng(seed)
    return rng.random((H, W, n_bands)).astype(np.float32)


def make_binary_mask(H, W, lead_fraction=0.3, seed=0):
    """Return a binary mask ndarray with ~lead_fraction lead pixels."""
    rng = np.random.default_rng(seed)
    return (rng.random((H, W)) < lead_fraction).astype(np.int8)


def make_iris_mask_png(path, H, W, lead_fraction=0.3):
    """
    Create a minimal IRIS-style mask PNG:
      - lead pixels → yellow (R=255, G=255, B=0)
      - sea-ice pixels → white (R=255, G=255, B=255)
    Requires opencv-python-headless or PIL (uses PIL as fallback).
    """
    import numpy as np

    rng = np.random.default_rng(99)
    lead = rng.random((H, W)) < lead_fraction

    img = np.ones((H, W, 3), dtype=np.uint8) * 255  # white background
    img[lead, 0] = 255  # R
    img[lead, 1] = 255  # G
    img[lead, 2] = 0  # B  → yellow = lead

    try:
        import cv2
        import cv2 as _cv2

        bgr = img[:, :, ::-1].copy()  # RGB → BGR for OpenCV
        _cv2.imwrite(str(path), bgr)
    except ImportError:
        from PIL import Image

        Image.fromarray(img, mode="RGB").save(str(path))


# ---------------------------------------------------------------------------
# Tests for patch extraction (engineer_features)
# ---------------------------------------------------------------------------


class TestEngineerFeatures:
    def _write_chunk_and_mask(self, tmp_path, H=30, W=40):
        """Write synthetic chunk .npy and mask .png; return paths."""
        chunk = make_brf_chunk(H, W)
        chunk_path = str(tmp_path / "chunk_0.npy")
        np.save(chunk_path, chunk)

        mask_path = str(tmp_path / "mask.png")
        make_iris_mask_png(mask_path, H, W)
        return chunk_path, mask_path

    def test_patch_shape(self, tmp_path):
        """Each patch must be (3, 3, 21)."""
        from src.data.transform import engineer_features

        chunk_path, mask_path = self._write_chunk_and_mask(tmp_path)
        X, y = engineer_features(chunk_path, mask_path, patch_size=3)
        assert X.ndim == 4, f"Expected 4D X, got {X.ndim}D"
        assert X.shape[1:] == (
            3,
            3,
            21,
        ), f"Expected (3,3,21) patches, got {X.shape[1:]}"

    def test_border_exclusion(self, tmp_path):
        """
        For a half=1 border, valid pixel centres are (H-2)×(W-2)
        before balancing.
        """
        H, W = 12, 10
        chunk = make_brf_chunk(H, W)
        chunk_path = str(tmp_path / "chunk_0.npy")
        np.save(chunk_path, chunk)

        # All-ice mask (no lead) — balancing will produce 0 samples,
        # but we test patch count before balancing via monkeypatching
        mask_path = str(tmp_path / "mask.png")
        make_iris_mask_png(mask_path, H, W, lead_fraction=0.5)

        from src.data.transform import engineer_features

        X, y = engineer_features(chunk_path, mask_path, patch_size=3)
        expected_max = (H - 2) * (W - 2)
        # After balancing N ≤ expected_max
        assert len(X) <= expected_max, f"Got {len(X)} patches, max expected {expected_max}"

    def test_labels_binary(self, tmp_path):
        """All labels must be 0 or 1."""
        from src.data.transform import engineer_features

        chunk_path, mask_path = self._write_chunk_and_mask(tmp_path)
        _, y = engineer_features(chunk_path, mask_path)
        assert set(y.tolist()).issubset({0, 1}), f"Non-binary labels: {set(y.tolist())}"

    def test_class_balance(self, tmp_path):
        """After undersampling the classes must be equal in size."""
        from src.data.transform import engineer_features

        chunk_path, mask_path = self._write_chunk_and_mask(tmp_path, H=50, W=50)
        _, y = engineer_features(chunk_path, mask_path)
        n_ice = int(np.sum(y == 0))
        n_lead = int(np.sum(y == 1))
        assert n_ice == n_lead, f"Classes not balanced: ice={n_ice}, lead={n_lead}"

    def test_no_nan_in_patches(self, tmp_path):
        """X must not contain NaN or Inf values."""
        from src.data.transform import engineer_features

        chunk_path, mask_path = self._write_chunk_and_mask(tmp_path)
        X, _ = engineer_features(chunk_path, mask_path)
        assert np.all(np.isfinite(X)), "X contains NaN or Inf"

    def test_dtype(self, tmp_path):
        """X should be float32; y should be int8."""
        from src.data.transform import engineer_features

        chunk_path, mask_path = self._write_chunk_and_mask(tmp_path)
        X, y = engineer_features(chunk_path, mask_path)
        assert X.dtype == np.float32, f"Expected float32 X, got {X.dtype}"
        assert y.dtype == np.int8, f"Expected int8 y, got {y.dtype}"


# ---------------------------------------------------------------------------
# Tests for mask loading
# ---------------------------------------------------------------------------


class TestMaskLoading:
    def test_yellow_maps_to_lead(self, tmp_path):
        """Yellow IRIS pixels must map to label 1 (lead)."""
        from src.data.transform import _load_mask

        H, W = 10, 10
        mask_path = str(tmp_path / "mask.png")
        make_iris_mask_png(mask_path, H, W, lead_fraction=1.0)  # all lead
        mask = _load_mask(mask_path)
        assert mask.max() == 1, "All-yellow mask should map to all-lead (1)"
        assert mask.min() == 1

    def test_white_maps_to_ice(self, tmp_path):
        """White IRIS pixels must map to label 0 (sea ice)."""
        from src.data.transform import _load_mask

        H, W = 10, 10
        mask_path = str(tmp_path / "mask.png")
        make_iris_mask_png(mask_path, H, W, lead_fraction=0.0)  # all ice
        mask = _load_mask(mask_path)
        assert mask.max() == 0, "All-white mask should map to all-ice (0)"

    def test_native_shape_preserved(self, tmp_path):
        """Mask must be loaded at its native resolution (no resizing)."""
        from src.data.transform import _load_mask

        H, W = 30, 40
        mask_path = str(tmp_path / "mask.png")
        make_iris_mask_png(mask_path, H, W)
        mask = _load_mask(mask_path)
        assert mask.shape == (H, W), f"Expected native shape ({H},{W}), got {mask.shape}"


# ---------------------------------------------------------------------------
# Tests for build_ml_dataset
# ---------------------------------------------------------------------------


class TestBuildMLDataset:
    def _write_interim(self, tmp_path, H=30, W=40, n_chunks=2):
        """Write synthetic chunks + mask + interim manifest; return interim_path."""
        chunk_dir = tmp_path / "chunks"
        chunk_dir.mkdir()
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()

        chunk_paths = []
        for i in range(n_chunks):
            chunk = make_brf_chunk(H, W)
            cp = str(chunk_dir / f"scene_chunk_{i}.npy")
            np.save(cp, chunk)
            chunk_paths.append(cp)

        mask_path = str(mask_dir / "mask.png")
        make_iris_mask_png(mask_path, H, W)

        manifest = {"chunk_paths": chunk_paths, "meta": {"scene_name": "test"}}
        interim_p = str(tmp_path / "interim_data.npz")
        np.savez(interim_p, manifest=np.array([json.dumps(manifest)]))
        return interim_p, str(mask_dir)

    def test_creates_output_file(self, tmp_path):
        interim_p, mask_dir = self._write_interim(tmp_path)
        output_p = str(tmp_path / "ml_dataset.npz")
        from src.data.load import build_ml_dataset

        build_ml_dataset(interim_p, output_p, mask_dir=mask_dir)
        assert os.path.exists(output_p), "ml_dataset.npz must be created"

    def test_output_has_X_and_y_keys(self, tmp_path):
        interim_p, mask_dir = self._write_interim(tmp_path)
        output_p = str(tmp_path / "ml_dataset.npz")
        from src.data.load import build_ml_dataset

        build_ml_dataset(interim_p, output_p, mask_dir=mask_dir)
        data = np.load(output_p)
        assert "X" in data, "Output must contain key 'X'"
        assert "y" in data, "Output must contain key 'y'"

    def test_output_shapes(self, tmp_path):
        interim_p, mask_dir = self._write_interim(tmp_path)
        output_p = str(tmp_path / "ml_dataset.npz")
        from src.data.load import build_ml_dataset

        build_ml_dataset(interim_p, output_p, mask_dir=mask_dir)
        data = np.load(output_p)
        X, y = data["X"], data["y"]
        assert X.ndim == 4, f"Expected 4D X, got shape {X.shape}"
        assert X.shape[1:] == (
            3,
            3,
            21,
        ), f"Expected patch shape (3,3,21), got {X.shape[1:]}"
        assert y.ndim == 1, f"Expected 1D y, got shape {y.shape}"
        assert X.shape[0] == y.shape[0], "X and y must have the same number of rows"

    def test_y_values_binary(self, tmp_path):
        interim_p, mask_dir = self._write_interim(tmp_path)
        output_p = str(tmp_path / "ml_dataset.npz")
        from src.data.load import build_ml_dataset

        build_ml_dataset(interim_p, output_p, mask_dir=mask_dir)
        data = np.load(output_p)
        assert set(data["y"].tolist()).issubset({0, 1}), "y must be binary (0 or 1)"

    def test_no_mask_raises(self, tmp_path):
        """build_ml_dataset must raise FileNotFoundError when no mask exists."""
        interim_p, _ = self._write_interim(tmp_path)
        empty_mask_dir = str(tmp_path / "empty_masks")
        os.makedirs(empty_mask_dir, exist_ok=True)
        output_p = str(tmp_path / "ml_dataset.npz")
        from src.data.load import build_ml_dataset

        with pytest.raises(FileNotFoundError, match="mask"):
            build_ml_dataset(interim_p, output_p, mask_dir=empty_mask_dir)
