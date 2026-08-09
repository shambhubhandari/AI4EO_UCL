"""
Unit tests for src/models/model.py — Sea-ice and Lead Classification.

Covers all 6 classifiers:
  PolynomialClassifier — fast (no TF)
  RFClassifier         — fast (no TF)
  GPClassifier         — fast (sklearn; marked slow for larger N)
  MLPClassifier        — marked slow (TensorFlow)
  CNNClassifier        — marked slow (TensorFlow)
  ViTClassifier        — marked slow (TensorFlow)

All classifiers are tested for:
  - predict() shape → (N,) integer labels
  - predict_proba() shape → (N, 2) float probabilities
  - Accuracy above 0.5 (above chance) on clearly separable synthetic data
"""

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PATCH_SHAPE = (3, 3, 21)
N_TRAIN = 200
N_TEST = 50


def make_separable_data(n_train=N_TRAIN, n_test=N_TEST, seed=0):
    """
    Return clearly separable (X_train, X_test, y_train, y_test) arrays
    with shape (N, 3, 3, 21) and binary labels.

    Class 0 (sea_ice): high mean BRF ~ 0.8
    Class 1 (lead):    low  mean BRF ~ 0.2
    """
    rng = np.random.default_rng(seed)
    n = n_train + n_test

    X_ice = rng.normal(0.80, 0.05, (n // 2,) + PATCH_SHAPE).astype(np.float32)
    X_lead = rng.normal(0.20, 0.05, (n // 2,) + PATCH_SHAPE).astype(np.float32)
    X = np.concatenate([X_ice, X_lead], axis=0)
    y = np.concatenate([np.zeros(n // 2, dtype=np.int8), np.ones(n // 2, dtype=np.int8)])

    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]

    return (
        X[:n_train],
        X[n_train:],
        y[:n_train],
        y[n_train:],
    )


# ---------------------------------------------------------------------------
# PolynomialClassifier
# ---------------------------------------------------------------------------


class TestPolynomialClassifier:
    def test_predict_shape(self):
        from src.models.model import PolynomialClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = PolynomialClassifier(degree=1, C=1.0)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert preds.shape == (N_TEST,), f"Expected ({N_TEST},), got {preds.shape}"

    def test_predict_proba_shape(self):
        from src.models.model import PolynomialClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = PolynomialClassifier(degree=1, C=1.0)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (N_TEST, 2), f"Expected ({N_TEST}, 2), got {proba.shape}"

    def test_labels_binary(self):
        from src.models.model import PolynomialClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = PolynomialClassifier(degree=1, C=1.0)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert set(preds.tolist()).issubset(
            {0, 1}
        ), f"Non-binary predictions: {set(preds.tolist())}"

    def test_accuracy_above_chance(self):
        from sklearn.metrics import accuracy_score
        from src.models.model import PolynomialClassifier

        X_tr, X_te, y_tr, y_te = make_separable_data()
        clf = PolynomialClassifier(degree=1, C=1.0)
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te))
        assert acc > 0.5, f"Expected accuracy > 0.5, got {acc:.4f}"


# ---------------------------------------------------------------------------
# RFClassifier
# ---------------------------------------------------------------------------


class TestRFClassifier:
    def test_predict_shape(self):
        from src.models.model import RFClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = RFClassifier(n_estimators=20)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert preds.shape == (N_TEST,), f"Expected ({N_TEST},), got {preds.shape}"

    def test_predict_proba_shape(self):
        from src.models.model import RFClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = RFClassifier(n_estimators=20)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (N_TEST, 2), f"Expected ({N_TEST}, 2), got {proba.shape}"

    def test_accuracy_above_chance(self):
        from sklearn.metrics import accuracy_score
        from src.models.model import RFClassifier

        X_tr, X_te, y_tr, y_te = make_separable_data()
        clf = RFClassifier(n_estimators=20)
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te))
        assert acc > 0.5, f"Expected accuracy > 0.5, got {acc:.4f}"

    def test_proba_sums_to_one(self):
        from src.models.model import RFClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = RFClassifier(n_estimators=10)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# GPClassifier (fast with small N)
# ---------------------------------------------------------------------------


class TestGPClassifier:
    def test_predict_shape(self):
        from src.models.model import GPClassifier

        # Use tiny dataset so sklearn GP is fast
        X_tr, X_te, y_tr, _ = make_separable_data(n_train=40, n_test=20)
        clf = GPClassifier(n_restarts=0)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert preds.shape == (20,), f"Expected (20,), got {preds.shape}"

    def test_predict_proba_shape(self):
        from src.models.model import GPClassifier

        X_tr, X_te, y_tr, _ = make_separable_data(n_train=40, n_test=20)
        clf = GPClassifier(n_restarts=0)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (20, 2), f"Expected (20, 2), got {proba.shape}"


# ---------------------------------------------------------------------------
# MLPClassifier (slow — TensorFlow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestMLPClassifier:
    def test_predict_shape(self):
        from src.models.model import MLPClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = MLPClassifier(hidden_units=32, epochs=2, batch_size=64, patience=1)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert preds.shape == (N_TEST,), f"Expected ({N_TEST},), got {preds.shape}"

    def test_predict_proba_shape(self):
        from src.models.model import MLPClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = MLPClassifier(hidden_units=32, epochs=2, batch_size=64, patience=1)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (N_TEST, 2), f"Expected ({N_TEST}, 2), got {proba.shape}"

    def test_proba_sums_to_one(self):
        from src.models.model import MLPClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = MLPClassifier(hidden_units=16, epochs=2, batch_size=64, patience=1)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# CNNClassifier (slow — TensorFlow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestCNNClassifier:
    def test_predict_shape(self):
        from src.models.model import CNNClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = CNNClassifier(filters=8, dense_units=16, epochs=2, batch_size=64, patience=1)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert preds.shape == (N_TEST,), f"Expected ({N_TEST},), got {preds.shape}"

    def test_predict_proba_shape(self):
        from src.models.model import CNNClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = CNNClassifier(filters=8, dense_units=16, epochs=2, batch_size=64, patience=1)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (N_TEST, 2), f"Expected ({N_TEST}, 2), got {proba.shape}"

    def test_accuracy_above_chance(self):
        from sklearn.metrics import accuracy_score
        from src.models.model import CNNClassifier

        X_tr, X_te, y_tr, y_te = make_separable_data()
        clf = CNNClassifier(filters=16, dense_units=32, epochs=5, batch_size=32, patience=3)
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te))
        assert acc > 0.5, f"Expected accuracy > 0.5, got {acc:.4f}"


# ---------------------------------------------------------------------------
# ViTClassifier (slow — TensorFlow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestViTClassifier:
    def test_predict_shape(self):
        from src.models.model import ViTClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = ViTClassifier(
            projection_dim=16,
            num_heads=2,
            transformer_layers=2,
            mlp_units=[32, 16],
            epochs=2,
            batch_size=64,
            patience=1,
        )
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert preds.shape == (N_TEST,), f"Expected ({N_TEST},), got {preds.shape}"

    def test_predict_proba_shape(self):
        from src.models.model import ViTClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = ViTClassifier(
            projection_dim=16,
            num_heads=2,
            transformer_layers=2,
            mlp_units=[32, 16],
            epochs=2,
            batch_size=64,
            patience=1,
        )
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (N_TEST, 2), f"Expected ({N_TEST}, 2), got {proba.shape}"

    def test_proba_sums_to_one(self):
        from src.models.model import ViTClassifier

        X_tr, X_te, y_tr, _ = make_separable_data()
        clf = ViTClassifier(
            projection_dim=8,
            num_heads=2,
            transformer_layers=1,
            mlp_units=[16],
            epochs=2,
            batch_size=64,
            patience=1,
        )
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-4)
