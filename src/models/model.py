"""
Model definitions — Sea-ice and Lead Classification.

Six classifier families are provided:
  PolynomialClassifier   — sklearn Pipeline (PolynomialFeatures + LogisticRegression)
  MLPClassifier          — TensorFlow/Keras MLP with dropout + early stopping
  GPClassifier           — sklearn GaussianProcessClassifier (RBF kernel)
  CNNClassifier          — TensorFlow/Keras 2D-CNN for (3,3,21) patches
  RFClassifier           — sklearn RandomForestClassifier
  ViTClassifier          — TensorFlow/Keras Vision Transformer for (3,3,21) patches

All classes share a consistent fit(X, y) / predict(X) / predict_proba(X)
interface so that train.py, predict.py, and hyperparameter.py can treat them
interchangeably.

Input shapes:
  Flat-input models (Poly, MLP, GP, RF):
      receive X of shape (N, 3, 3, 21) and flatten to (N, 189) internally.
  Spatial models (CNN, ViT):
      receive X of shape (N, 3, 3, 21) directly.

Labels: integer 0 (sea_ice) or 1 (lead).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

# ---------------------------------------------------------------------------
# Helper — flatten spatial patches for flat-input classifiers
# ---------------------------------------------------------------------------


def _flat(X):
    """Reshape (N, P, P, B) → (N, P*P*B)."""
    return X.reshape(len(X), -1)


# ---------------------------------------------------------------------------
# 1. Polynomial Classifier
# ---------------------------------------------------------------------------


class PolynomialClassifier:
    """
    Polynomial feature expansion + Logistic Regression.

    Internally flattens (N, 3, 3, 21) patches to (N, 189).
    """

    def __init__(self, degree=2, C=1.0):
        self.degree = degree
        self.C = C
        self.model = Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                ("lr", LogisticRegression(C=C, max_iter=1000, solver="lbfgs")),
            ]
        )

    def fit(self, X, y):
        self.model.fit(_flat(X), y)

    def predict(self, X):
        return self.model.predict(_flat(X))

    def predict_proba(self, X):
        return self.model.predict_proba(_flat(X))


# ---------------------------------------------------------------------------
# 2. MLP Classifier
# ---------------------------------------------------------------------------


class MLPClassifier:
    """
    Two-hidden-layer MLP (TensorFlow/Keras) with dropout and early stopping.

    Internally flattens (N, 3, 3, 21) patches to (N, 189).
    """

    def __init__(
        self,
        hidden_units=256,
        epochs=50,
        batch_size=256,
        lr=0.001,
        dropout_rate=0.3,
        patience=5,
    ):
        self.hidden_units = hidden_units
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.dropout_rate = dropout_rate
        self.patience = patience
        self.model = None  # built lazily in fit()

    def _build(self, input_dim):
        import tensorflow as tf
        from tensorflow.keras.layers import Dense, Dropout, Input
        from tensorflow.keras.models import Sequential

        m = Sequential(
            [
                Input(shape=(input_dim,)),
                Dense(self.hidden_units, activation="relu"),
                Dropout(self.dropout_rate),
                Dense(self.hidden_units, activation="relu"),
                Dropout(self.dropout_rate),
                Dense(2, activation="softmax"),
            ]
        )
        m.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return m

    def fit(self, X, y):
        from tensorflow.keras.callbacks import EarlyStopping

        X_flat = _flat(X)
        self.model = self._build(X_flat.shape[1])
        hist = self.model.fit(
            X_flat,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                    verbose=0,
                )
            ],
            verbose=0,
        )
        self.history = hist.history  # dict: loss, val_loss, accuracy, val_accuracy

    def predict(self, X):
        proba = self.model.predict(_flat(X), verbose=0)
        return proba.argmax(axis=1).astype(np.int8)

    def predict_proba(self, X):
        return self.model.predict(_flat(X), verbose=0)


# ---------------------------------------------------------------------------
# 3. Gaussian Process Classifier
# ---------------------------------------------------------------------------


class GPClassifier:
    """
    Gaussian Process Classifier (sklearn) with RBF kernel + standard scaling.

    Internally flattens (N, 3, 3, 21) patches to (N, 189).
    GP is O(n³) in training; max_train_size caps the number of training
    samples used to keep wall-time under control (default 500 → ~7s on 36 CPUs).
    StandardScaler is applied before fitting to improve convergence.
    """

    def __init__(self, n_restarts=1, max_train_size=500):
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF
        from sklearn.preprocessing import StandardScaler

        self.max_train_size = max_train_size
        self.scaler = StandardScaler()
        self.model = GaussianProcessClassifier(
            kernel=RBF(),
            n_restarts_optimizer=n_restarts,
            random_state=42,
        )

    def fit(self, X, y):
        Xf = _flat(X)
        if len(Xf) > self.max_train_size:
            rng = np.random.default_rng(42)
            n_per_class = self.max_train_size // 2
            idx0 = np.where(y == 0)[0]
            idx1 = np.where(y == 1)[0]
            sel = np.concatenate(
                [
                    rng.choice(idx0, size=min(n_per_class, len(idx0)), replace=False),
                    rng.choice(idx1, size=min(n_per_class, len(idx1)), replace=False),
                ]
            )
            print(
                f"  GP: subsampling {len(Xf)} → {len(sel)} samples "
                f"(max_train_size={self.max_train_size})"
            )
            Xf, y = Xf[sel], y[sel]
        Xf = self.scaler.fit_transform(Xf)
        self.model.fit(Xf, y)

    def predict(self, X):
        return self.model.predict(self.scaler.transform(_flat(X))).astype(np.int8)

    def predict_proba(self, X):
        return self.model.predict_proba(self.scaler.transform(_flat(X)))


# ---------------------------------------------------------------------------
# 4. CNN Classifier
# ---------------------------------------------------------------------------


class CNNClassifier:
    """
    2D Convolutional Neural Network for (3, 3, 21) spectral-spatial patches.
    """

    def __init__(
        self,
        filters=32,
        dense_units=64,
        dropout=0.3,
        epochs=20,
        batch_size=256,
        lr=0.001,
        patience=5,
    ):
        self.filters = filters
        self.dense_units = dense_units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.model = self._build()

    def _build(self):
        import tensorflow as tf
        from tensorflow.keras.layers import (Conv2D, Dense, Dropout, Flatten,
                                             Input, MaxPooling2D)
        from tensorflow.keras.models import Sequential

        m = Sequential(
            [
                Input(shape=(3, 3, 21)),
                Conv2D(self.filters, kernel_size=(2, 2), padding="same", activation="relu"),
                MaxPooling2D(pool_size=(1, 1)),  # preserve 3×3 spatial for tiny input
                Flatten(),
                Dense(self.dense_units, activation="relu"),
                Dropout(self.dropout),
                Dense(2, activation="softmax"),
            ]
        )
        m.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return m

    def fit(self, X, y):
        from tensorflow.keras.callbacks import EarlyStopping

        hist = self.model.fit(
            X,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                    verbose=0,
                )
            ],
            verbose=0,
        )
        self.history = hist.history  # dict: loss, val_loss, accuracy, val_accuracy

    def predict(self, X):
        proba = self.model.predict(X, verbose=0)
        return proba.argmax(axis=1).astype(np.int8)

    def predict_proba(self, X):
        return self.model.predict(X, verbose=0)

    @classmethod
    def load(cls, path):
        import tensorflow as tf

        instance = cls()
        instance.model = tf.keras.models.load_model(path)
        return instance


# ---------------------------------------------------------------------------
# 5. Random Forest Classifier
# ---------------------------------------------------------------------------


class RFClassifier:
    """
    Random Forest Classifier (sklearn).

    Internally flattens (N, 3, 3, 21) patches to (N, 189).
    """

    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        class_weight="balanced",
    ):
        from sklearn.ensemble import RandomForestClassifier as _RFC

        from src.utils.config_loader import load_config as _load_cfg
        _cpu_threads = int(_load_cfg().get("compute", {}).get("cpu_threads", -1))
        self.model = _RFC(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            class_weight=class_weight,
            random_state=42,
            n_jobs=_cpu_threads,
        )

    def fit(self, X, y):
        self.model.fit(_flat(X), y)

    def predict(self, X):
        return self.model.predict(_flat(X)).astype(np.int8)

    def predict_proba(self, X):
        return self.model.predict_proba(_flat(X))


# ---------------------------------------------------------------------------
# 6. Vision Transformer (ViT) Classifier
# ---------------------------------------------------------------------------


class ViTClassifier:
    """
    Lightweight Vision Transformer for (3, 3, 21) spectral-spatial patches.

    Each of the 9 spatial pixels becomes a token; spectral bands are linearly
    projected to projection_dim dimensions.
    """

    def __init__(
        self,
        patch_size=1,
        projection_dim=32,
        num_heads=4,
        transformer_layers=4,
        mlp_units=None,
        dropout=0.1,
        epochs=20,
        batch_size=256,
        lr=0.001,
        patience=5,
    ):
        self.patch_size = patch_size
        self.projection_dim = projection_dim
        self.num_heads = num_heads
        self.transformer_layers = transformer_layers
        self.mlp_units = mlp_units or [256, 128]
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.model = self._build()

    def _build(self):
        import tensorflow as tf
        from tensorflow.keras import Model, layers

        # Input: (batch, 3, 3, 21)
        inputs = tf.keras.Input(shape=(3, 3, 21))

        # Flatten spatial dims → sequence of 9 tokens, each of length 21
        # Then project each token to projection_dim
        x = layers.Reshape((9, 21))(inputs)  # (B, 9, 21)
        x = layers.Dense(self.projection_dim)(x)  # (B, 9, proj_dim)

        # Positional embedding
        positions = tf.range(start=0, limit=9, delta=1)
        pos_embed = layers.Embedding(input_dim=9, output_dim=self.projection_dim)
        x = x + pos_embed(positions)

        # Transformer encoder blocks
        for _ in range(self.transformer_layers):
            # Layer norm + Multi-head attention
            x1 = layers.LayerNormalization(epsilon=1e-6)(x)
            attn = layers.MultiHeadAttention(
                num_heads=self.num_heads,
                key_dim=self.projection_dim // self.num_heads,
                dropout=self.dropout,
            )(x1, x1)
            x = layers.Add()([attn, x])

            # Layer norm + MLP (project back to projection_dim for residual)
            x2 = layers.LayerNormalization(epsilon=1e-6)(x)
            for units in self.mlp_units:
                x2 = layers.Dense(units, activation="gelu")(x2)
                x2 = layers.Dropout(self.dropout)(x2)
            x2 = layers.Dense(self.projection_dim)(x2)  # project back
            x = layers.Add()([x2, x])

        # Global average pool + classification head
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.LayerNormalization(epsilon=1e-6)(x)
        outputs = layers.Dense(2, activation="softmax")(x)

        model = Model(inputs, outputs)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(self, X, y):
        from tensorflow.keras.callbacks import EarlyStopping

        hist = self.model.fit(
            X,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                    verbose=0,
                )
            ],
            verbose=0,
        )
        self.history = hist.history  # dict: loss, val_loss, accuracy, val_accuracy

    def predict(self, X):
        proba = self.model.predict(X, verbose=0)
        return proba.argmax(axis=1).astype(np.int8)

    def predict_proba(self, X):
        return self.model.predict(X, verbose=0)

    @classmethod
    def load(cls, path):
        import tensorflow as tf

        instance = cls()
        instance.model = tf.keras.models.load_model(path)
        return instance
