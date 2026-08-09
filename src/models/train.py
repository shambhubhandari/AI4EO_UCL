"""
Model training with MLflow experiment tracking — Sea-ice and Lead Classification.

Usage
-----
    python src/models/train.py --model cnn  --data data/processed/ml_dataset.npz --output models/
    python src/models/train.py --model rf   --data data/processed/ml_dataset.npz --output models/
    python src/models/train.py --model vit  --data data/processed/ml_dataset.npz --output models/
    python src/models/train.py --model poly --data data/processed/ml_dataset.npz --output models/
    python src/models/train.py --model nn   --data data/processed/ml_dataset.npz --output models/
    python src/models/train.py --model gp   --data data/processed/ml_dataset.npz --output models/

The experiment name, registry name, and model prefix are read from environment
variables (see src/utils/mlflow_utils.py) so no hardcoding is needed.
"""

import argparse
import json
import os
import subprocess
from datetime import datetime

import mlflow
import mlflow.keras
import mlflow.sklearn
import numpy as np
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.metrics import (accuracy_score,
                             average_precision_score, classification_report,
                             cohen_kappa_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from src.models import model as models
from src.utils.mlflow_utils import (CHAMPION_ALIAS, EXPERIMENT_NAME,
                                    MODEL_PREFIX, setup_mlflow_tracking)

# Valid constructor kwargs for each model type.
# Only these keys are forwarded from the merged config; everything else is
# consumed by the training harness (test_size, random_state, etc.).
_MODEL_PARAMS: dict[str, tuple[str, ...]] = {
    "cnn": (
        "filters",
        "dense_units",
        "dropout",
        "epochs",
        "batch_size",
        "lr",
        "patience",
    ),
    "rf": ("n_estimators", "max_depth", "min_samples_split", "class_weight"),
    "vit": (
        "patch_size",
        "projection_dim",
        "num_heads",
        "transformer_layers",
        "mlp_units",
        "dropout",
        "epochs",
        "batch_size",
        "lr",
        "patience",
    ),
    "poly": ("degree", "C"),
    "nn": ("hidden_units", "epochs", "batch_size", "dropout_rate", "patience", "lr"),
    "gp": ("n_restarts", "max_train_size"),
}

_MODEL_CLASSES = {
    "cnn": lambda kw: models.CNNClassifier(**kw),
    "rf": lambda kw: models.RFClassifier(**kw),
    "vit": lambda kw: models.ViTClassifier(**kw),
    "poly": lambda kw: models.PolynomialClassifier(**kw),
    "nn": lambda kw: models.MLPClassifier(**kw),
    "gp": lambda kw: models.GPClassifier(**kw),
}


def _git_hash():
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


def _classification_metrics(y_true, y_pred, prefix, y_prob=None):
    """Compute accuracy, F1, precision, recall, kappa, and optionally AUC-ROC/PR."""
    m = {
        f"{prefix}_acc": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_f1": float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
        f"{prefix}_precision": float(
            precision_score(y_true, y_pred, average="binary", zero_division=0)
        ),
        f"{prefix}_recall": float(recall_score(y_true, y_pred, average="binary", zero_division=0)),
        f"{prefix}_kappa": float(cohen_kappa_score(y_true, y_pred)),
        # Per-class F1 (ice=0, lead=1)
        f"{prefix}_f1_ice": float(
            f1_score(y_true, y_pred, pos_label=0, average="binary", zero_division=0)
        ),
        f"{prefix}_f1_lead": float(
            f1_score(y_true, y_pred, pos_label=1, average="binary", zero_division=0)
        ),
    }
    if y_prob is not None:
        try:
            m[f"{prefix}_auc_roc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            m[f"{prefix}_auc_pr"] = float(average_precision_score(y_true, y_prob[:, 1]))
        except Exception:
            pass
    return m


def train(model_type, data_path, output_dir, **hyperparams):
    """
    Train one classifier, log to MLflow, and register the model.

    Parameters
    ----------
    model_type : str
        One of 'cnn', 'rf', 'vit', 'poly', 'nn', 'gp'.
    data_path : str
        Path to ml_dataset.npz (keys: 'X' shape (N,3,3,21), 'y' shape (N,)).
    output_dir : str
        Kept for CLI compatibility; models are serialised via MLflow registry.
    **hyperparams
        Model-specific hyperparameters (overrides configs/models.yaml defaults).

    Returns
    -------
    (run_id, val_f1) : tuple[str, float]
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── Compute resource configuration (reads configs/deployment.yaml) ───────
    import tensorflow as tf
    from src.utils.config_loader import load_config as _load_cfg
    _compute = _load_cfg().get("compute", {})
    # COMPUTE_DEVICE env var overrides configs/deployment.yaml (used by make colab-gpu/tpu)
    _device        = os.environ.get("COMPUTE_DEVICE", _compute.get("device", "gpu")).lower()
    _gpu_id        = int(_compute.get("gpu_id", 0))
    _mem_growth    = bool(_compute.get("gpu_memory_growth", True))
    _cpu_threads   = int(_compute.get("cpu_threads", -1))

    _strategy = None  # tf.distribute strategy; None → default (single device)

    if _device == "tpu":
        try:
            resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
            tf.config.experimental_connect_to_cluster(resolver)
            tf.tpu.experimental.initialize_tpu_system(resolver)
            _strategy = tf.distribute.TPUStrategy(resolver)
            print(f"[compute] Using TPU: {resolver.master()}  "
                  f"({_strategy.num_replicas_in_sync} replicas)")
        except Exception as e:
            print(f"[compute] TPU init failed ({e}); falling back to CPU.")
            _device = "cpu"

    if _device == "gpu":
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            print("[compute] device=gpu but no GPU found — falling back to CPU.")
            _device = "cpu"
        else:
            if _gpu_id >= len(gpus):
                print(f"[compute] gpu_id={_gpu_id} out of range ({len(gpus)} GPU(s)); "
                      f"using gpu_id=0.")
                _gpu_id = 0
            tf.config.set_visible_devices(gpus[_gpu_id], "GPU")
            if _mem_growth:
                tf.config.experimental.set_memory_growth(gpus[_gpu_id], True)
            print(f"[compute] Using GPU {_gpu_id}: {gpus[_gpu_id].name}")

    if _device == "cpu":
        tf.config.set_visible_devices([], "GPU")  # hide all GPUs → CPU only
        n = None if _cpu_threads == -1 else _cpu_threads
        tf.config.threading.set_intra_op_parallelism_threads(n or 0)
        tf.config.threading.set_inter_op_parallelism_threads(n or 0)
        print(f"[compute] Using CPU  threads={_cpu_threads}")

    mlflow.set_experiment(EXPERIMENT_NAME)

    data = np.load(data_path)
    X = data["X"].astype(np.float32)  # (N, 3, 3, 21)
    y = data["y"].astype(np.int8)  # (N,)

    test_size = hyperparams.pop("test_size", 0.2)
    random_state = hyperparams.pop("random_state", 42)
    hyperparams.pop("validation_split", None)  # Keras-internal, not a constructor arg

    # Optional cap on dataset size — keeps laptop / CI runs fast. Set via
    # configs/models.yaml → training.max_samples (null = use everything).
    # Read from config directly as well as kwargs, because hyperparameter.py
    # builds its own kwargs dict and does not forward the training: block.
    max_samples = hyperparams.pop("max_samples", None)
    if max_samples is None:
        try:
            from src.utils.config_loader import load_config as _lc

            max_samples = _lc().get("training", {}).get("max_samples")
        except Exception:
            max_samples = None
    if max_samples and int(max_samples) < len(y):
        keep_idx, _ = train_test_split(
            np.arange(len(y)),
            train_size=int(max_samples),
            random_state=random_state,
            stratify=y,
        )
        print(f"[data] subsampled {int(max_samples)} of {len(y)} patches "
              f"(training.max_samples) — class balance preserved")
        X, y = X[keep_idx], y[keep_idx]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    run_name = f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "project": os.environ.get("MLFLOW_EXPERIMENT_NAME", "sea_ice_lead"),
                "pipeline": "airflow",
                "model_type": model_type,
                "task": "classification",
                "best_model": "True",
            }
        )
        mlflow.log_params(
            {
                "commit_hash": _git_hash(),
                "dataset_path": data_path,
                "model_type": model_type,
                "n_samples": len(y),
                "n_ice": int(np.sum(y == 0)),
                "n_lead": int(np.sum(y == 1)),
                **hyperparams,
            }
        )
        if os.path.exists("requirements.txt"):
            mlflow.log_artifact("requirements.txt")

        # ── Build classifier ─────────────────────────────────────────────────
        if model_type not in _MODEL_CLASSES:
            raise ValueError(
                f"Unknown model type: {model_type!r}. " f"Choose from: {', '.join(_MODEL_CLASSES)}"
            )
        valid_keys = _MODEL_PARAMS[model_type]
        _keras_models = {"cnn", "nn", "vit"}
        _kw = {k: v for k, v in hyperparams.items() if k in valid_keys}
        # TPU/multi-GPU: Keras models must be built inside the distribution strategy scope
        if _strategy is not None and model_type in _keras_models:
            with _strategy.scope():
                clf = _MODEL_CLASSES[model_type](_kw)
        else:
            clf = _MODEL_CLASSES[model_type](_kw)

        clf.fit(X_train, y_train)

        # ── Evaluate ─────────────────────────────────────────────────────────
        y_train_pred = clf.predict(X_train)
        y_pred = clf.predict(X_test)
        y_train_proba = clf.predict_proba(X_train)
        y_proba = clf.predict_proba(X_test)

        train_metrics = _classification_metrics(
            y_train, y_train_pred, "train", y_prob=y_train_proba
        )
        val_metrics = _classification_metrics(y_test, y_pred, "val", y_prob=y_proba)
        all_metrics = {**train_metrics, **val_metrics}

        # Overfitting gap metrics
        all_metrics["overfit_acc"] = train_metrics["train_acc"] - val_metrics["val_acc"]
        all_metrics["overfit_f1"] = train_metrics["train_f1"] - val_metrics["val_f1"]
        mlflow.log_metrics(all_metrics)

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # PNGs → reports/figures/evaluation/   JSONs → reports/metrics/
        eval_dir = os.path.join("reports", "figures", "evaluation")
        metrics_dir = os.path.join("reports", "metrics")
        os.makedirs(eval_dir, exist_ok=True)
        os.makedirs(metrics_dir, exist_ok=True)

        # ── Confusion matrix (counts + row-normalised %) ──────────────────────
        from sklearn.metrics import confusion_matrix as _confusion_matrix

        cm = _confusion_matrix(y_test, y_pred)
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        labels = ["sea_ice", "lead"]

        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        im = ax_cm.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        ax_cm.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=labels,
            yticklabels=labels,
            xlabel="Predicted label",
            ylabel="True label",
            title=f"{model_type} — Confusion Matrix (val)",
        )
        thresh = cm_norm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax_cm.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({cm_norm[i, j]:.1%})",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="white" if cm_norm[i, j] > thresh else "black",
                )
        fig_cm.tight_layout()
        cm_path = os.path.join(eval_dir, f"confusion_matrix_{model_type}.png")
        fig_cm.savefig(cm_path, dpi=150, bbox_inches="tight")
        plt.close(fig_cm)
        mlflow.log_artifact(cm_path)

        # ── Classification report JSON → reports/metrics/ ─────────────────────
        report = classification_report(
            y_test,
            y_pred,
            target_names=["sea_ice", "lead"],
            output_dict=True,
            zero_division=0,
        )
        report_path = os.path.join(metrics_dir, f"classification_report_{model_type}.json")
        with open(report_path, "w") as fh:
            json.dump(report, fh, indent=2)
        mlflow.log_artifact(report_path)

        # ── Train metrics JSON → reports/metrics/ ─────────────────────────────
        train_metrics_path = os.path.join(metrics_dir, f"train_metrics_{model_type}.json")
        with open(train_metrics_path, "w") as fh:
            json.dump({k: float(v) for k, v in train_metrics.items()}, fh, indent=2)
        mlflow.log_artifact(train_metrics_path)

        # ── Training history (Keras models only) ──────────────────────────────
        history = getattr(clf, "history", None)
        if history:
            # Log final epoch metrics as MLflow scalars
            n_epochs = len(history.get("loss", []))
            mlflow.log_metric("epochs_run", n_epochs)

            # Save full history JSON → reports/metrics/
            hist_path = os.path.join(metrics_dir, f"training_history_{model_type}.json")
            with open(hist_path, "w") as fh:
                json.dump({k: [float(v) for v in vs] for k, vs in history.items()}, fh)
            mlflow.log_artifact(hist_path)

            # Loss + accuracy curves PNG → reports/figures/evaluation/
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].plot(history["loss"], label="train loss")
            axes[0].plot(history["val_loss"], label="val loss")
            axes[0].set_title(f"{model_type} — Loss")
            axes[0].set_xlabel("Epoch")
            axes[0].legend()

            axes[1].plot(history["accuracy"], label="train acc")
            axes[1].plot(history["val_accuracy"], label="val acc")
            axes[1].set_title(f"{model_type} — Accuracy")
            axes[1].set_xlabel("Epoch")
            axes[1].legend()

            fig.tight_layout()
            hist_png = os.path.join(eval_dir, f"training_history_{model_type}.png")
            fig.savefig(hist_png, dpi=150, bbox_inches="tight")
            plt.close(fig)
            mlflow.log_artifact(hist_png)

        # ── Register model ───────────────────────────────────────────────────
        registered_name = f"{MODEL_PREFIX}_{model_type}"
        mlflow.log_params({"registered_model_name": registered_name})

        keras_types = ("cnn", "nn", "vit")
        if model_type in keras_types:
            # Log Keras model (the inner .model attribute)
            keras_model = clf.model
            sig = mlflow.models.infer_signature(
                X_test.reshape(len(X_test), -1) if model_type not in ("cnn", "vit") else X_test,
                y_pred,
            )
            mlflow.keras.log_model(
                keras_model,
                name="model",
                signature=sig,
                registered_model_name=registered_name,
            )
        else:
            sig = mlflow.models.infer_signature(X_test.reshape(len(X_test), -1), y_pred)
            mlflow.sklearn.log_model(
                clf,
                name="model",
                signature=sig,
                registered_model_name=registered_name,
                serialization_format="cloudpickle",
                skops_trusted_types=[
                    "src.models.model.RFClassifier",
                    "src.models.model.PolynomialClassifier",
                    "src.models.model.GPClassifier",
                ],
            )

        # Set @champion alias on this model's per-type registry entry so
        # predict.py can load directly without falling back to version numbers.
        _client = MlflowClient()
        try:
            _versions = _client.search_model_versions(
                f"name='{registered_name}' and run_id='{run.info.run_id}'"
            )
            if _versions:
                _client.set_registered_model_alias(
                    name=registered_name,
                    alias=CHAMPION_ALIAS,
                    version=_versions[0].version,
                )
        except MlflowException as _exc:
            print(f"  Note: could not set @{CHAMPION_ALIAS} alias: {_exc}")

        val_f1 = val_metrics["val_f1"]
        print(
            f"[{model_type}] val_acc={val_metrics['val_acc']:.4f}  "
            f"val_f1={val_f1:.4f}  val_kappa={val_metrics['val_kappa']:.4f}"
        )

        return run.info.run_id, val_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a sea-ice/lead classifier and log to MLflow."
    )
    parser.add_argument("--model", required=True, choices=["cnn", "rf", "vit", "poly", "nn", "gp"])
    parser.add_argument("--data", required=True, help="Path to ml_dataset.npz")
    parser.add_argument("--output", default="models/")
    args = parser.parse_args()

    setup_mlflow_tracking()
    from src.utils.config_loader import load_config

    _cfg = load_config()
    _training = _cfg.get("training", {})  # shared: test_size, random_state
    _model_params = _cfg.get("models", {}).get(args.model, {})
    # Model-specific params override training-level defaults
    _merged = {**_training, **_model_params}
    train(args.model, args.data, args.output, **_merged)
