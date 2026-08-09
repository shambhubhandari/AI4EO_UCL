"""
Batch inference — Sea-ice and Lead Classification.

Loads the champion model from the MLflow Model Registry and runs
predictions on a dataset.  Predictions are saved as an .npz file and
also logged as an MLflow artifact.

Output keys
-----------
    y_pred  int8    (N,)     — class labels: 0=sea_ice, 1=lead
    y_prob  float32 (N, 2)   — softmax probabilities [p_ice, p_lead]
                               (only written when the model supports predict_proba)

Usage
-----
    python src/models/predict.py \\
        --model cnn \\
        --data  data/processed/ml_dataset.npz \\
        --output data/predictions/cnn_preds.npz
"""

import argparse
import os

import mlflow
import numpy as np
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from src.utils.mlflow_utils import (CHAMPION_ALIAS, EXPERIMENT_NAME,
                                    MODEL_PREFIX, setup_mlflow_tracking)


def predict(model_type, data_path, output_path):
    """
    Run batch classification for one model type.

    Parameters
    ----------
    model_type : str
        One of 'cnn', 'rf', 'vit', 'poly', 'nn', 'gp'.
    data_path : str
        Path to the dataset .npz file (must contain key 'X').
    output_path : str
        Destination .npz file for predictions (keys 'y_pred' and 'y_prob').
    """
    data = np.load(data_path)
    X_new = data["X"] if "X" in data else data["features"]
    X_new = X_new.astype(np.float32)  # (N, 3, 3, 21)

    model_name = f"{MODEL_PREFIX}_{model_type}"
    champion_uri = f"models:/{model_name}@{CHAMPION_ALIAS}"
    y_prob = None

    def _fallback_uri(name):
        """Return URI for latest registered version when @champion is absent."""
        versions = MlflowClient().get_registered_model(name).latest_versions
        if not versions:
            raise RuntimeError(f"No registered versions found for '{name}'")
        return f"models:/{name}/{versions[-1].version}"

    if model_type in {"cnn", "vit", "nn"}:
        # Keras / TF models — use keras flavor to avoid pyfunc progress-bar noise
        import mlflow.keras as _mk

        try:
            _km = _mk.load_model(champion_uri)
        except (MlflowException, OSError):
            _fb = _fallback_uri(model_name)
            print(f"@champion not found; using {_fb}")
            _km = _mk.load_model(_fb)

        # nn was trained on (N,189) flat input; cnn/vit need (N,3,3,21)
        X_infer = X_new.reshape(len(X_new), -1) if model_type == "nn" else X_new
        _raw = _km.predict(X_infer, verbose=0)
        y_prob = _raw.astype(np.float32)
        y_pred = _raw.argmax(axis=1).astype(np.int8)

    elif model_type in {"rf", "poly", "gp"}:
        # scikit-learn models — all need flat (N,189) input
        import mlflow.sklearn as _ms

        try:
            _sm = _ms.load_model(champion_uri)
        except (MlflowException, OSError):
            _fb = _fallback_uri(model_name)
            print(f"@champion not found; using {_fb}")
            _sm = _ms.load_model(_fb)

        X_infer = X_new.reshape(len(X_new), -1)
        y_pred = _sm.predict(X_infer).astype(np.int8)
        if hasattr(_sm, "predict_proba"):
            try:
                y_prob = _sm.predict_proba(X_infer).astype(np.float32)
            except Exception as _exc:
                print(f"predict_proba skipped: {_exc}")

    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    save_kwargs = {"y_pred": y_pred}
    if y_prob is not None:
        save_kwargs["y_prob"] = y_prob
    np.savez(output_path, **save_kwargs)

    n_ice = int(np.sum(y_pred == 0))
    n_lead = int(np.sum(y_pred == 1))
    print(
        f"Predictions saved: {output_path}  "
        f"({len(y_pred)} samples — sea_ice={n_ice}, lead={n_lead})"
    )

    # Log to MLflow so predictions are traceable back to a model version
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"predict_{model_type}"):
        mlflow.set_tags(
            {
                "pipeline": "airflow",
                "model_type": model_type,
                "task": "classification",
            }
        )
        mlflow.log_metric("predictions_count", len(y_pred))
        mlflow.log_metric("predictions_ice_frac", float(n_ice / max(len(y_pred), 1)))
        mlflow.log_metric("predictions_lead_frac", float(n_lead / max(len(y_pred), 1)))
        mlflow.log_artifact(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run batch classification inference.")
    parser.add_argument("--model", required=True, choices=["cnn", "rf", "vit", "poly", "nn", "gp"])
    parser.add_argument("--data", required=True, help="Path to dataset .npz")
    parser.add_argument("--output", required=True, help="Path for predictions .npz")
    args = parser.parse_args()

    setup_mlflow_tracking()
    predict(args.model, args.data, args.output)
