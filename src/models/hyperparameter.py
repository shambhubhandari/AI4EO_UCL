"""
Hyperparameter tuning with Optuna — Sea-ice and Lead Classification.

Runs N Optuna trials for a given model type, logs each trial to MLflow, and
tags the best trial's run with ``best_model = True`` so evaluate.py can
identify it for registry promotion.

Objective: **maximise val_f1** (binary F1 score for lead detection).

Usage
-----
    python src/models/hyperparameter.py --model cnn  --data data/processed/ml_dataset.npz
    python src/models/hyperparameter.py --model rf   --data data/processed/ml_dataset.npz
    python src/models/hyperparameter.py --model vit  --data data/processed/ml_dataset.npz
    python src/models/hyperparameter.py --model poly --data data/processed/ml_dataset.npz
    python src/models/hyperparameter.py --model nn   --data data/processed/ml_dataset.npz
    python src/models/hyperparameter.py --model gp \
        --data data/processed/ml_dataset.npz --n_trials 5

Or via Makefile:
    make hyperparameter MODEL=rf
"""

import argparse
import os

import mlflow
import optuna
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from src.models.train import train
from src.utils.mlflow_utils import EXPERIMENT_NAME, setup_mlflow_tracking


def run_tuning(
    model_type, data_path, n_trials=5, output_dir="models/"
):
    """
    Run Optuna hyperparameter search for one classifier type.

    The study is persisted to logs/optuna.db so interrupted runs can be resumed.

    Parameters
    ----------
    model_type : str
        One of 'cnn', 'rf', 'vit', 'poly', 'nn', 'gp'.
    data_path : str
        Path to ml_dataset.npz.
    n_trials : int
        Number of Optuna trials to run.
    output_dir : str
        Passed through to train().
    """
    setup_mlflow_tracking()
    mlflow.set_experiment(EXPERIMENT_NAME)

    def objective(trial):
        # ── Search space per model type ────────────────────────────────────────
        if model_type == "cnn":
            hyperparams = {
                "filters": trial.suggest_int("filters", 16, 64, step=16),
                "dense_units": trial.suggest_int("dense_units", 32, 128, step=32),
                "dropout": trial.suggest_float("dropout", 0.1, 0.5),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "epochs": 20,
                "batch_size": 256,
                "patience": 5,
            }
        elif model_type == "rf":
            hyperparams = {
                "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
                "max_depth": trial.suggest_categorical("max_depth", [None, 10, 20, 30]),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "class_weight": "balanced",
            }
        elif model_type == "vit":
            hyperparams = {
                "projection_dim": trial.suggest_int("projection_dim", 16, 64, step=16),
                "num_heads": trial.suggest_categorical("num_heads", [2, 4, 8]),
                "transformer_layers": trial.suggest_int("transformer_layers", 2, 8),
                "dropout": trial.suggest_float("dropout", 0.05, 0.3),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "epochs": 20,
                "batch_size": 256,
                "patience": 5,
                "patch_size": 1,
                "mlp_units": [256, 128],
            }
        elif model_type == "poly":
            hyperparams = {
                "degree": trial.suggest_int("degree", 1, 2),
                "C": trial.suggest_float("C", 0.01, 10.0, log=True),
            }
        elif model_type == "nn":
            hyperparams = {
                "hidden_units": trial.suggest_int("hidden_units", 64, 512, step=64),
                "dropout_rate": trial.suggest_float("dropout_rate", 0.1, 0.5),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                "epochs": 50,
                "batch_size": 256,
                "patience": 5,
            }
        elif model_type == "gp":
            hyperparams = {
                "n_restarts": trial.suggest_categorical("n_restarts", [1, 3, 5]),
            }
        else:
            raise ValueError(f"Unknown model type: {model_type!r}")

        run_id, val_f1 = train(model_type, data_path, output_dir, **hyperparams)
        trial.set_user_attr("run_id", run_id)
        return val_f1  # Optuna maximises this

    # Persist study for resume capability
    project_dir = os.environ.get(
        "PROJECT_DIR",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")),
    )
    os.makedirs(os.path.join(project_dir, "logs"), exist_ok=True)
    storage = f"sqlite:///{project_dir}/logs/optuna.db"

    study = optuna.create_study(
        study_name=f"{model_type}_study",
        storage=storage,
        load_if_exists=True,
        direction="maximize",
    )
    study.optimize(objective, n_trials=n_trials, catch=(MemoryError,))

    # Tag the best trial's MLflow run so evaluate.py can find it
    best_run_id = study.best_trial.user_attrs.get("run_id")
    if best_run_id:
        print(f"Best run: {best_run_id}  |  val_F1: {study.best_trial.value:.4f}")
        try:
            MlflowClient().set_tag(best_run_id, "best_model", "True")
        except MlflowException as exc:
            print(f"Warning: could not tag best run {best_run_id}: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter tuning for sea-ice/lead classifiers."
    )
    parser.add_argument("--model", required=True, choices=["cnn", "rf", "vit", "poly", "nn", "gp"])
    parser.add_argument("--data", required=True, help="Path to ml_dataset.npz")
    parser.add_argument("--n_trials", type=int, default=5)
    args = parser.parse_args()

    run_tuning(args.model, args.data, n_trials=args.n_trials)
