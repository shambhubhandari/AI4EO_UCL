"""
Model evaluation, registry promotion, and champion export — Sea-ice and Lead Classification.

Two actions, one entry point:

  promote  (default)  Query all MLflow runs, select highest val_f1, register as
                       @champion in the MLflow Model Registry.

  export              Pull every @champion model from the registry and write
                       portable artefacts to models/<type>/:
                         sklearn  (rf / poly / gp) → model.pkl   (joblib)
                         Keras    (cnn / nn / vit) → model.keras (SavedModel)
                       Also writes models/champion_info.json.

Usage
-----
    python src/models/evaluate.py                        # promote champion
    python src/models/evaluate.py export                 # export all models
    python src/models/evaluate.py export --model rf      # export one model
    python src/models/evaluate.py export --output models/
"""

import argparse
import json
import logging
import os
from datetime import datetime, timezone

import mlflow
import mlflow.keras
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from src.utils.mlflow_utils import (CHAMPION_ALIAS, EXPERIMENT_NAME,
                                    MODEL_PREFIX, REGISTRY_NAME,
                                    setup_mlflow_tracking)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)8s | %(message)s")
logger = logging.getLogger(__name__)

MODEL_TYPES = ["rf", "poly", "gp", "cnn", "nn", "vit"]
SKLEARN_TYPES = {"rf", "poly", "gp"}
MODELS_DIR = "models"


# ---------------------------------------------------------------------------
# Promote
# ---------------------------------------------------------------------------


def promote():
    """Select the best run across all model types and register it as @champion."""
    client = MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if not experiment:
        print(f"Experiment '{EXPERIMENT_NAME}' not found.  Run training first.")
        return

    print("Querying MLflow runs to compare all 6 classifier models ...")

    # Prefer runs explicitly tagged as best by Optuna (highest val_f1)
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.best_model = 'True'",
        order_by=["metrics.val_f1 DESC"],
    )
    if not runs:
        print("No 'best_model' tagged runs found.  Falling back to all runs.")
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.val_f1 DESC"],
        )

    valid_runs = [
        r for r in runs if r.info.artifact_uri and r.data.metrics.get("val_f1") is not None
    ]
    if not valid_runs:
        print("No valid runs with val_f1 metric found.")
        return

    best_run = valid_runs[0]
    best_model_type = best_run.data.tags.get("model_type", "unknown")
    best_f1 = best_run.data.metrics["val_f1"]
    best_acc = best_run.data.metrics.get("val_acc", float("nan"))
    best_kappa = best_run.data.metrics.get("val_kappa", float("nan"))

    print(f"Best model : {best_model_type}")
    print(f"  val_f1   = {best_f1:.4f}")
    print(f"  val_acc  = {best_acc:.4f}")
    print(f"  val_kappa= {best_kappa:.4f}")
    print(f"  run_id   = {best_run.info.run_id}")

    # Ensure the canonical registered model exists (idempotent)
    try:
        client.create_registered_model(REGISTRY_NAME)
        print(f"Created registered model '{REGISTRY_NAME}'.")
    except MlflowException as exc:
        if "already exists" in str(exc).lower() or exc.error_code == "RESOURCE_ALREADY_EXISTS":
            pass  # expected on every run after the first
        else:
            raise

    # Resolve model source from the per-model-type registry entry
    per_model_name = f"{MODEL_PREFIX}_{best_model_type}"
    model_source = f"{best_run.info.artifact_uri}/model"  # fallback
    try:
        run_versions = client.search_model_versions(
            f"name='{per_model_name}' and run_id='{best_run.info.run_id}'"
        )
        if run_versions:
            model_source = run_versions[0].source
            print(f"Resolved model source: {model_source}")
        else:
            print("No registered version found for this run; using legacy artifact path.")
    except MlflowException as exc:
        print(f"Could not look up per-model version (using legacy path): {exc}")

    model_version = client.create_model_version(
        name=REGISTRY_NAME,
        source=model_source,
        run_id=best_run.info.run_id,
    )
    print(f"Registered version {model_version.version} under '{REGISTRY_NAME}'")

    client.set_registered_model_alias(
        name=REGISTRY_NAME,
        alias=CHAMPION_ALIAS,
        version=model_version.version,
    )
    print(f"SUCCESS: {best_model_type} v{model_version.version} " f"promoted to @{CHAMPION_ALIAS}.")


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _champion_run_info(client, model_name):
    """Return metadata for the @champion version of a registered model, or None."""
    try:
        mv = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
        run = client.get_run(mv.run_id)
        return {
            "run_id": mv.run_id,
            "version": mv.version,
            "mlflow_uri": f"models:/{model_name}@{CHAMPION_ALIAS}",
            "params": run.data.params,
            "metrics": run.data.metrics,
            "tags": {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
            "start_time": datetime.fromtimestamp(
                run.info.start_time / 1000, tz=timezone.utc
            ).isoformat(),
        }
    except MlflowException as exc:
        logger.warning(f"[{model_name}] No @champion alias found: {exc}")
        return None


def _export_sklearn(model_name, out_dir):
    import joblib

    uri = f"models:/{model_name}@{CHAMPION_ALIAS}"
    try:
        clf = mlflow.sklearn.load_model(uri)
    except (MlflowException, OSError) as exc:
        logger.error(f"Failed to load sklearn model '{model_name}': {exc}")
        return False
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "model.pkl")
    joblib.dump(clf, path)
    logger.info(f"Exported {path}  ({os.path.getsize(path) / 1024:.1f} KB)")
    return True


def _export_keras(model_name, out_dir):
    uri = f"models:/{model_name}@{CHAMPION_ALIAS}"
    try:
        km = mlflow.keras.load_model(uri)
    except (MlflowException, OSError) as exc:
        logger.error(f"Failed to load Keras model '{model_name}': {exc}")
        return False
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "model.keras")
    km.save(path)
    logger.info(f"Exported {path}  ({os.path.getsize(path) / (1024 * 1024):.1f} MB)")
    return True


def export(model_types=None, output_dir=MODELS_DIR):
    """
    Export @champion models from the MLflow registry to output_dir as portable files.

    Parameters
    ----------
    model_types : list[str] | None
        Subset of MODEL_TYPES to export. None = all six.
    output_dir : str
        Root directory for artefacts (default: models/).
    """
    if model_types is None:
        model_types = MODEL_TYPES

    client = MlflowClient()
    info_path = os.path.join(output_dir, "champion_info.json")

    # Merge with any existing info so partial exports don't overwrite other entries
    existing = {}
    if os.path.exists(info_path):
        with open(info_path) as f:
            existing = json.load(f)

    champion_info = dict(existing)
    champion_info["exported_at"] = datetime.now(tz=timezone.utc).isoformat()

    for model_type in model_types:
        model_name = f"{MODEL_PREFIX}_{model_type}"
        out_dir = os.path.join(output_dir, model_type)
        logger.info(f"[{model_type}] Exporting '{model_name}@{CHAMPION_ALIAS}' ...")

        run_info = _champion_run_info(client, model_name)
        if run_info is None:
            logger.warning(f"[{model_type}] Skipped — no champion registered.")
            champion_info[model_type] = {"status": "not_registered"}
            continue

        if model_type in SKLEARN_TYPES:
            ok = _export_sklearn(model_name, out_dir)
            artefact = os.path.join(model_type, "model.pkl")
        else:
            ok = _export_keras(model_name, out_dir)
            artefact = os.path.join(model_type, "model.keras")

        champion_info[model_type] = {
            "status": "exported" if ok else "export_failed",
            "file": artefact,
            **run_info,
        }

    os.makedirs(output_dir, exist_ok=True)
    with open(info_path, "w") as f:
        json.dump(champion_info, f, indent=2, default=str)
    logger.info(f"Champion info written to {info_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate runs and manage champion models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="action")

    # Default action: promote
    sub.add_parser("promote", help="Select best run and register as @champion (default).")

    # Export action
    exp = sub.add_parser("export", help="Export @champion models to models/ as portable files.")
    exp.add_argument(
        "--model",
        choices=MODEL_TYPES,
        default=None,
        help="Export a single model type (default: all six).",
    )
    exp.add_argument(
        "--output",
        default=MODELS_DIR,
        help=f"Root output directory (default: {MODELS_DIR})",
    )

    args = parser.parse_args()
    setup_mlflow_tracking()

    if args.action == "export":
        export(
            model_types=[args.model] if args.model else None,
            output_dir=args.output,
        )
    else:
        promote()
