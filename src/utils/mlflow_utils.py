"""
MLflow utilities — generic ML project template.

Constants are read from environment variables so the same code works
whether you run locally, in CI, or on an HPC cluster.

Environment variables
---------------------
MLFLOW_TRACKING_URI      Override tracking URI (default: file://<PROJECT_DIR>/mlruns)
MLFLOW_EXPERIMENT_NAME   Experiment name (default: ml_project_experiment)
MLFLOW_REGISTRY_NAME     Registered model name (default: MLModel)
MLFLOW_MODEL_PREFIX      Per-model-type prefix in the registry (default: model)
PROJECT_DIR              Project root for auto-resolving the file-based store path
"""
import os

# ---------------------------------------------------------------------------
# Constants — override via environment variables for any deployment context
# ---------------------------------------------------------------------------
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "ml_project_experiment")
MODEL_PREFIX = os.environ.get("MLFLOW_MODEL_PREFIX", "model")  # f"{MODEL_PREFIX}_{model_type}"
REGISTRY_NAME = os.environ.get("MLFLOW_REGISTRY_NAME", "MLModel")
CHAMPION_ALIAS = "champion"
PRODUCTION_STAGE = "Production"


def setup_mlflow_tracking():
    """
    Set the MLflow tracking URI to a local file-based store.

    Resolution order:
    1. MLFLOW_TRACKING_URI environment variable (if set and non-empty)
    2. file://<project_root>/mlruns  — the MLflow default location, at project root

    Keeping the store at the project root avoids the dual-store problem that
    arises when MLFLOW_TRACKING_URI is occasionally unset (MLflow silently
    writes to ./mlruns, creating a second store alongside any nested path).

    The file-based store requires no server process, is safe for concurrent
    writes from parallel training tasks, and stores artifacts inline.
    """
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not uri:
        base = os.environ.get(
            "PROJECT_DIR",
            os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")),
        )
        uri = f"file://{base}/mlruns"

    if uri.startswith("file://"):
        os.makedirs(uri[len("file://") :], exist_ok=True)

    mlflow.set_tracking_uri(uri)
    return uri


def load_champion_model(model_name):
    """
    Load the champion model from the MLflow Model Registry.

    Tries the following URIs in order until one succeeds:
      1. models:/<model_name>@champion  (alias-based, MLflow 2+)
      2. models:/<model_name>/<latest_version>
      3. models:/<model_name>/Production  (stage-based, MLflow 1.x compat)

    Parameters
    ----------
    model_name : str
        Registered model name in the MLflow Model Registry.

    Returns
    -------
    (model, uri) : tuple
        model — mlflow.pyfunc loaded model ready for .predict()
        uri   — the model URI string that was successfully loaded

    Raises
    ------
    RuntimeError
        If all candidate URIs fail to load.
    """
    import mlflow
    import mlflow.pyfunc
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    client = MlflowClient()

    candidate_uris = [f"models:/{model_name}@{CHAMPION_ALIAS}"]
    try:
        versions = client.get_registered_model(model_name).latest_versions
        if versions:
            candidate_uris.append(f"models:/{model_name}/{versions[-1].version}")
    except MlflowException as exc:
        print(f"Could not query registered versions for {model_name}: {exc}")
    candidate_uris.append(f"models:/{model_name}/{PRODUCTION_STAGE}")

    last_error = None
    for uri in candidate_uris:
        try:
            model = mlflow.pyfunc.load_model(uri)
            return model, uri
        except (MlflowException, OSError) as exc:
            last_error = exc

    raise RuntimeError(
        f"All loading attempts failed for '{model_name}'. "
        f"Last error: {last_error}. "
        "Ensure the model has been trained and registered in MLflow."
    )
