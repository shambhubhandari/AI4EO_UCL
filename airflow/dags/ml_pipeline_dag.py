"""
Sea-ice and Lead Classification pipeline DAG — airflow/dags/ml_pipeline_dag.py

Stages
------
1. ingest_data          Download Sentinel-3 OL_1_EFR scenes from CDSE
2. transform_raw        .SEN3 → TOA BRF chunks (interim)
3. create_features      Chunks + IRIS mask → (N,3,3,21) patches (processed)
4. validate_features    Schema + class-balance checks on ml_dataset.npz
5. train_{cnn,rf,vit,poly,nn,gp}   (6 parallel Optuna searches)
6. evaluate_models      Select best classifier (highest val_f1) → MLflow registry
7. predict_{cnn,rf,vit,poly,nn,gp} (6 parallel batch predictions)
8. visualize            Confusion matrices + class-distribution plots
9. run_eda              Exploratory data analysis scripts

All paths are driven by the PROJECT_DIR environment variable.
"""

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator, task

# ── Project root ──────────────────────────────────────────────────────────────
BASE_DIR = os.getenv(
    "PROJECT_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"))
except ImportError:
    pass

from src.utils.config_loader import load_config

config = load_config(os.path.join(BASE_DIR, "configs"))

# ── Config helpers ────────────────────────────────────────────────────────────
start_date_cfg = config.get("query", {}).get("start_date", "")
end_date_cfg = config.get("query", {}).get("end_date", "")

mlflow_uri = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"file://{BASE_DIR}/mlruns",  # matches setup_mlflow_tracking() default
)

CONDA_ENV = os.environ.get("CONDA_DEFAULT_ENV", "base")
PYTHON = os.environ.get("PROJECT_PYTHON", sys.executable)

# ── Directory constants ───────────────────────────────────────────────────────
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
INTERIM_DIR = os.path.join(BASE_DIR, "data", "interim")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PREDICTIONS_DIR = os.path.join(BASE_DIR, "data", "predictions")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

ML_DATASET = os.path.join(PROCESSED_DIR, "ml_dataset.npz")

# ── Script paths ──────────────────────────────────────────────────────────────
INGEST_SCRIPT = os.path.join(BASE_DIR, "src", "data", "extract.py")
TRANSFORM_SCRIPT = os.path.join(BASE_DIR, "src", "data", "transform.py")
LOAD_SCRIPT = os.path.join(BASE_DIR, "src", "data", "load.py")
TRAIN_SCRIPT = os.path.join(BASE_DIR, "src", "models", "train.py")
PREDICT_SCRIPT = os.path.join(BASE_DIR, "src", "models", "predict.py")
EVALUATE_SCRIPT = os.path.join(BASE_DIR, "src", "models", "evaluate.py")
HYPERPARAMETER_SCRIPT = os.path.join(BASE_DIR, "src", "models", "hyperparameter.py")
VISUALIZE_SCRIPT = os.path.join(BASE_DIR, "src", "visualization", "visualize.py")

DAG_ID = os.environ.get("AIRFLOW_DAG_ID", "ml_pipeline")

default_args = {
    "owner": "ml_pipeline",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# ============================================================================
# DAG definition
# ============================================================================
with DAG(
    DAG_ID,
    default_args=default_args,
    description=(
        "Sea-ice and Lead Classification: "
        "Ingest → Transform → Train (6 classifiers) → Evaluate → Predict → Visualize"
    ),
    schedule="@weekly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["mlops", "etl", "sea-ice", "classification"],
) as dag:
    # ── Phase 1: Data Ingestion ───────────────────────────────────────────────
    @task(task_id="ingest_data")
    def ingest_data_task(**context):
        """Download raw data, or skip if a .SEN3 scene already exists on disk."""
        import glob
        import subprocess

        existing = [
            os.path.join(RAW_DIR, f)
            for f in (os.listdir(RAW_DIR) if os.path.isdir(RAW_DIR) else [])
            if f.endswith(".SEN3") and os.path.isdir(os.path.join(RAW_DIR, f))
        ]
        if existing:
            print(f"Raw data already present ({existing[0]}), skipping download.")
            return

        from airflow.hooks.base import BaseHook

        try:
            conn = BaseHook.get_connection("data_api")
            uname = conn.login
            pwd = conn.password
            print("Retrieved credentials from Airflow Connection 'data_api'.")
        except Exception:
            uname = os.environ.get("DATA_API_USERNAME", "")
            pwd = os.environ.get("DATA_API_PASSWORD", "")
            if not uname or not pwd:
                raise RuntimeError(
                    "No raw .SEN3 data found and no credentials available.\n"
                    "Either place a .SEN3 scene in data/raw/ or provide credentials via:\n"
                    "  Airflow Connection 'data_api'  OR  env vars DATA_API_USERNAME / DATA_API_PASSWORD"
                )
            print("Using credentials from environment variables.")

        env = os.environ.copy()
        env["DATA_API_USERNAME"] = uname
        env["DATA_API_PASSWORD"] = pwd
        env["PYTHONPATH"] = BASE_DIR

        cmd = [PYTHON, INGEST_SCRIPT, "--output_dir", RAW_DIR,
               "--start_date", start_date_cfg, "--end_date", end_date_cfg]
        result = subprocess.run(cmd, env=env, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Ingestion failed (exit code {result.returncode})")

    ingest = ingest_data_task()

    # ── Phase 2a: Transform .SEN3 → Interim chunks ───────────────────────────
    transform_raw = BashOperator(
        task_id="transform_raw",
        bash_command=f"""
cd {BASE_DIR}
export PYTHONPATH={BASE_DIR}
if [ -f {INTERIM_DIR}/interim_data.npz ]; then
    echo "Interim data already exists, skipping transform."
    exit 0
fi
INPUT=$(find {RAW_DIR} -maxdepth 1 -type d -name "*.SEN3" | head -n 1)
if [ -z "$INPUT" ]; then
    echo "ERROR: No .SEN3 directory found in {RAW_DIR}"
    exit 1
fi
echo "Processing: $INPUT"
{PYTHON} {TRANSFORM_SCRIPT} process-raw --input "$INPUT" --output_dir {INTERIM_DIR}
""",
    )

    # ── Phase 2b: Feature Engineering (chunks + mask → patches) ──────────────
    create_features = BashOperator(
        task_id="create_features",
        bash_command=(
            f"if [ -f {ML_DATASET} ]; then "
            f"echo 'ml_dataset.npz already exists, skipping.'; exit 0; fi && "
            f"cd {BASE_DIR} && export PYTHONPATH={BASE_DIR} && "
            f"{PYTHON} {LOAD_SCRIPT} "
            f"--input {INTERIM_DIR}/interim_data.npz "
            f"--output {ML_DATASET}"
        ),
    )

    # ── Phase 2c: Data Validation ─────────────────────────────────────────────
    validate_features = BashOperator(
        task_id="validate_features",
        bash_command=f"""
{PYTHON} - <<'PYEOF'
import numpy as np, sys
data = np.load('{ML_DATASET}')
X, y = data['X'], data['y']
errors = []
if X.ndim != 4:
    errors.append(f"Expected 4D X (N,3,3,21), got shape {{X.shape}}")
if y.ndim != 1:
    errors.append(f"Expected 1D y, got shape {{y.shape}}")
if len(X) != len(y):
    errors.append(f"X/y length mismatch: {{len(X)}} vs {{len(y)}}")
if not np.isfinite(X).all():
    errors.append("X contains NaN or Inf")
if set(y.tolist()) - {{0, 1}}:
    errors.append(f"y must be binary (0/1), found values: {{set(y.tolist())}}")
if len(X) < 10:
    errors.append(f"Dataset too small: only {{len(X)}} samples")
n_ice  = int(np.sum(y == 0))
n_lead = int(np.sum(y == 1))
imbal  = max(n_ice, n_lead) / max(min(n_ice, n_lead), 1)
if imbal > 10:
    errors.append(f"Severe class imbalance: ice={{n_ice}}, lead={{n_lead}}")
if errors:
    print("Validation FAILED:")
    for e in errors: print(f"  - {{e}}")
    sys.exit(1)
print(f"Validation PASSED: {{len(X)}} patches, X={{X.shape}}, "
      f"ice={{n_ice}}, lead={{n_lead}}")
PYEOF
""",
    )

    # ── Phase 3: Training (6 classifiers in parallel) ────────────────────────
    mlflow_env = (
        f"export MLFLOW_TRACKING_URI={mlflow_uri} PYTHONPATH={BASE_DIR} "
        f"CUDA_VISIBLE_DEVICES=0"
    )

    # Optuna trials per model. This is the pipeline's biggest cost multiplier:
    # total work = 6 models x N_TRIALS x epochs. hyperparameter.py defaults to 5,
    # which is slow on a laptop CPU. Override without editing the DAG:
    #   docker compose exec -e OPTUNA_N_TRIALS=10 airflow ...
    # or set it in the airflow service's environment in docker-compose.yml.
    N_TRIALS = os.environ.get("OPTUNA_N_TRIALS", "2")

    train_cnn = BashOperator(
        task_id="train_cnn",
        bash_command=f"{mlflow_env} && {PYTHON} {HYPERPARAMETER_SCRIPT} --model cnn  --data {ML_DATASET} --n_trials {N_TRIALS}",
    )
    train_rf = BashOperator(
        task_id="train_rf",
        bash_command=f"{mlflow_env} && {PYTHON} {HYPERPARAMETER_SCRIPT} --model rf   --data {ML_DATASET} --n_trials {N_TRIALS}",
    )
    train_vit = BashOperator(
        task_id="train_vit",
        bash_command=f"{mlflow_env} && {PYTHON} {HYPERPARAMETER_SCRIPT} --model vit  --data {ML_DATASET} --n_trials {N_TRIALS}",
    )
    train_poly = BashOperator(
        task_id="train_poly",
        bash_command=f"{mlflow_env} && {PYTHON} {HYPERPARAMETER_SCRIPT} --model poly --data {ML_DATASET} --n_trials {N_TRIALS}",
    )
    train_nn = BashOperator(
        task_id="train_nn",
        bash_command=f"{mlflow_env} && {PYTHON} {HYPERPARAMETER_SCRIPT} --model nn   --data {ML_DATASET} --n_trials {N_TRIALS}",
    )
    train_gp = BashOperator(
        task_id="train_gp",
        bash_command=f"{mlflow_env} && {PYTHON} {HYPERPARAMETER_SCRIPT} --model gp   --data {ML_DATASET} --n_trials {N_TRIALS}",
    )

    all_train = [train_cnn, train_rf, train_vit, train_poly, train_nn, train_gp]

    # ── Phase 4: Evaluation & Registry Promotion ──────────────────────────────
    evaluate_models = BashOperator(
        task_id="evaluate_models",
        bash_command=f"{mlflow_env} && {PYTHON} {EVALUATE_SCRIPT}",
    )

    # ── Phase 5: Batch Inference (6 models in parallel) ──────────────────────
    def _predict_cmd(model_name):
        out = f"{PREDICTIONS_DIR}/{model_name}_preds.npz"
        return (
            f"if [ -f {out} ]; then echo '{model_name} predictions already exist, skipping.'; exit 0; fi && "
            f"{mlflow_env} && mkdir -p {PREDICTIONS_DIR} && "
            f"{PYTHON} {PREDICT_SCRIPT} --model {model_name} "
            f"--data {ML_DATASET} --output {out}"
        )

    predict_cnn = BashOperator(task_id="predict_cnn", bash_command=_predict_cmd("cnn"))
    predict_rf = BashOperator(task_id="predict_rf", bash_command=_predict_cmd("rf"))
    predict_vit = BashOperator(task_id="predict_vit", bash_command=_predict_cmd("vit"))
    predict_poly = BashOperator(task_id="predict_poly", bash_command=_predict_cmd("poly"))
    predict_nn = BashOperator(task_id="predict_nn", bash_command=_predict_cmd("nn"))
    predict_gp = BashOperator(task_id="predict_gp", bash_command=_predict_cmd("gp"))

    all_predict = [
        predict_cnn,
        predict_rf,
        predict_vit,
        predict_poly,
        predict_nn,
        predict_gp,
    ]

    # ── Phase 6: Visualisation ────────────────────────────────────────────────
    visualize = BashOperator(
        task_id="visualize",
        bash_command=(
            f"export PYTHONPATH={BASE_DIR} && "
            f"{PYTHON} {VISUALIZE_SCRIPT} "
            f"--data {ML_DATASET} "
            f"--models_dir {MODELS_DIR} "
            f"--reports_dir {REPORTS_DIR} "
            f"--predictions_dir {PREDICTIONS_DIR}"
        ),
    )

    # ── Phase 7: EDA ─────────────────────────────────────────────────────────
    EDA_SCRIPT = os.path.join(BASE_DIR, "src", "visualization", "eda.py")
    run_eda = BashOperator(
        task_id="run_eda",
        bash_command=(
            f"export PYTHONPATH={BASE_DIR} && "
            f"mkdir -p {REPORTS_DIR}/figures/eda && "
            f"{PYTHON} {EDA_SCRIPT}"
        ),
    )

    # ── DAG Dependencies ──────────────────────────────────────────────────────
    ingest >> transform_raw >> create_features >> validate_features

    validate_features >> all_train
    all_train >> evaluate_models
    evaluate_models >> all_predict
    all_predict >> visualize >> run_eda
