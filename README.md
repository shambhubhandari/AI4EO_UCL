# An End-to-End MLOps Framework for Mapping Sea Ice and Open-Water Leads in the Arctic

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)
[![Airflow Orchestrated](https://img.shields.io/badge/Airflow-Orchestrated-blue.svg)](https://airflow.apache.org/)
[![MLflow Tracked](https://img.shields.io/badge/MLflow-Tracked-blue.svg)](https://mlflow.org/)
[![FastAPI Served](https://img.shields.io/badge/FastAPI-Served-blue.svg)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-FF6F00.svg?logo=tensorflow)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-F7931E.svg?logo=scikit-learn)](https://scikit-learn.org/)
[![Vision Transformers (ViT)](https://img.shields.io/badge/Architecture-Vision_Transformers_(ViT)-8A2BE2.svg)](https://arxiv.org/abs/2010.11929)

Leads are narrow fractures of open water within the Arctic ice pack. They occupy a small share of the polar surface yet mediate a disproportionate fraction of the heat and moisture flux between ocean and atmosphere, which makes their distribution relevant to coupled climate models and to high-latitude navigation. This repository implements an end-to-end pipeline that discriminates sea ice from leads in Sentinel-3 OLCI imagery under a versioned, orchestrated and containerised workflow.


Following standard data engineering practice, the pipeline is organised under a medallion architecture: immutable raw scenes (Bronze), calibrated reflectance cubes (Silver), and the contract-validated training corpus (Gold).Level-1 imagery is ingested from the Copernicus Data Space Ecosystem, calibrated to top-of-atmosphere reflectance across all 21 spectral bands, and paired with expert annotations to yield a labelled, class-balanced corpus of spectral patches. Six classifier families, spanning ensemble, kernel, linear and deep architectures, are trained under identical partitions and automated hyperparameter optimisation, with each trial logged to an experiment-tracking server so that model selection rests on recorded evidence. The selected model is promoted to a versioned registry, exposed through a REST inference endpoint, and evaluated by batch prediction and diagnostic reporting.

Ingestion, feature engineering, validation, training, promotion, inference and reporting execute as a single workflow, invoked through documented Make targets.

![MLOps pipeline architecture](docs/images/workflow.png)

Note one deliberate property of the serving path: the API does **not** embed the
model. It resolves `models:/MLModel@champion` from the registry at startup, so
promoting a new champion changes what is served without rebuilding or
redeploying the image.

The Airflow DAG (`airflow/dags/ml_pipeline_dag.py`) explicitly runs this sequence:
`ingest → transform → create_features → validate_features → 6× train → evaluate → 6× predict → visualize → eda`.

| | |
|---|---|
| **Input** | Sentinel-3 OLCI Level-1 EFR, 21 spectral bands (Oa01–Oa21) |
| **Sample** | 3×3 spatial patch × 21 bands = 189 features |
| **Labels** | Hand-annotated in [IRIS](https://github.com/ESA-PhiLab/iris) — 0 = sea ice, 1 = lead |
| **Dataset** | 19,792 class-balanced patches from a Barents Sea scene (2018-03-07) |
| **Stack** | Docker · Airflow · MLflow · FastAPI · TensorFlow · scikit-learn |

---

## Quick start

Everything runs in Docker — there is no host Python environment to create.

```bash
make setup
```

That builds both images and starts the stack:

| Service | URL | Purpose |
|---|---|---|
| Airflow | http://localhost:8082 | Pipeline orchestration (`make airflow-password` for login) |
| MLflow | http://localhost:5000 | Experiment tracking + model registry |
| API | http://localhost:8000/docs | Prediction endpoints |

Then run the pipeline:

```bash
make trigger        # runs the full DAG: ingest → transform → train → evaluate → predict
make dag-status     # watch progress
```

Run `make` on its own to see every available target.

---

## Interface Previews

### Airflow Pipeline Orchestration
The full MLOps pipeline is defined as a directed acyclic graph (DAG) in Airflow. This view shows the live execution state of all tasks: ingestion, feature engineering, parallel model training, and automated champion promotion.
![Airflow DAG Execution](docs/images/image.png)

### MLflow Experiment Tracking & Model Registry
Every training trial logs hyperparameters, metrics, and serialized model artifacts to MLflow. The best performing model across all trials is automatically registered and tagged as the `@champion` for production serving.
![MLflow Registry](docs/images/image-1.png)

### FastAPI Inference Server
The champion model is exposed via a high-performance REST API built with FastAPI. It handles both raw feature vectors and full spatial `.npy` scene chunks, dynamically generating colour-coded classification maps.
![FastAPI Swagger UI](docs/images/image-2.png)

---

## Everyday commands

```bash
make setup            # build images + start the stack
make up / down        # start / stop without rebuilding
make trigger          # run the full pipeline via Airflow
make train MODEL=rf   # train one model (cnn, rf, vit, poly, nn, gp)
make train-all        # train all six
make tune MODEL=rf N_TRIALS=10   # Optuna hyperparameter search
make predict          # batch inference for all six models
make promote          # promote best run to @champion in the registry
make export           # export champions to models/ as portable files
make visualize        # confusion matrices + class distribution
make diagnose         # ROC/PR, calibration, band importance, learning curves
make eda              # exploratory analysis → reports/figures/eda/
make spatial-map      # actual-vs-predicted map over the ROI
make notebook         # JupyterLab on :8888, same environment as the pipeline
make test / lint      # fast test suite / flake8
```

---

## How the data is labelled

Labels are **hand-painted by a human**, not derived automatically.

1. A Sentinel-3 OLCI scene is converted to top-of-atmosphere BRF across all 21 bands
   and split into 5 horizontal chunks.
2. Chunk index 2 is opened in **IRIS** and a 300×200 px region is annotated:
   **white = sea ice**, **yellow = lead**. The result is `data/external/masks/mask.png`.
3. Colour is decoded to a binary mask (`src/data/transform.py`):
   ```python
   ((r > 200) & (g > 200) & (b < 100)).astype(np.int8)   # yellow → 1 (lead)
   ```
4. The chunk is **cropped — never resized** — to match the mask exactly, using
   `roi_coords` from `configs/data.yaml`:
   ```python
   roi = chunk[y1:y2, x1:x2]      # [100, 700, 300, 1000] → (300, 200, 21)
   ```
5. Every interior pixel becomes one sample: a 3×3×21 window labelled by its
   **centre pixel's** mask value.
6. The raw annotation is 83 % ice / 17 % lead, so the majority class is randomly
   undersampled → **9,896 + 9,896 = 19,792** balanced patches.

> **Two caveats worth knowing.** The decode rule is "yellow, or else" — any
> unpainted region would silently become sea ice, so never leave gaps when
> re-annotating. And all samples come from one 300×200 region of a single scene
> with heavily overlapping patches, so a random train/test split measures
> interpolation within that scene, not generalisation to new scenes.

### Re-annotating

1. Download a scene with `src/data/extract.py` (needs CDSE credentials — see `.env.example`).
2. Annotate a chunk in IRIS, export `mask.png` to `data/external/masks/`.
3. Read the viewport coordinates from IRIS's bottom-left display and update
   `processing.roi_coords` (and `mask_chunk_idx`) in `configs/data.yaml`.
4. Re-run the Transform and Load steps, then retrain.

---


---

## Models

All six share a `fit(X, y)` / `predict(X)` / `predict_proba(X)` interface
(`src/models/model.py`):

| Key | Class | Library | Input handling |
|---|---|---|---|
| `cnn` | `CNNClassifier` | Keras | 2-D CNN, takes (N,3,3,21) directly |
| `rf` | `RFClassifier` | scikit-learn | Random Forest, flattens to (N,189) |
| `vit` | `ViTClassifier` | Keras | Vision Transformer, 9 spatial tokens × 21 bands |
| `poly` | `PolynomialClassifier` | scikit-learn | PolynomialFeatures + LogisticRegression |
| `nn` | `MLPClassifier` | Keras | MLP on flattened (N,189) |
| `gp` | `GPClassifier` | scikit-learn | GPC + RBF; subsamples to 500 (O(n³)) |

`FLAT_MODELS = {rf, poly, gp, nn}` are serialised with flat (N,189) MLflow
signatures; `predict.py` and the API reshape accordingly.

### Adding a model

1. Add the class to `src/models/model.py` with `fit`/`predict`/`predict_proba`.
2. Add a branch in `src/models/train.py`.
3. Add defaults to `configs/models.yaml → models:`.
4. Add an Optuna search space in `src/models/hyperparameter.py`.

---

## Configuration

| File | Controls |
|---|---|
| `configs/data.yaml` | Scene query, chunking, `roi_coords`, `mask_chunk_idx`, patch size |
| `configs/models.yaml` | Per-model hyperparameters + shared `training:` block |
| `configs/deployment.yaml` | Paths, logging, CPU/GPU `compute:` settings |

### Running on a laptop

The defaults are tuned for CPU. The pipeline cost is
`6 models × trials × epochs × patches`, controlled by:

```yaml
# configs/models.yaml
training:
  max_samples: 4000     # stratified subsample; null = all 19,792
models:
  cnn: { epochs: 8 }    # vit: 8, nn: 15
```

```bash
OPTUNA_N_TRIALS=2       # Optuna trials per model (env var, read by the DAG)
```

For a full-quality run set `max_samples: null`, restore epochs to 20/20/50, and
raise `OPTUNA_N_TRIALS`.

---

## Development

**VS Code** — "Dev Containers: Reopen in Container" attaches to the pipeline's
own image, so the editor, notebooks and DAG all share one environment.
Configuration is in `.devcontainer/`.

**JupyterLab** — `make notebook`, then http://localhost:8888 (no token; bound to
localhost only). Notebooks in `notebooks/` save straight to the repo.

**Tests** — `make test` runs the fast suite (29 tests). Markers: `slow` for
TensorFlow model tests, `integration` for tests needing real data files.

**Credentials** — copy `.env.example` to `.env` and fill in your CDSE login.
`.env` is git-ignored.

---

## Layout

```
airflow/dags/       Pipeline DAG
configs/            data.yaml · models.yaml · deployment.yaml
docker/             Multi-stage Dockerfile (train + serve targets)
notebooks/          Exploratory notebooks (run via make notebook)
references/         Source papers and course material
src/data/           extract.py · transform.py · load.py
src/models/         model.py · train.py · hyperparameter.py · evaluate.py · predict.py
src/serving/        FastAPI app
src/visualization/  visualize.py · diagnostics.py · eda.py · spatial_map.py
src/utils/          config_loader.py · mlflow_utils.py
tests/              pytest suite
```

Generated and ignored: `data/`, `mlruns/`, `models/`, `reports/figures/`, `logs/`.

---

## Installing on a new machine

Only two things are required — everything else is built from the repo.

**1. Prerequisites**

- **Docker Engine 23+** with the Compose plugin (`docker compose version`).
  On Linux, use the native engine, not Docker Desktop: Desktop runs the daemon
  in a VM and refuses to bind-mount paths outside its File Sharing list.
  Add yourself to the `docker` group so `sudo` isn't needed.
- **git**. Nothing else — no Python, no conda.

**2. Clone and start**

```bash
git clone <repo-url> && cd Sea-ice_and_Lead_Classification
cp .env.example .env          # optional: only needed to download new scenes
make setup                    # builds both images (~8 min first time) and starts the stack
make test                     # sanity check: 29 passed
```

**3. Get the data**

The IRIS label mask is committed (`data/external/masks/mask.png`, 8 KB) — that's
the irreplaceable, hand-annotated part. The Sentinel-3 scene is **not**: it is
~1.1 GB and git-ignored. Choose one:

- *Download it* — put your CDSE credentials in `.env`, then `make trigger`. The
  DAG's `ingest_data` task fetches the scene pinned in `configs/data.yaml`, and
  skips the download if a `.SEN3` directory is already present.
- *Copy it* — drop the existing `.SEN3` directory into `data/raw/` (or copy a
  prepared `data/processed/ml_dataset.npz` straight in, skipping ETL entirely).

**4. Run**

```bash
make trigger        # full pipeline: ingest → transform → train → evaluate → predict
make dag-status     # watch it
```

After training, promote a champion so the API can serve it:

```bash
make promote
docker compose restart api
curl -s localhost:8000/health     # {"model_loaded":true}
```

> If your project lives on a secondary drive, point Docker's storage there too —
> otherwise images fill your root partition. Set `data-root` in
> `/etc/docker/daemon.json` and add a systemd drop-in with
> `RequiresMountsFor=<mount>`, so Docker refuses to start before the drive is
> mounted rather than silently recreating an empty storage directory.

---

## Returning to zero

```bash
make teardown    # remove containers, images and build cache — keeps data/ and mlruns/
make nuke        # the above + delete all generated data, models and run history
make clean-data  # also delete data/raw (the multi-GB scene download)
```

| Target | Removes | Keeps |
|---|---|---|
| `clean` | reports, predictions, `__pycache__` | everything else |
| `teardown` | containers, images, build cache | all files on disk |
| `nuke` | teardown + `mlruns/`, `models/`, processed data, Airflow DB | `data/raw`, your IRIS masks |
| `clean-data` | `data/raw`, `data/interim`, `data/processed`, `models/` | — |

`nuke` deliberately keeps `data/raw` and `data/external/masks`: the scene is a
slow re-download and the masks are hand-drawn and cannot be regenerated. After
either, `make setup` rebuilds from scratch.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Invalid Host header` from MLflow | MLflow 3 host validation — `--allowed-hosts "*"` must stay in `docker-compose.yml` |
| API reports `model_loaded: false` | No `MLModel@champion` yet — run `make promote`, then `docker compose restart api` |
| `ModuleNotFoundError: src.models` in the API | sklearn champions unpickle against `src.models`; the serve image must copy it |
| Airflow task fails immediately | Check `make airflow-logs`; task logs are under `airflow/logs/dag_id=ml_pipeline/` |
| Build is slow | Expected on first run (~8 min, ~4 GB). Rebuilds are ~1–2 min via BuildKit pip cache. |

---

## License

MIT — see [LICENSE](LICENSE).