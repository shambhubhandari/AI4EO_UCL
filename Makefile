# =============================================================================
# Sea-ice and Lead Classification
#
# Everything runs in Docker. There is no host Python environment to create or
# activate — `make setup` builds the images and starts the stack, and every
# other target runs inside a container.
#
#   make            show this help
#   make setup      build images + start MLflow, Airflow and the API
#   make trigger    run the full pipeline via Airflow
#
# Services:  MLflow http://localhost:5000 · Airflow http://localhost:8082
#            API    http://localhost:8000/docs
# =============================================================================

DAG_ID   ?= ml_pipeline
MODEL    ?= rf
N_TRIALS ?= 2

# Run a one-off command in the training image (has TF, sklearn, ETL deps).
# --rm so containers do not accumulate; the `training` profile keeps this
# service from starting as part of `docker compose up`.
RUN := docker compose --profile training run --rm train

.DEFAULT_GOAL := help

.PHONY: help setup up down restart logs ps rebuild shell \
        notebook notebook-stop trigger dag-status pause unpause airflow-logs airflow-password \
        train train-all tune predict promote export \
        visualize diagnose eda spatial-map \
        test lint clean clean-data mlflow-reset teardown nuke

# ── Stack ────────────────────────────────────────────────────────────────────

help:  ## Show this help
	@echo "Sea-ice and Lead Classification — available targets:"
	@echo
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'
	@echo
	@echo "Variables:  MODEL=$(MODEL)  N_TRIALS=$(N_TRIALS)  DAG_ID=$(DAG_ID)"
	@echo "Example:    make train MODEL=cnn"

setup:  ## Build images and start the whole stack
	docker compose up -d --build
	@echo
	@echo "  Airflow  http://localhost:8082   (user: admin — 'make airflow-password')"
	@echo "  MLflow   http://localhost:5000"
	@echo "  API      http://localhost:8000/docs"

up:  ## Start the stack (no rebuild)
	docker compose up -d

down:  ## Stop the stack
	docker compose down

restart:  ## Restart the stack
	docker compose restart

rebuild:  ## Rebuild images from scratch (no cache)
	docker compose build --no-cache

ps:  ## Show service status
	docker compose ps

logs:  ## Tail logs from all services
	docker compose logs -f

shell:  ## Open a shell in the training container
	$(RUN) bash

notebook:  ## Start JupyterLab on http://localhost:8888 (same env as the pipeline)
	docker compose --profile notebook up -d notebook
	@echo
	@echo "  JupyterLab  http://localhost:8888   (no token needed)"
	@echo "  Notebooks are under  notebooks/  — edits save straight to your repo."
	@echo "  Stop with:  make notebook-stop"

notebook-stop:  ## Stop JupyterLab
	docker compose --profile notebook stop notebook

# ── Pipeline (Airflow owns the full run) ─────────────────────────────────────

trigger:  ## Trigger the pipeline DAG
	docker compose exec airflow airflow dags trigger $(DAG_ID)

dag-status:  ## Show recent DAG runs
	docker compose exec airflow airflow dags list-runs -d $(DAG_ID)

pause:  ## Pause the DAG (stop auto-scheduling)
	docker compose exec airflow airflow dags pause $(DAG_ID)

unpause:  ## Unpause the DAG
	docker compose exec airflow airflow dags unpause $(DAG_ID)

airflow-logs:  ## Tail the Airflow scheduler log
	docker compose logs -f airflow

airflow-password:  ## Print the generated Airflow admin password
	@echo "user: admin"
	@printf "pass: " && cat airflow/standalone_admin_password.txt 2>/dev/null \
		|| echo "(not generated yet — is the airflow service running?)"

# ── Models (run individually, outside the DAG) ───────────────────────────────

train:  ## Train one model            (make train MODEL=cnn)
	$(RUN) python src/models/train.py \
		--model $(MODEL) --data data/processed/ml_dataset.npz --output models/

train-all:  ## Train all six classifiers
	for m in cnn rf vit poly nn gp; do \
		$(RUN) python src/models/train.py \
			--model $$m --data data/processed/ml_dataset.npz --output models/ || exit 1; \
	done

tune:  ## Optuna search for one model (make tune MODEL=rf N_TRIALS=10)
	$(RUN) python src/models/hyperparameter.py \
		--model $(MODEL) --data data/processed/ml_dataset.npz --n_trials $(N_TRIALS)

predict:  ## Batch inference for all six models
	for m in cnn rf vit poly nn gp; do \
		$(RUN) python src/models/predict.py \
			--model $$m --data data/processed/ml_dataset.npz \
			--output data/predictions/$${m}_preds.npz || exit 1; \
	done

promote:  ## Promote the best run to @champion in the registry
	$(RUN) python src/models/evaluate.py promote

export:  ## Export champion models to models/ as portable files
	$(RUN) python src/models/evaluate.py export --output models/

# ── Reports ──────────────────────────────────────────────────────────────────

visualize:  ## Confusion matrices + class distribution
	$(RUN) python src/visualization/visualize.py \
		--data data/processed/ml_dataset.npz --models_dir models/ \
		--reports_dir reports/ --predictions_dir data/predictions

diagnose:  ## Training diagnostics (needs `make predict` first)
	$(RUN) python src/visualization/diagnostics.py \
		--data data/processed/ml_dataset.npz --preds_dir data/predictions \
		--models_dir models/ --output_dir reports/figures/diagnostics \
		--eval_dir reports/metrics

eda:  ## Exploratory data analysis  (make eda SECTION=analyze)
	$(RUN) python src/visualization/eda.py $(SECTION)

spatial-map:  ## Actual-vs-predicted map (SKIP=gp by default; SKIP="" for all)
	$(RUN) python src/visualization/spatial_map.py $(if $(SKIP),--skip $(SKIP),--skip)

# ── Development ──────────────────────────────────────────────────────────────

test:  ## Run the fast test suite
	$(RUN) pytest tests/ -v -m "not slow and not integration"

lint:  ## Lint src/ with flake8
	# Rules live in setup.cfg, which is copied into the image — so this and CI
	# apply identical settings with no duplicated flags.
	$(RUN) flake8 src

# ── Cleaning ─────────────────────────────────────────────────────────────────

clean:  ## Remove generated reports, predictions and caches (keeps data + mlruns)
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf reports/figures/* reports/metrics/* data/predictions/*
	@echo "Cleaned reports and predictions. Data, models and mlruns kept."

clean-data:  ## DESTRUCTIVE: also delete raw/interim/processed data and models
	@echo "This deletes data/raw, data/interim, data/processed and models/."
	@echo "The raw .SEN3 scene is a multi-GB download. Ctrl-C now to abort."
	@sleep 5
	rm -rf data/raw/* data/interim/* data/processed/* models/*
	@touch data/raw/.gitkeep data/interim/.gitkeep data/processed/.gitkeep

mlflow-reset:  ## DESTRUCTIVE: wipe all MLflow runs and registered models
	@echo "This deletes mlruns/ — every run and registered model. Ctrl-C to abort."
	@sleep 5
	docker compose stop mlflow
	rm -rf mlruns/mlruns.db mlruns/artifacts
	docker compose start mlflow

# ── Teardown ─────────────────────────────────────────────────────────────────

teardown:  ## Remove containers, images and build cache (keeps data/ and mlruns/)
	@echo "Removing this project's containers, images and build cache..."
	-docker compose --profile training --profile notebook down --remove-orphans
	-docker rmi -f sic-train:latest sic-serve:latest 2>/dev/null
	-docker image prune -f
	-docker builder prune -af
	@echo
	@echo "Gone: containers, images, build cache."
	@echo "Kept: data/, mlruns/, models/, reports/  — run 'make setup' to rebuild."

nuke: teardown  ## DESTRUCTIVE: teardown + delete all generated data, models and run history
	@echo
	@echo "About to delete ALL generated state:"
	@echo "  data/interim  data/processed  data/predictions"
	@echo "  models/  mlruns/  reports/figures  reports/metrics  logs/"
	@echo "  airflow/airflow.db  airflow/logs"
	@echo
	@echo "KEPT: data/raw (multi-GB download) and data/external/masks (your IRIS labels)."
	@echo "Use 'make clean-data' as well if you also want data/raw gone."
	@echo
	@echo "Ctrl-C within 8 seconds to abort."
	@sleep 8
	rm -rf data/interim/* data/processed/* data/predictions/* 2>/dev/null || true
	rm -rf models/* mlruns/* reports/figures/* reports/metrics/* logs/* 2>/dev/null || true
	rm -rf airflow/airflow.db airflow/logs/* airflow/standalone_admin_password.txt 2>/dev/null || true
	@touch data/interim/.gitkeep data/processed/.gitkeep models/.gitkeep
	@echo
	@echo "Zero state reached. Rebuild with: make setup"
