# Shortcuts for the most common tasks. Run `make help` to list them.
.DEFAULT_GOAL := help
# The project's virtual environment when it exists, so `make` works without activating it.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
MODEL ?= custom_cnn
HF_MODEL_REPO ?= yesm1f/brain-tumor-resnet18
HF_SPACE_ID ?= yesm1f/brain-tumor-mri-classifier
DAGSHUB_REPO ?= https://dagshub.com/Yassminefeki/brain-tumor-mlops

.PHONY: help install install-dev data validate test lint format train tune baseline evaluate api demo docker onnx push-model space deploy-space migrate-mlflow clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install the package and runtime dependencies
	$(PYTHON) -m pip install -e .

install-dev: ## Install dev tools, serving deps (API, Gradio) and git hooks
	$(PYTHON) -m pip install -e . -r requirements-dev.txt -r requirements-api.txt
	$(PYTHON) -m pre_commit install

data: ## Run the full DVC data pipeline (download -> validate)
	$(PYTHON) -m dvc repro

validate: ## Re-run only the data validation stage
	$(PYTHON) -m dvc repro validate

test: ## Run the unit tests
	$(PYTHON) -m pytest

lint: ## Check code style
	$(PYTHON) -m ruff check src tests api scripts space
	$(PYTHON) -m ruff format --check src tests api scripts space

format: ## Auto-format code
	$(PYTHON) -m ruff check --fix src tests api scripts space
	$(PYTHON) -m ruff format src tests api scripts space

baseline: ## Majority-class baseline on the test set
	$(PYTHON) -m brain_tumor.baseline

train: ## Train a model, e.g. `make train MODEL=resnet18`
	$(PYTHON) -m brain_tumor.train train.model=$(MODEL)

tune: ## Optuna hyperparameter search, e.g. `make tune MODEL=custom_cnn`
	$(PYTHON) -m brain_tumor.tune train.model=$(MODEL)

evaluate: ## Evaluate a checkpoint, e.g. `make evaluate CKPT=models/custom_cnn/best.pt`
	$(PYTHON) -m brain_tumor.evaluate --checkpoint $(CKPT)

api: ## Start the FastAPI inference server on :8000
	$(PYTHON) -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

demo: ## Start the Gradio demo on :7860
	$(PYTHON) -m api.gradio_app

docker: ## Build the inference Docker image
	docker build -t brain-tumor-api .

push-model: ## Version models/best.pt + model card on the Hub (needs HF_TOKEN)
	$(PYTHON) scripts/push_model_to_hub.py --repo-id $(HF_MODEL_REPO)

onnx: ## Export models/best.pt to models/model.onnx (browser demo; push-model does it too)
	$(PYTHON) -m brain_tumor.export --checkpoint models/best.pt --output models/model.onnx

space: ## Assemble the Hugging Face Space in build/space
	bash scripts/build_space.sh

deploy-space: space ## Upload build/space by hand + smoke test (CD does this; needs HF_TOKEN)
	HF_SPACE_ID=$(HF_SPACE_ID) MODEL_REPO_ID=$(HF_MODEL_REPO) $(PYTHON) scripts/deploy_space.py deploy --sha "$$(git rev-parse HEAD)"
	HF_SPACE_ID=$(HF_SPACE_ID) $(PYTHON) scripts/deploy_space.py smoke-test

migrate-mlflow: ## Copy the runs of mlflow.db to DagsHub's MLflow (needs MLFLOW_TRACKING_* )
	$(PYTHON) scripts/migrate_mlflow.py --source sqlite:///mlflow.db --target $(DAGSHUB_REPO).mlflow

clean: ## Remove caches (keeps data and models)
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
