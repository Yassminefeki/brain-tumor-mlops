# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- Documentation aligned with the current setup: real GitHub / DagsHub / Hugging Face addresses
  instead of placeholders, the `protect-main` ruleset, the public repository (Colab needs no
  token to clone), default run names, where weights and runs live, and the MLflow registry
  kept in the Colab `mlflow.db`.
- The Colab runner pushes tuned parameters to the branch `exp/tuned-params` (with a link to open
  a pull request) instead of `main`, which is protected.


### Added
- DagsHub: DVC remote `origin` = `https://dagshub.com/Yassminefeki/brain-tumor-mlops.dvc` (credentials per person in the git-ignored
  `.dvc/config.local`); `scripts/migrate_mlflow.py` (`make migrate-mlflow`) copies the MLflow
  runs of `mlflow.db` (parameters, tags, statuses, full metric histories, parent runs) to
  DagsHub's MLflow server, idempotently; 3 tests (72 in total).

### Changed
- `Makefile` uses `.venv/bin/python` when it exists and runs ruff, dvc, uvicorn and pre-commit
  through it, so `make` works without activating the environment.
- README: the repository is public (Colab needs no token to clone); DagsHub links.


### Added
- Continuous deployment to Hugging Face: the `deploy-space` workflow runs after a successful
  `CI` on `main` (or by hand), checks that the model is on the Hub, assembles the Space
  (`scripts/build_space.sh`), writes its `config.json` (model repo and revision), uploads it
  (`scripts/deploy_space.py`) and smoke-tests the served page, its config and the deployed
  `model.onnx` on one example through the page's own preprocessing.
- `space/`: **static** Space (free; Hugging Face requires PRO for Gradio and Docker Spaces, which
  made a first Gradio version fail with `402 Payment Required`). `index.html` + `app.js` run the
  model in the browser with ONNX Runtime Web and read `.mat` files with h5wasm;
  `preprocess.js` is a JavaScript copy of the preprocessing, Grad-CAM upsampling and colour map;
  three CC BY 4.0 example slices from the test set.
- `src/brain_tumor/export.py` (`make onnx`): ONNX export returning the probabilities and the
  exact Grad-CAM maps (ResNet, EfficientNet).
- `scripts/push_model_to_hub.py` (`make push-model`): versions `models/best.pt`, its ONNX export
  (`model.onnx`, `model.json`), a generated model card and a manifest (run, metrics, Git commit)
  on the Hub; `--no-onnx` to upload the checkpoint only.
- `scripts/preprocess_cli.mjs`: runs `space/preprocess.js` from Node.js (tests, smoke test).
- `tests/test_space.py`: 30 tests (69 in total), with Hugging Face mocked, including
  JavaScript = Python parity tests run with Node.js.
- README *Live demo* and *Deployment (CD)* sections with rollback steps.

### Changed
- CI lints `scripts/` and `space/` too, sets up Node.js 22 and installs `requirements-api.txt`,
  `onnx` and `onnxruntime` for the tests.
- `requirements-api.txt` pins Gradio to 6.32.0, the tested version of the local demo.
- The Gradio demo also finds its examples in `examples/`.
- `reports/comparison.csv` keeps exact values (the Markdown table stays rounded).


### Added
- Dataset built with `dvc repro` (`dvc.lock`), all 9 validation checks pass; majority-class baseline result.
- Results of the Colab T4 run of 2026-11-27 in the README and the model card: ResNet-18 is the best model (test macro-F1 0.916; 0.921 ± 0.017 over 5 folds), custom CNN 0.862 (0.883 tuned), EfficientNet-B0 0.909.
- Executed Colab notebooks kept with their outputs (`notebooks/01_eda.ipynb`, `notebooks/runs/`), EDA figures in `reports/figures/`, tuned custom CNN parameters in `configs/best_params/`.
- Colab runner section 3b restores the MLflow runs of earlier sessions from Google Drive.
- Per-class test recall for every model in the README and the model card (read from MLflow).
- `notebooks/03_results_analysis.ipynb` run on the MLflow results: `reports/comparison.{csv,md}`, accuracy-vs-size figure (CV folds as one mean ± std error bar), test-set CV summary; kept with its outputs. `docs/experiments.md` results table and strengths/weaknesses filled in.

- `docs/project_guide.md`: complete project reference (data, pipeline, models, training, results, MLOps, serving, limitations, likely questions, glossary).

### Changed
- Gradio demo shows one clickable test-set example per class (meningioma, glioma, pituitary) when the dataset is available locally.
- Dockerfile installs third-party packages in their own layer, before copying the code and README: a code or documentation change rebuilds in seconds instead of reinstalling everything.
- Served model is the ResNet-18 run with the best validation macro-F1 (`resnet18-aug`, test macro-F1 0.916) instead of the registered second run (0.888), following the project's selection rule.
- Colab runner works without DagsHub (rebuilds data with `dvc repro`, saves results to Google Drive) and clones the private repository with a `GITHUB_TOKEN` secret.
- `make install-dev` and `bootstrap.sh` also install the serving dependencies (FastAPI, Gradio).

### Fixed
- 5-fold CV figures computed from the exact MLflow values (0.921 ± 0.017 macro-F1, 0.926 ± 0.016 accuracy) instead of the 3-digit log values.
- Figshare downloads retry and resume after network errors; DVC keeps finished downloads (`persist`).
- Docker image installs `pandas`, `scikit-learn` and `tqdm`, needed by the inference code.
- `.env.example` defaults to local MLflow tracking instead of a placeholder DagsHub URL.
- Plain `pytest` can import the `api` package.
- JSON reports end with a newline, as expected by the pre-commit hook.
- `.gitignore` covers every `mlflow*.db`, not only `mlflow.db`.

## [0.1.0] - 2026-11-27

### Added
- Reproducible DVC data pipeline: download, extract, metadata, preprocess, patient-level split, validation.
- Models: custom CNN (configurable depth, BatchNorm, GAP) and pretrained ResNet-18/50, EfficientNet-B0, DenseNet-121.
- Training engine with two-stage fine-tuning, discriminative learning rates, AMP, early stopping on validation macro-F1.
- MLflow tracking (params, git commit, data version, per-epoch metrics, artifacts) and model registry support.
- Optuna hyperparameter search with median pruning and nested MLflow runs.
- Evaluation with test-time augmentation, confusion matrix and Grad-CAM.
- FastAPI inference service, Gradio demo and Docker image.
- Unit tests on synthetic data, GitHub Actions CI, pre-commit hooks.
- `scripts/bootstrap.sh` for one-command local setup.
- Documentation: architecture, data pipeline, models, training, MLOps setup, experiments, dataset and model cards.
