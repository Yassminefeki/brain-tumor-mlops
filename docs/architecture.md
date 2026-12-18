# Architecture

## 1. Global view

The project is made of three pipelines on a shared MLOps foundation, closed by
continuous deployment: a successful CI run on `main` redeploys the public demo.

```mermaid
flowchart TB
    subgraph P1["1 · Data pipeline — DVC"]
        direction LR
        A[download] --> B[extract] --> C[metadata] --> D[preprocess]
        C --> E[split]
        D --> F[validate]
        E --> F
    end
    subgraph P2["2 · Training pipeline — PyTorch + MLflow"]
        direction LR
        G[DataLoaders] --> H[build model] --> I[fit] --> J[test evaluation] --> K[registry]
        T[Optuna] -.-> I
    end
    subgraph P3["3 · Serving and deployment"]
        direction LR
        L[FastAPI + Docker] --- M[Gradio demo, local]
        H1[(HF Hub model repo<br/>best.pt · model.onnx · card)] --> S[Static HF Space<br/>in-browser demo]
    end
    F --> G
    K --> L
    J -- "make push-model" --> H1
    O -- "success on main → deploy-space" --> S
    subgraph FOUND["Foundation"]
        direction LR
        N[Git + GitHub] --- O[GitHub Actions CI] --- Q[DagsHub: DVC remote + MLflow server] --- R[params.yaml]
    end
```

| Layer | Responsibility | Main modules |
|---|---|---|
| Data pipeline | Turn the Figshare archives into validated, versioned, model-ready arrays | `brain_tumor.data.*`, `dvc.yaml` |
| Training | Train, select by validation macro-F1, evaluate once on test, log everything | `train.py`, `training/engine.py`, `evaluate.py`, `tune.py` |
| Serving | Expose the promoted model | `inference.py`, `api/` |
| Deployment (CD) | Version the model (and its ONNX export) on the Hub; rebuild and smoke-test the static Space after CI | `export.py`, `scripts/push_model_to_hub.py`, `scripts/build_space.sh`, `scripts/deploy_space.py`, `space/`, `deploy-space.yml` |
| Foundation | Versioning, configuration, automation | Git, DVC, MLflow, CI, `params.yaml` |

## 2. Where things live

| Item | Laptop | GitHub | DagsHub | Colab | Hugging Face |
|---|---|---|---|---|---|
| Source code, `params.yaml`, `dvc.yaml`, `dvc.lock` | ✔ working copy | ✔ reference | ✔ mirror | cloned per session | the page only (`space/`: HTML + JavaScript) |
| Data (`data/`) | ✔ DVC cache | ✘ | ✔ DVC storage | `dvc pull` per session | 3 example slices in the Space |
| Experiments, metrics, checkpoints | via browser | ✘ | ✔ MLflow server | logs to MLflow | ✘ |
| Served model (`models/best.pt`) | ✔ | ✘ (too large, not versioned in Git) | ✘ | produced here | ✔ **model repo, versioned** (`best.pt` + `model.onnx`, one Hub commit per upload) |
| Tuned hyperparameters (`configs/best_params/`) | ✔ | ✔ | ✔ mirror | pushed to a branch with a token, merged by PR | ✘ |
| Secrets | `.env`, `.dvc/config.local` (ignored) | Actions secret `HF_TOKEN` | token issuer | Colab secrets | token issuer |

Colab is **stateless**: nothing important is stored there. Code comes from GitHub; with the
DagsHub secrets, data comes from DagsHub (DVC) and runs go to DagsHub (MLflow); without them,
the data is rebuilt from Figshare (`dvc repro`) and the notebook copies checkpoints, reports
and `mlflow.db` to Google Drive. The served model is versioned on the Hugging Face Hub.

## 3. How the pieces communicate

```mermaid
flowchart LR
    L[Laptop] <-- "git push / pull" --> G[GitHub]
    L <-- "dvc push / pull" --> D[DagsHub]
    G -- "auto mirror" --> D
    C[Colab GPU] <-- "git clone / pull" --> G
    C <-- "dvc pull · MLflow logging" --> D
    G -- "on push / PR" --> A[GitHub Actions]
```

Rule of thumb: **`dvc push` before `git push`**. Otherwise a teammate receives a `dvc.lock`
pointing to data that is not uploaded yet.

## 4. Lineage of a result

Every training run stores three identifiers as MLflow tags/params:

| What | Recorded as | Source |
|---|---|---|
| Code | `git.commit`, `git.branch`, `git.dirty` | `git rev-parse` |
| Data | `data.processed_md5`, `data.splits_md5` | `dvc.lock` |
| Configuration | every value of `params.yaml` used by the run | resolved config |

With these three, any number in the report can be reproduced:

```bash
git checkout <git.commit>
dvc checkout            # restores the matching data version
python -m brain_tumor.train <same overrides>
```

## 5. Package layout

```
src/brain_tumor/
├── config.py          load params.yaml, dotted overrides, path resolution
├── utils.py           seeding, device, logging, git info, JSON
├── tracking.py        MLflow connection, params flattening, lineage tags
├── data/
│   ├── mat_io.py      read the HDF5 .mat files (orientation fix, PID decoding)
│   ├── ingest.py      stages download + extract
│   ├── metadata.py    stage metadata
│   ├── preprocess.py  stage preprocess (also used at inference)
│   ├── split.py       stage split (patient-level, CV folds, leaky comparison split)
│   ├── validate.py    stage validate (quality gate)
│   ├── dataset.py     torch Dataset over .npy arrays (RAM preload)
│   ├── transforms.py  augmentation, 3-channel + ImageNet normalisation
│   └── datamodule.py  DataLoaders, CV fold selection, class weights
├── models/
│   ├── custom_cnn.py  model A
│   ├── pretrained.py  ResNet / EfficientNet / DenseNet + parameter groups
│   └── factory.py     build_model(cfg), Grad-CAM target layer
├── training/
│   ├── engine.py      training plan, optimiser, scheduler, fit, evaluate
│   └── metrics.py     metrics, confusion matrix, training curves
├── explain/gradcam.py Grad-CAM
├── train.py / tune.py / evaluate.py / baseline.py   command-line entry points
└── inference.py       Predictor used by the API and the demo
```

## 6. Serving

```mermaid
sequenceDiagram
    participant U as User
    participant A as FastAPI
    participant P as Predictor
    U->>A: POST /predict (file .mat/.png/.jpg)
    A->>P: load_image_bytes()
    P->>P: preprocess_image() (same as training)
    P->>P: transform + model forward
    P-->>A: class, confidence, probabilities
    A-->>U: JSON (+ disclaimer)
```

The checkpoint stores the model name, its configuration and the preprocessing parameters,
so the API applies exactly the training preprocessing without any extra configuration.

## 7. Deployment (CD)

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant GH as GitHub Actions
    participant Hub as HF model repo
    participant Sp as HF Space
    participant B as Visitor's browser
    Dev->>Hub: make push-model (best.pt, model.onnx, model.json, card, manifest)
    Dev->>GH: push / merge to main
    GH->>GH: CI (lint, tests incl. JS = Python preprocessing, dvc stage list)
    GH->>Hub: deploy-space (only if CI succeeded): model.onnx present?
    GH->>Sp: build_space.sh + config.json → upload (one commit, message with the Git SHA)
    GH->>Sp: smoke test: new commit served, page + config, model.onnx on one example
    B->>Sp: index.html, app.js, preprocess.js, config.json
    B->>Hub: model.onnx + model.json (repo @ revision from config.json)
    B->>B: preprocessing + ONNX Runtime Web + Grad-CAM, locally
```

Hugging Face charges for Gradio and Docker Spaces (PRO subscription), so the public demo is a
**static** Space: HTML and JavaScript, no server. `brain_tumor.export` writes an ONNX graph
that takes the preprocessed slice and returns the probabilities and, for ResNet/EfficientNet,
the exact Grad-CAM maps (the class score is linear in the pooled activations, so its gradient
is the classifier weights). `space/preprocess.js` reproduces the Python preprocessing, and the
tests require identical pixels. The model is versioned on the Hub independently of the code, so
the code and the model can each be rolled back on their own (README, *Rollback*). The served
run is `resnet18-aug`; MLflow registry version 1 is the run `resnet18-final`, which is not
deployed. The Gradio demo and the FastAPI service stay available locally and in Docker.
