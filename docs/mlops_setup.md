# MLOps setup — step by step

One-time setup for the team, then the daily workflow. Replace `<user>` with your
GitHub/DagsHub username.

## 1. Local environment

Ubuntu prerequisites (once): `sudo apt install python3-venv git make`.

```bash
cd ~/Documents/S1/Deep_Learning/projet/brain-tumor-mlops
bash scripts/bootstrap.sh
source .venv/bin/activate
```

The script creates `.venv`, installs the CPU build of PyTorch when no NVIDIA GPU is
present (training happens on Colab), installs the project and dev tools, runs
`git init` and `dvc init`, copies `.env.example` to `.env`, installs the pre-commit
hooks, runs the tests and makes the first commit. It is safe to re-run.

## 2. Git and GitHub

The bootstrap script already created the repository and the first commit:

```bash
git remote add origin https://github.com/<user>/brain-tumor-mlops.git
git push -u origin main
```

On GitHub:

- *Settings → Branches → Add rule* for `main`: require a pull request and the **CI** checks.
- Invite your teammate as a collaborator.

## 3. DagsHub (DVC storage + MLflow server)

1. Sign in to [dagshub.com](https://dagshub.com) with GitHub.
2. *Create → New Repository → Connect a repository → GitHub* and pick `brain-tumor-mlops`.
   DagsHub mirrors the code automatically.
3. *User settings → Tokens*: create a token. Put it in `.env` (copy of `.env.example`).
4. Note the two URLs shown under the repository's **Remote** button:
   - DVC: `https://dagshub.com/<user>/brain-tumor-mlops.dvc`
   - MLflow: `https://dagshub.com/<user>/brain-tumor-mlops.mlflow`

## 4. DVC

```bash
dvc remote add -d origin https://dagshub.com/<user>/brain-tumor-mlops.dvc
# credentials stay local (.dvc/config.local is git-ignored)
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <user>
dvc remote modify origin --local password <dagshub-token>
git add .dvc/config .dvcignore
git commit -m "chore: configure DVC remote"

dvc repro                  # builds the dataset (~1 GB download, a few minutes)
git add dvc.lock
git commit -m "data: first version of the dataset"
dvc push                   # upload data to DagsHub
git push
```

## 5. MLflow

Fill in `.env`:

```bash
MLFLOW_TRACKING_URI=https://dagshub.com/<user>/brain-tumor-mlops.mlflow
MLFLOW_TRACKING_USERNAME=<user>
MLFLOW_TRACKING_PASSWORD=<dagshub-token>
```

`brain_tumor.tracking.setup_mlflow` loads `.env` automatically. Without these variables,
runs go to a local SQLite file (`mlflow.db`); view them with
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## 6. Google Colab

1. Open `notebooks/02_colab_runner.ipynb` from GitHub in Colab
   (*File → Open notebook → GitHub*).
2. Add secrets (key icon, enable *Notebook access*):
   - `GITHUB_TOKEN`: **required while the repository is private** (cloning), also used to push
     tuned parameters. A fine-grained token with *contents: read and write* on this repository only.
   - `DAGSHUB_USER`, `DAGSHUB_TOKEN`: optional. With them, data comes from `dvc pull` and runs
     go to the DagsHub MLflow server. Without them, the notebook rebuilds the data with
     `dvc repro` (same version, guaranteed by `dvc.lock`) and logs to a local `mlflow.db`.
3. *Runtime → Change runtime type → GPU*, then run the cells.
4. The last section copies `models/`, `reports/`, `configs/` and `mlflow.db` to
   `MyDrive/brain-tumor-mlops-results/`. Copy `models/best.pt` into the local `models/`
   folder to serve it with `make api` / `make demo` / Docker.

## 7. GitHub Actions

`.github/workflows/ci.yml` runs on every push and pull request:

| Job | What it does |
|---|---|
| `lint` | Ruff lint + format check (`src tests api scripts space`) |
| `test` | CPU PyTorch + full pytest suite on synthetic data (includes a tiny training run, Optuna, the API, and the Space / deployment scripts with Hugging Face mocked) |
| `validate-pipeline` | `dvc stage list` — checks that `dvc.yaml` is valid |

No secret is needed: tests never touch the real data, the remote MLflow server or
Hugging Face.

`.github/workflows/deploy-space.yml` is the **continuous deployment**: it runs after every
`CI` run on `main` and deploys only if CI succeeded (also runnable by hand). See section 8.

## 8. Hugging Face: versioned model and Space (CD)

Architecture now:

```
laptop / Colab ── make push-model ──▶ HF model repo  yesm1f/brain-tumor-resnet18
                          (best.pt, model.onnx, model.json, card, manifest; 1 Hub commit per upload)
                                                    │ the visitor's browser loads model.onnx
git push main ──▶ CI ──success──▶ deploy-space ──▶ static HF Space  yesm1f/brain-tumor-mri-classifier
                                   build_space.sh     (HTML + JS, ONNX Runtime Web, free)
                                   upload + smoke test
```

- **The model lives on the Hugging Face Hub**, not in Git (45 MB): every `make push-model`
  is a new Hub commit, so any earlier version can be served again.
- **Static Space:** Gradio and Docker Spaces need a paid PRO subscription; a static Space
  is free. The model runs in the visitor's browser (ONNX export + `space/preprocess.js`, a
  JavaScript copy of the preprocessing that the tests compare pixel by pixel with Python).
- **Served model:** run `resnet18-aug` (validation macro-F1 0.957, test macro-F1 0.916).
  MLflow registry version 1 of `brain-tumor-classifier` is another run (`resnet18-final`,
  0.888); the registry is unchanged.

One-time setup:

1. Hugging Face → Settings → Access Tokens → **New token**, type *Write* (or fine-grained
   with write access to the model and the Space). Never commit it.
2. GitHub secret: `gh secret set HF_TOKEN` (paste the token when asked), or GitHub →
   Settings → Secrets and variables → Actions → *New repository secret*.
3. First model upload, from the laptop, with `.venv` active (`read -s` keeps the token out
   of the shell history): `read -s HF_TOKEN && export HF_TOKEN`, then `make push-model`
   (uploads the checkpoint and its ONNX export). The deployment stops with a clear message if
   the model is missing from the Hub.
4. Optional repository *variables* (same settings page, *Variables* tab): `HF_SPACE_ID`,
   `MODEL_REPO_ID`, `MODEL_REVISION`.

Then every merge to `main` that passes CI redeploys the Space; the deploy job fails if the
smoke test does not get a valid prediction. Manual deployment: Actions → deploy-space →
*Run workflow* (inputs `ref` and `model_revision` for rollbacks), or `make deploy-space`.

## Daily workflow

```bash
git checkout main && git pull && dvc pull          # sync
git checkout -b feat/<task>                        # one branch per task
# ... edit code ...
make lint test
dvc repro                                          # if the data pipeline changed
git add -A && git commit -m "feat: ..."
dvc push                                           # BEFORE git push if data changed
git push -u origin feat/<task>                     # open a pull request
```

Training happens on Colab. With DagsHub, runs are logged straight to the shared MLflow
server; without it, use the Google Drive copy made by the notebook. Tuned parameters
(`configs/best_params/`) are committed.

## Troubleshooting

| Problem | Fix |
|---|---|
| `dvc pull` asks for a password / 401 | Re-run the three `dvc remote modify origin --local …` commands |
| MLflow 401 | Check `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` in `.env` or Colab |
| `FileNotFoundError: data/processed/...` | `dvc pull` (or `dvc repro preprocess`) |
| `ConfigError: Unknown config key` | Typo in a command-line override; check `params.yaml` |
| CUDA out of memory | `train.batch_size=16` |
| Teammate's `dvc pull` misses files | The author forgot `dvc push` before `git push` |
