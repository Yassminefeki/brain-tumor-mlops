# MLOps setup — step by step

One-time setup for the team, then the daily workflow. The project's accounts:

| Service | Address |
|---|---|
| GitHub (code, CI/CD) | [github.com/Yassminefeki/brain-tumor-mlops](https://github.com/Yassminefeki/brain-tumor-mlops) |
| DagsHub (DVC data + MLflow runs) | [dagshub.com/Yassminefeki/brain-tumor-mlops](https://dagshub.com/Yassminefeki/brain-tumor-mlops) |
| Hugging Face (model + demo) | [yesm1f/brain-tumor-resnet18](https://huggingface.co/yesm1f/brain-tumor-resnet18), [yesm1f/brain-tumor-mri-classifier](https://huggingface.co/spaces/yesm1f/brain-tumor-mri-classifier) |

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

The repository is public: [github.com/Yassminefeki/brain-tumor-mlops](https://github.com/Yassminefeki/brain-tumor-mlops).
A teammate clones it (`git clone https://github.com/Yassminefeki/brain-tumor-mlops.git`) and
runs `bash scripts/bootstrap.sh`, which skips the steps already done.

On GitHub:

- `main` is protected by the ruleset **protect-main** (*Settings → Rules → Rulesets*): pull
  request required, no force push, no deletion. Recommended: also tick *Require status checks
  to pass* with `lint`, `test` and `validate-pipeline`, so a red CI cannot be merged.
- Secret `HF_TOKEN` (*Settings → Secrets and variables → Actions*) for the deployment.
- Invite your teammate as a collaborator.

## 3. DagsHub (DVC storage + MLflow server)

Repository: [dagshub.com/Yassminefeki/brain-tumor-mlops](https://dagshub.com/Yassminefeki/brain-tumor-mlops) (connected to GitHub).

1. Sign in to [dagshub.com](https://dagshub.com) with GitHub.
2. *Create → New Repository → Connect a repository → GitHub* and pick `brain-tumor-mlops`.
   DagsHub mirrors the code automatically.
3. *User settings → Tokens*: copy the default token (or create one). It is the password for
   both DVC and MLflow. Never commit it: it goes in `.env` and `.dvc/config.local`, both
   git-ignored.
4. The two endpoints (also under the repository's **Remote** button):
   - DVC: `https://dagshub.com/Yassminefeki/brain-tumor-mlops.dvc`
   - MLflow: `https://dagshub.com/Yassminefeki/brain-tumor-mlops.mlflow`

## 4. DVC

The remote is already in `.dvc/config` (`dvc remote add -d origin https://dagshub.com/Yassminefeki/brain-tumor-mlops.dvc`).
Each person adds their own credentials, kept in `.dvc/config.local` (git-ignored); `read -s`
keeps the token out of the shell history:

```bash
source .venv/bin/activate
read -s DAGSHUB_TOKEN && export DAGSHUB_TOKEN
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <dagshub-user>
dvc remote modify origin --local password "$DAGSHUB_TOKEN"

dvc push                   # upload the dataset (2.3 GB: raw zips, .mat files, arrays); re-run to resume
dvc status --cloud         # "Cache and remote 'origin' are in sync"
dvc pull                   # (teammates) download the exact version in dvc.lock
```

`dvc repro` rebuilds the same data from Figshare without DagsHub (`dvc.lock` checks the md5).

## 5. MLflow

Fill in `.env` to log new runs on DagsHub:

```bash
MLFLOW_TRACKING_URI=https://dagshub.com/Yassminefeki/brain-tumor-mlops.mlflow
MLFLOW_TRACKING_USERNAME=<dagshub-user>
MLFLOW_TRACKING_PASSWORD=<dagshub-token>
```

`brain_tumor.tracking.setup_mlflow` loads `.env` automatically. Without these variables,
runs go to a local SQLite file (`mlflow.db`); view them with
`mlflow ui --backend-store-uri sqlite:///mlflow.db`.

The Colab runs (34, in `mlflow.db` from Google Drive) are copied to DagsHub once with
`make migrate-mlflow` (credentials from the environment): parameters, tags, statuses and every
metric's full history, Optuna trials under their parent run. Re-running skips the runs already
copied. Artifacts (plots, checkpoints) stay on Google Drive and in `models/`; the served model is
versioned on the Hugging Face Hub. View: [dagshub.com/Yassminefeki/brain-tumor-mlops/experiments](https://dagshub.com/Yassminefeki/brain-tumor-mlops/experiments).

## 6. Google Colab

1. Open `notebooks/02_colab_runner.ipynb` from GitHub in Colab
   (*File → Open notebook → GitHub*).
2. Add secrets (key icon, enable *Notebook access*):
   - `GITHUB_TOKEN`: optional (the repository is public, so cloning needs none). Used only to
     push tuned parameters, to the branch `exp/tuned-params` (`main` is protected); then open a
     pull request. A fine-grained token with *contents: read and write* on this repository only.
   - `DAGSHUB_USER`, `DAGSHUB_TOKEN`: optional. With them, data comes from `dvc pull` and runs
     go to the DagsHub MLflow server. Without them, the notebook rebuilds the data with
     `dvc repro` (same version, guaranteed by `dvc.lock`) and logs to a local `mlflow.db`.
3. *Runtime → Change runtime type → GPU*, then run the cells in order (sections 5 and 6,
   Optuna and cross-validation, are optional and take about 25 minutes more).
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
