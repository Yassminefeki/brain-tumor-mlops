"""Version the served checkpoint on the Hugging Face Hub, with a model card and a manifest.

Usage::

    export HF_TOKEN=hf_...            # a token with write access (never commit it)
    python scripts/push_model_to_hub.py --repo-id yesm1f/brain-tumor-resnet18

One Hub commit uploads five files:

* ``best.pt``        the checkpoint (weights + config + preprocessing settings);
* ``model.onnx``     the same model for the browser demo: probabilities + Grad-CAM maps
  (see ``brain_tumor.export``);
* ``model.json``     what the browser demo needs to use ``model.onnx`` (classes, image size,
  clipping percentiles, run);
* ``README.md``      the model card, generated from the checkpoint and reports/comparison.csv;
* ``manifest.json``  model name, run name, metrics, git commit of the code.

Every upload is a new Hub commit, so earlier versions stay available: the Space can be pointed
at one with ``MODEL_REVISION=<commit sha>`` (README, Rollback).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "yesm1f/brain-tumor-resnet18"
DEFAULT_SPACE_ID = "yesm1f/brain-tumor-mri-classifier"
GITHUB_URL = "https://github.com/Yassminefeki/brain-tumor-mlops"
DISCLAIMER = "Educational project, not a medical device."
CHECKPOINT_NAME = "best.pt"
ONNX_NAME = "model.onnx"
META_NAME = "model.json"

ARCHITECTURES = {
    "custom_cnn": "CNN designed and trained from scratch (stacked 3×3 convolutions, BatchNorm, "
    "global average pooling)",
    "resnet18": "ResNet-18 pretrained on ImageNet, fine-tuned in two stages (head only, then "
    "the whole network with discriminative learning rates)",
    "resnet50": "ResNet-50 pretrained on ImageNet, two-stage fine-tuning",
    "efficientnet_b0": "EfficientNet-B0 pretrained on ImageNet, two-stage fine-tuning",
    "densenet121": "DenseNet-121 pretrained on ImageNet, two-stage fine-tuning",
}


def read_checkpoint(path: Path) -> dict[str, Any]:
    """Checkpoint metadata, without the weights (and without building the model)."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    missing = {"model_name", "class_names", "image_size", "config"} - set(ckpt)
    if missing:
        raise ValueError(f"{path} is not a checkpoint written by train.py (missing {missing})")
    info = {k: v for k, v in ckpt.items() if k not in ("state_dict", "config")}
    info["config"] = ckpt["config"]
    buffers = ("running_mean", "running_var", "num_batches_tracked")  # BatchNorm statistics
    info["n_parameters"] = sum(
        int(t.numel()) for k, t in ckpt["state_dict"].items() if not k.endswith(buffers)
    )
    return info


def load_comparison(path: Path) -> Any:
    """reports/comparison.csv as a DataFrame, or None when it does not exist."""
    if not path.exists():
        return None
    import pandas as pd

    return pd.read_csv(path)


def find_run(info: dict[str, Any], comparison: Any, run_name: str | None) -> Any:
    """The comparison row of this checkpoint: by name, else by model + validation macro-F1."""
    if comparison is None:
        return None
    if run_name:
        rows = comparison[comparison["run"] == run_name]
        if rows.empty:
            raise ValueError(f"Run {run_name!r} is not in reports/comparison.csv")
        return rows.iloc[0]
    val = info.get("best_val_macro_f1")
    if val is None:
        return None
    rows = comparison[
        (comparison["model"] == info["model_name"])
        & ((comparison["val macro-F1"] - float(val)).abs() < 5e-4)
        & ~comparison["run"].str.contains("fold")
    ]
    return rows.iloc[0] if len(rows) == 1 else None


def cv_summary(comparison: Any, model_name: str) -> dict[str, float] | None:
    """Mean ± std over the patient-level CV folds of ``model_name`` (same fixed test set)."""
    if comparison is None:
        return None
    folds = comparison[
        (comparison["model"] == model_name) & comparison["run"].str.contains("-fold", regex=False)
    ]
    if len(folds) < 2:
        return None
    out = {"n_folds": float(len(folds))}
    for column, key in (("test macro-F1", "macro_f1"), ("test accuracy", "accuracy")):
        out[f"{key}_mean"] = float(folds[column].mean())
        out[f"{key}_std"] = float(folds[column].std())
    return out


def run_metrics(row: Any, class_names: list[str]) -> dict[str, float]:
    if row is None:
        return {}
    keys = {"test accuracy": "test_accuracy", "test macro-F1": "test_macro_f1",
            "val macro-F1": "val_macro_f1", "ms / image": "ms_per_image"}  # fmt: skip
    keys.update({f"recall {c}": f"test_recall_{c}" for c in class_names})
    return {key: float(row[col]) for col, key in keys.items() if col in row.index}


def git_commit() -> str:
    sys.path.insert(0, str(ROOT / "src"))
    from brain_tumor.utils import git_info

    info = git_info(ROOT)
    commit = info["commit"] or "unknown"
    return commit + ("-dirty" if info["dirty"] == "true" else "")


def build_manifest(
    info: dict[str, Any],
    run_name: str | None,
    metrics: dict[str, float],
    cv: dict[str, float] | None,
    commit: str,
) -> dict[str, Any]:
    return {
        "file": CHECKPOINT_NAME,
        "model_name": info["model_name"],
        "run_name": run_name,
        "best_epoch": info.get("best_epoch"),
        "class_names": list(info["class_names"]),
        "image_size": info["image_size"],
        "clip_percentiles": list(info.get("clip_percentiles", (0.5, 99.5))),
        "n_parameters": info["n_parameters"],
        "metrics": metrics,
        "cross_validation": cv,
        "git_commit": commit,
        "code": GITHUB_URL,
        "files": [CHECKPOINT_NAME, ONNX_NAME, META_NAME],
    }


def _fmt(metrics: dict[str, float], key: str, digits: int = 3) -> str:
    return f"{metrics[key]:.{digits}f}" if key in metrics else "—"


def build_model_card(manifest: dict[str, Any], repo_id: str, space_id: str) -> str:
    """Markdown model card with Hub metadata (YAML front matter)."""
    m, cv, classes = manifest["metrics"], manifest["cross_validation"], manifest["class_names"]
    name = manifest["model_name"]
    lo, hi = manifest["clip_percentiles"]
    size = manifest["image_size"]
    params_m = manifest["n_parameters"] / 1e6
    channels = (
        "repeated to 3 channels and normalised with the ImageNet mean/std"
        if name != "custom_cnn"
        else "kept as a single channel in [0, 1]"
    )
    recall_rows = "\n".join(
        f"| Recall {c} | {_fmt(m, f'test_recall_{c}')} |"
        for c in classes
        if f"test_recall_{c}" in m
    )
    cv_text = (
        f"| 5-fold patient-level CV, test macro-F1 | {cv['macro_f1_mean']:.3f} ± "
        f"{cv['macro_f1_std']:.3f} |\n"
        f"| 5-fold patient-level CV, test accuracy | {cv['accuracy_mean']:.3f} ± "
        f"{cv['accuracy_std']:.3f} |"
        if cv
        else ""
    )
    return f"""---
license: mit
library_name: pytorch
pipeline_tag: image-classification
tags:
- image-classification
- medical-imaging
- mri
- brain-tumor
- pytorch
- onnx
- {name}
metrics:
- accuracy
- f1
---

# Brain tumour MRI classifier — {name}

> **{DISCLAIMER}** Do not use it for diagnosis, triage or any decision about a patient.

Classifies one T1-weighted contrast-enhanced brain MRI slice into **{", ".join(classes)}**.
Code, training pipeline and full results: [{GITHUB_URL}]({GITHUB_URL}).
Live demo: [{space_id}](https://huggingface.co/spaces/{space_id}).

## Model

| | |
|---|---|
| Architecture | {ARCHITECTURES.get(name, name)} |
| Parameters | {params_m:.2f} M |
| Training run | `{manifest["run_name"] or "unknown"}` (best epoch {manifest["best_epoch"]}) |
| Classes | {", ".join(f"{i} = {c}" for i, c in enumerate(classes))} |
| Code version | git commit `{manifest["git_commit"]}` |

## Preprocessing (applied identically at training and inference)

1. Intensity clipping at the {lo} and {hi} percentiles of the slice, then min-max scaling
   to [0, 1].
2. Resize to {size} × {size} (area interpolation when shrinking).
3. Grayscale {channels}.

Use the `Predictor` class of the repository (`src/brain_tumor/inference.py`): it reads these
settings from the checkpoint, so preprocessing is never re-implemented by hand.

## Training data

[Figshare brain tumour dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
(article 1512427; Cheng et al., PLoS ONE 2015 and 2016): 3,064 T1-weighted
contrast-enhanced slices from 233 patients (meningioma 708, glioma 1,426, pituitary 930).

**Patient-level split** 70 / 15 / 15, stratified by class: no patient appears in more than
one of train (163 patients), validation (35) and test (35, 420 images). An image-level split
would put slices of the same patient in train and test (99.6 % of its test images) and
inflate the score.

## Evaluation (held-out test set, 420 images from 35 unseen patients)

| Metric | Value |
|---|---|
| Test accuracy | {_fmt(m, "test_accuracy")} |
| Test macro-F1 | {_fmt(m, "test_macro_f1")} |
{recall_rows}
| Validation macro-F1 (selection) | {_fmt(m, "val_macro_f1")} |
| Inference time (ms / image, T4 GPU, batch 1) | {_fmt(m, "ms_per_image", 1)} |
{cv_text}

Test scores use test-time augmentation (average with the horizontal flip); the demo does not.
The checkpoint was selected on validation macro-F1, never on the test set.

## Files

| File | Content |
|---|---|
| `{CHECKPOINT_NAME}` | PyTorch checkpoint: weights, configuration, preprocessing settings |
| `{ONNX_NAME}` | Same model in ONNX: probabilities + Grad-CAM map of every class (input: |
| | the preprocessed slice, 1 × 1 × {size} × {size}, values in [0, 1]) |
| `{META_NAME}` | Classes, image size and clipping percentiles needed to use `{ONNX_NAME}` |
| `manifest.json` | Run, metrics, cross-validation, git commit of the code |

## Usage

In the browser: the [live demo](https://huggingface.co/spaces/{space_id}) runs `{ONNX_NAME}`
with ONNX Runtime Web; nothing is uploaded.

With Python:

```python
from huggingface_hub import hf_hub_download
from brain_tumor.inference import Predictor, load_image_bytes  # from the GitHub repository

predictor = Predictor(hf_hub_download("{repo_id}", "{CHECKPOINT_NAME}"))
with open("slice.mat", "rb") as f:  # .mat from the dataset, or .png / .jpg
    image = load_image_bytes(f.read(), "slice.mat")
print(predictor.predict(image))      # class, confidence, probabilities
overlay = predictor.explain(image)   # Grad-CAM overlay (H, W, 3)
```

## Limitations

- One MRI sequence (T1 contrast-enhanced) from one public dataset collected in China:
  performance on other scanners, protocols or populations is unknown.
- 2-D slices only; always answers one of the 3 tumour types (no "no tumour" or "other").
- Small test set (35 patients): expect a few points of uncertainty; the cross-validation
  mean ± std is the more reliable estimate.
- Grad-CAM explanations are coarse (7 × 7 feature maps) and show correlation, not causation.

## Disclaimer

{DISCLAIMER} The model has not been validated clinically or approved by any regulator.
Never upload identifiable patient images.
"""


def _dump(data: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def stage_files(
    checkpoint: Path, card: str, manifest: dict[str, Any], folder: Path, onnx: bool = True
) -> None:
    """Write the files of one Hub commit into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, folder / CHECKPOINT_NAME)
    if onnx:
        sys.path.insert(0, str(ROOT / "src"))
        from brain_tumor.export import export_onnx

        meta = export_onnx(checkpoint, folder / ONNX_NAME)
        meta.update(run_name=manifest["run_name"], git_commit=manifest["git_commit"])
        _dump(meta, folder / META_NAME)
    else:
        manifest = {**manifest, "files": [CHECKPOINT_NAME]}
    (folder / "README.md").write_text(card, encoding="utf-8")
    _dump(manifest, folder / "manifest.json")


def push(
    checkpoint: Path,
    repo_id: str,
    commit_message: str,
    run_name: str | None = None,
    comparison_csv: Path = ROOT / "reports" / "comparison.csv",
    space_id: str = DEFAULT_SPACE_ID,
    token: str | None = None,
    api: Any = None,
    onnx: bool = True,
) -> str:
    """Upload checkpoint, ONNX export, card and manifest in one Hub commit; return its URL."""
    token = token if token is not None else os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set: export a Hugging Face write token first.")
    if not checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint}")

    info = read_checkpoint(checkpoint)
    if onnx:
        sys.path.insert(0, str(ROOT / "src"))
        from brain_tumor.export import SUPPORTED

        if info["model_name"] not in SUPPORTED:
            raise SystemExit(
                f"The browser demo needs one of {SUPPORTED} (in-graph Grad-CAM), not "
                f"{info['model_name']!r}. Use --no-onnx to upload only the checkpoint."
            )
    comparison = load_comparison(comparison_csv)
    row = find_run(info, comparison, run_name)
    run_name = run_name or (str(row["run"]) if row is not None else None)
    metrics = run_metrics(row, list(info["class_names"]))
    cv = cv_summary(comparison, info["model_name"])
    manifest = build_manifest(info, run_name, metrics, cv, git_commit())
    card = build_model_card(manifest, repo_id, space_id)

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage_files(checkpoint, card, manifest, Path(tmp), onnx=onnx)
        commit = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=tmp,
            commit_message=commit_message,
            commit_description=f"Run {run_name}, code {manifest['git_commit']}",
        )
    url = getattr(commit, "commit_url", None) or f"https://huggingface.co/{repo_id}"
    print(f"Uploaded {checkpoint} (run {run_name}) to {repo_id}: {url}")
    return url


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / CHECKPOINT_NAME)
    parser.add_argument("--repo-id", default=os.environ.get("MODEL_REPO_ID", DEFAULT_REPO_ID))
    parser.add_argument("--commit-message", default="Upload served checkpoint and model card")
    parser.add_argument(
        "--run-name",
        default=None,
        help="run of reports/comparison.csv (default: matched on the validation macro-F1)",
    )
    parser.add_argument("--space-id", default=os.environ.get("HF_SPACE_ID", DEFAULT_SPACE_ID))
    parser.add_argument(
        "--no-onnx", action="store_true", help="upload only the checkpoint (no browser demo files)"
    )
    args = parser.parse_args(argv)
    push(
        args.checkpoint,
        args.repo_id,
        args.commit_message,
        args.run_name,
        space_id=args.space_id,
        onnx=not args.no_onnx,
    )


if __name__ == "__main__":
    main()
