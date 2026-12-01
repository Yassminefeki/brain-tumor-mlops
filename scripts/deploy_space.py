"""Deploy the static Hugging Face Space (in-browser demo), then smoke-test it.

Used by .github/workflows/deploy-space.yml; also runnable by hand::

    export HF_TOKEN=hf_...
    bash scripts/build_space.sh
    python scripts/deploy_space.py deploy --sha "$(git rev-parse HEAD)"
    python scripts/deploy_space.py smoke-test --expected-sha <Space commit printed by deploy>

``deploy`` checks that the model is on the Hub, writes ``config.json`` (model repository and
revision served), creates the Space if needed (static SDK: free, public) and uploads the folder
in one commit that mirrors it exactly.

``smoke-test`` waits until the Space serves the new commit, checks the page and its
``config.json``, then runs the deployed ``model.onnx`` on one example slice with the page's own
preprocessing (``space/preprocess.js``, through Node.js). It fails unless the prediction is
one of the classes and the probabilities sum to ~1. The browser runs the same JavaScript and
the same ONNX file, with ONNX Runtime Web instead of onnxruntime.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPACE_ID = "yesm1f/brain-tumor-mri-classifier"
DEFAULT_MODEL_REPO_ID = "yesm1f/brain-tumor-resnet18"
REQUIRED_MODEL_FILES = ("model.onnx", "model.json")
PAGE_TITLE = "Brain tumour MRI classifier"
ERROR_STAGES = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"}
STARTING_STAGES = {"BUILDING", "RUNNING_BUILDING", "APP_STARTING", "RUNNING_APP_STARTING"}


def _token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set (GitHub secret HF_TOKEN, or export it locally).")
    return token


def _api(api: Any = None) -> Any:
    if api is not None:
        return api
    from huggingface_hub import HfApi

    return HfApi(token=_token())


def write_config(folder: Path, model_repo_id: str, model_revision: str | None) -> dict[str, str]:
    """config.json read by the page: which Hub model repository and revision to load."""
    config = {"model_repo_id": model_repo_id, "model_revision": model_revision or "main"}
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def deploy(
    folder: Path,
    space_id: str,
    model_repo_id: str,
    model_revision: str | None,
    sha: str,
    api: Any = None,
) -> str:
    """Upload ``folder`` to the Space; return the Hub commit id of the deployment."""
    if not (folder / "index.html").exists():
        raise SystemExit(f"{folder} has no index.html: run scripts/build_space.sh first")
    api = _api(api)
    for filename in REQUIRED_MODEL_FILES:
        if not api.file_exists(model_repo_id, filename, revision=model_revision or None):
            raise SystemExit(
                f"{filename} is missing from {model_repo_id}"
                + (f"@{model_revision}" if model_revision else "")
                + ": upload the model first (make push-model)."
            )
    config = write_config(folder, model_repo_id, model_revision)
    api.create_repo(
        repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True
    )
    short = sha[:7] if sha else "local"
    commit = api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(folder),
        commit_message=f"Deploy {short} from GitHub",
        commit_description=(
            f"Source commit {sha or 'unknown'}; model "
            f"{config['model_repo_id']}@{config['model_revision']}"
        ),
        delete_patterns="*",  # mirror the folder exactly (.gitattributes is always kept)
    )
    print(f"Deployed {folder} to https://huggingface.co/spaces/{space_id} (commit {commit.oid})")
    return commit.oid


def wait_until_running(
    space_id: str,
    expected_sha: str | None,
    timeout: float = 600,
    interval: float = 10,
    grace: float = 60,
    api: Any = None,
    clock: Any = time,
) -> None:
    """Block until the Space runs the expected commit; raise on error stages or timeout.

    The runtime reports the deployed commit in ``raw["sha"]`` when available. Without it, a
    RUNNING stage only counts once the Space was seen (re)building, or after ``grace`` seconds,
    so the previous version is not mistaken for the new one.
    """
    api = _api(api)
    start, seen_restart = clock.monotonic(), False
    while True:
        runtime = api.get_space_runtime(space_id)
        stage = str(getattr(runtime.stage, "value", runtime.stage))
        deployed = (runtime.raw or {}).get("sha")
        elapsed = clock.monotonic() - start
        print(f"[{elapsed:5.0f}s] stage {stage}" + (f", commit {deployed[:7]}" if deployed else ""))
        if stage in ERROR_STAGES:
            message = (runtime.raw or {}).get("errorMessage", "")
            raise SystemExit(f"Space failed with stage {stage}: {message}")
        seen_restart = seen_restart or stage in STARTING_STAGES
        if stage == "RUNNING":
            if deployed and expected_sha:
                if deployed == expected_sha:
                    return
            elif seen_restart or elapsed >= grace:
                return
        if elapsed >= timeout:
            raise SystemExit(
                f"Space not running the new build after {timeout:.0f}s (stage {stage})"
            )
        clock.sleep(interval)


def space_url(space_id: str, api: Any = None) -> str:
    """Public URL of the Space's files (static Spaces: https://<owner>-<name>.static.hf.space)."""
    info = _api(api).space_info(space_id)
    host = getattr(info, "host", None)
    if host:
        return host.rstrip("/")
    owner, name = space_id.split("/")
    subdomain = f"{owner}-{name}".lower().replace("_", "-").replace(".", "-")
    return f"https://{subdomain}.static.hf.space"


def fetch(url: str, timeout: float = 30) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "deploy-space-smoke-test"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https only
        return response.read()


def check_page(html: str, config: dict[str, Any], expected: dict[str, str]) -> None:
    if PAGE_TITLE not in html:
        raise SystemExit("The Space does not serve the demo page (title not found).")
    if "not a medical device" not in html:
        raise SystemExit("The disclaimer is missing from the page.")
    for key, value in expected.items():
        if config.get(key) != value:
            raise SystemExit(f"config.json has {key}={config.get(key)!r}, expected {value!r}")


def read_example(path: Path) -> dict[str, Any]:
    """Raw HDF5 dataset of a Figshare .mat file, as the browser's h5wasm sees it."""
    import h5py
    import numpy as np

    with h5py.File(path, "r") as f:
        stored = np.array(f["cjdata/image"])
    return {"values": stored.flatten().tolist(), "shape": list(stored.shape)}


def preprocess_in_node(mat: dict[str, Any], size: int, clip: list[float]) -> list[float]:
    """Run the page's preprocessing (space/preprocess.js) exactly as the browser does."""
    request = {"matlab": mat, "size": size, "clip": clip}
    result = subprocess.run(
        ["node", str(ROOT / "scripts" / "preprocess_cli.mjs")],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=True,
    )
    image = json.loads(result.stdout)["matlab"]
    request = {"image": image, "size": size, "clip": clip}
    result = subprocess.run(
        ["node", str(ROOT / "scripts" / "preprocess_cli.mjs")],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)["preprocessed"]


def predict(onnx_path: Path, meta: dict[str, Any], example: Path) -> dict[str, Any]:
    """Prediction of the deployed model on one example, through the page's preprocessing."""
    import numpy as np
    import onnxruntime as ort

    size = int(meta["image_size"])
    pixels = preprocess_in_node(read_example(example), size, meta["clip_percentiles"])
    image = np.asarray(pixels, dtype=np.float32).reshape(1, 1, size, size)
    probs, cam = ort.InferenceSession(str(onnx_path)).run(None, {"image": image})
    names = meta["class_names"]
    if cam.shape[:2] != (1, len(names)):
        raise SystemExit(f"Unexpected Grad-CAM output shape {cam.shape}")
    return {
        "label": names[int(probs[0].argmax())],
        "probabilities": {n: float(p) for n, p in zip(names, probs[0], strict=True)},
    }


def check_prediction(result: dict[str, Any], classes: list[str]) -> str:
    """Fail unless the label is a known class and the probabilities form a distribution."""
    label, probs = result.get("label"), result.get("probabilities", {})
    if label not in classes:
        raise SystemExit(f"Prediction {label!r} is not one of {classes}")
    if set(probs) != set(classes):
        raise SystemExit(f"Expected probabilities for {classes}, got {sorted(probs)}")
    total = sum(probs.values())
    if abs(total - 1) > 1e-3:
        raise SystemExit(f"Probabilities sum to {total:.4f}, not 1")
    return label


def smoke_test(space_id: str, example: Path, api: Any = None, fetcher: Any = fetch) -> str:
    """Check the served page and config, then the deployed model through its preprocessing."""
    from huggingface_hub import hf_hub_download

    base = space_url(space_id, api)
    config = json.loads(fetcher(f"{base}/config.json"))
    html = fetcher(f"{base}/index.html").decode("utf-8")
    expected = {k: config[k] for k in ("model_repo_id", "model_revision") if k in config}
    check_page(html, config, expected)
    repo, revision = config["model_repo_id"], config["model_revision"]
    meta = json.loads(Path(hf_hub_download(repo, "model.json", revision=revision)).read_text())
    onnx_path = Path(hf_hub_download(repo, "model.onnx", revision=revision))
    result = predict(onnx_path, meta, example)
    label = check_prediction(result, meta["class_names"])
    probs = ", ".join(f"{k} {v:.3f}" for k, v in result["probabilities"].items())
    print(
        f"Smoke test passed: {base} serves {repo}@{revision}; {example.name} -> {label} ({probs})"
    )
    return label


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    space_default = os.environ.get("HF_SPACE_ID") or DEFAULT_SPACE_ID

    d = sub.add_parser("deploy", help="upload the assembled Space")
    d.add_argument("--folder", type=Path, default=ROOT / "build" / "space")
    d.add_argument("--space-id", default=space_default)
    d.add_argument(
        "--model-repo-id", default=os.environ.get("MODEL_REPO_ID") or DEFAULT_MODEL_REPO_ID
    )
    d.add_argument("--model-revision", default=os.environ.get("MODEL_REVISION") or None)
    d.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""))
    d.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))

    s = sub.add_parser("smoke-test", help="wait for the new version, then check page and model")
    s.add_argument("--space-id", default=space_default)
    s.add_argument("--expected-sha", default=None, help="Space commit returned by deploy")
    s.add_argument("--example", type=Path, default=ROOT / "space" / "examples" / "2879.mat")
    s.add_argument("--timeout", type=float, default=600)

    args = parser.parse_args(argv)
    if args.command == "deploy":
        oid = deploy(args.folder, args.space_id, args.model_repo_id, args.model_revision, args.sha)
        if args.github_output:  # hand the Space commit to the smoke-test step
            with open(args.github_output, "a", encoding="utf-8") as f:
                f.write(f"space_commit={oid}\n")
    else:
        wait_until_running(args.space_id, args.expected_sha, timeout=args.timeout)
        smoke_test(args.space_id, args.example)


if __name__ == "__main__":
    sys.exit(main())
