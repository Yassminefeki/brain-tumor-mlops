"""Deploy the assembled Space to Hugging Face, then smoke-test it.

Used by .github/workflows/deploy-space.yml; also runnable by hand::

    export HF_TOKEN=hf_...
    bash scripts/build_space.sh
    python scripts/deploy_space.py deploy --sha "$(git rev-parse HEAD)"
    python scripts/deploy_space.py smoke-test --expected-sha <hub commit printed by deploy>

``deploy`` creates the Space if needed (Gradio SDK, cpu-basic, public), sets its variables
(MODEL_REPO_ID, MODEL_REVISION) and uploads the folder in one commit that mirrors it exactly.
``smoke-test`` waits until the Space runs the new build, sends one example slice through the
app and fails unless the prediction is one of the classes and the probabilities sum to ~1.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPACE_ID = "yesm1f/brain-tumor-mri-classifier"
DEFAULT_MODEL_REPO_ID = "yesm1f/brain-tumor-resnet18"
CLASSES = ("meningioma", "glioma", "pituitary")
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


def deploy(
    folder: Path,
    space_id: str,
    model_repo_id: str,
    model_revision: str | None,
    sha: str,
    api: Any = None,
) -> str:
    """Upload ``folder`` to the Space; return the Hub commit id of the deployment."""
    if not (folder / "app.py").exists():
        raise SystemExit(f"{folder} has no app.py: run scripts/build_space.sh first")
    api = _api(api)
    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="gradio",
        space_hardware="cpu-basic",
        private=False,
        exist_ok=True,
    )
    api.add_space_variable(space_id, "MODEL_REPO_ID", model_repo_id)
    if model_revision:
        api.add_space_variable(space_id, "MODEL_REVISION", model_revision)
    elif "MODEL_REVISION" in (api.get_space_variables(space_id) or {}):
        api.delete_space_variable(space_id, "MODEL_REVISION")  # back to the latest model

    short = sha[:7] if sha else "local"
    commit = api.upload_folder(
        repo_id=space_id,
        repo_type="space",
        folder_path=str(folder),
        commit_message=f"Deploy {short} from GitHub",
        commit_description=(
            f"Source commit {sha or 'unknown'}; model {model_repo_id}"
            + (f"@{model_revision}" if model_revision else " (latest)")
        ),
        delete_patterns="*",  # mirror the folder exactly (.gitattributes is always kept)
    )
    print(f"Deployed {folder} to https://huggingface.co/spaces/{space_id} (commit {commit.oid})")
    return commit.oid


def wait_until_running(
    space_id: str,
    expected_sha: str | None,
    timeout: float = 600,
    interval: float = 15,
    grace: float = 120,
    api: Any = None,
    clock: Any = time,
) -> None:
    """Block until the Space runs the expected build; raise on error stages or timeout.

    The runtime reports the deployed commit in ``raw["sha"]`` when available. Without it, a
    RUNNING stage only counts once the Space was seen (re)building, or after ``grace`` seconds,
    so the previous build is not mistaken for the new one.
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


def check_prediction(result: Any) -> str:
    """Validate the output of the demo's /analyse endpoint; return the predicted class."""
    label, _gradcam = result
    if not isinstance(label, dict) or "label" not in label:
        raise SystemExit(f"Unexpected prediction output: {label!r}")
    predicted = label["label"]
    probs = {c["label"]: float(c["confidence"]) for c in label.get("confidences", [])}
    if predicted not in CLASSES:
        raise SystemExit(f"Prediction {predicted!r} is not one of {CLASSES}")
    if set(probs) != set(CLASSES):
        raise SystemExit(f"Expected probabilities for {CLASSES}, got {sorted(probs)}")
    total = sum(probs.values())
    if abs(total - 1) > 1e-3:
        raise SystemExit(f"Probabilities sum to {total:.4f}, not 1")
    return predicted


def smoke_test(space_id: str, example: Path, client_factory: Any = None) -> str:
    if client_factory is None:
        from gradio_client import Client

        client_factory = Client
    from gradio_client import handle_file

    client = client_factory(space_id, token=os.environ.get("HF_TOKEN") or None)
    predicted = check_prediction(client.predict(handle_file(str(example)), api_name="/analyse"))
    print(f"Smoke test passed: {example.name} -> {predicted}")
    return predicted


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

    s = sub.add_parser("smoke-test", help="wait for the new build, then call the app once")
    s.add_argument("--space-id", default=space_default)
    s.add_argument("--expected-sha", default=None, help="Hub commit returned by deploy")
    s.add_argument("--example", type=Path, default=ROOT / "space" / "examples" / "2879.mat")
    s.add_argument("--timeout", type=float, default=600)

    args = parser.parse_args(argv)
    if args.command == "deploy":
        oid = deploy(args.folder, args.space_id, args.model_repo_id, args.model_revision, args.sha)
        if args.github_output:  # hand the Hub commit to the smoke-test step
            with open(args.github_output, "a", encoding="utf-8") as f:
                f.write(f"space_commit={oid}\n")
    else:
        wait_until_running(args.space_id, args.expected_sha, timeout=args.timeout)
        smoke_test(args.space_id, args.example)


if __name__ == "__main__":
    sys.exit(main())
