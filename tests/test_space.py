"""Deployment to Hugging Face: Space configuration, app start-up, build, upload scripts.

No test touches the network: huggingface_hub and gradio_client are replaced by mocks and the
checkpoint is a tiny custom CNN written on the fly.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import yaml

from brain_tumor.config import apply_overrides, load_params
from brain_tumor.models.factory import build_model
from brain_tumor.train import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE = REPO_ROOT / "space"
FAKE_TOKEN = "hf_FAKE_TOKEN_never_printed"


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def front_matter(readme: Path) -> dict:
    match = re.match(r"^---\n(.*?)\n---\n", readme.read_text(encoding="utf-8"), re.S)
    assert match, f"{readme} has no YAML front matter"
    return yaml.safe_load(match.group(1))


def pinned(requirements: Path, package: str) -> str:
    for line in requirements.read_text().splitlines():
        m = re.match(rf"^{package}==([\w.+]+)", line.strip())
        if m:
            return m.group(1)
    raise AssertionError(f"{package} is not pinned in {requirements}")


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cfg = apply_overrides(
        load_params(REPO_ROOT / "params.yaml"),
        {
            "train.model": "custom_cnn",
            "models.custom_cnn.filters": [4, 8],
            "models.custom_cnn.dense_units": 8,
            "preprocess.image_size": 32,
        },
    )
    path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    return save_checkpoint(
        path, build_model(cfg), cfg, {"best_epoch": 3, "best_val_macro_f1": 0.957434}
    )


# --- Space configuration -------------------------------------------------------------------


def test_space_readme_front_matter():
    meta = front_matter(SPACE / "README.md")
    assert meta["sdk"] == "gradio"
    assert meta["app_file"] == "app.py"
    assert (SPACE / meta["app_file"]).exists()
    assert len(meta["short_description"]) <= 60  # Hugging Face limit
    for key in ("title", "emoji", "colorFrom", "colorTo", "sdk_version", "license", "pinned"):
        assert key in meta, key


def test_gradio_version_is_the_same_everywhere():
    version = str(front_matter(SPACE / "README.md")["sdk_version"])
    assert pinned(REPO_ROOT / "requirements-api.txt", "gradio") == version
    assert pinned(SPACE / "requirements.txt", "gradio") == version


def test_space_requirements_are_inference_only():
    lines = (SPACE / "requirements.txt").read_text().lower().splitlines()
    text = "\n".join(line for line in lines if not line.startswith("#"))  # packages only
    for needed in ("torch", "torchvision", "gradio", "huggingface_hub", "h5py", "opencv"):
        assert needed in text, needed
    for unwanted in ("dvc", "mlflow", "optuna"):
        assert unwanted not in text, unwanted


def test_example_files_are_small_and_complete():
    for image_id in (132, 2879, 1217):
        path = SPACE / "examples" / f"{image_id}.mat"
        assert path.exists(), path
        assert path.stat().st_size < 2 * 1024 * 1024  # pre-commit blocks bigger files


# --- Space app ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def space_app(tiny_checkpoint: Path):
    """Import space/app.py with MODEL_CHECKPOINT set: it must not download anything."""
    env = {"MODEL_CHECKPOINT": str(tiny_checkpoint), "GRADIO_ANALYTICS_ENABLED": "False"}
    with (
        mock.patch.dict(os.environ, env),
        mock.patch("huggingface_hub.hf_hub_download") as download,
    ):
        module = load_module(SPACE / "app.py", "space_app")
        download.assert_not_called()
    return module


def test_space_app_imports_without_download(space_app):
    assert space_app.demo is not None
    assert hasattr(space_app.demo, "launch")


def test_space_app_downloads_from_the_hub_when_no_checkpoint(space_app, monkeypatch):
    monkeypatch.delenv("MODEL_CHECKPOINT", raising=False)
    monkeypatch.setenv("MODEL_REPO_ID", "someone/some-model")
    monkeypatch.setenv("MODEL_REVISION", "abc1234")
    with mock.patch("huggingface_hub.hf_hub_download", return_value="/tmp/x/best.pt") as dl:
        assert space_app.resolve_checkpoint() == "/tmp/x/best.pt"
    dl.assert_called_once_with(repo_id="someone/some-model", filename="best.pt", revision="abc1234")
    assert os.environ["MODEL_CHECKPOINT"] == "/tmp/x/best.pt"


def test_space_app_default_repo_and_latest_revision(space_app, monkeypatch):
    for var in ("MODEL_CHECKPOINT", "MODEL_REPO_ID", "MODEL_REVISION"):
        monkeypatch.delenv(var, raising=False)
    with mock.patch("huggingface_hub.hf_hub_download", return_value="best.pt") as dl:
        space_app.resolve_checkpoint()
    dl.assert_called_once_with(
        repo_id=space_app.DEFAULT_MODEL_REPO_ID, filename="best.pt", revision=None
    )


def test_demo_finds_the_space_examples(space_app, monkeypatch, tmp_path):
    gradio_app = sys.modules["api.gradio_app"]
    monkeypatch.chdir(SPACE)  # like on the Space: examples/ next to app.py
    examples = gradio_app.find_examples()
    assert examples == [[os.path.join("examples", f"{i}.mat")] for i in (132, 2879, 1217)]
    monkeypatch.chdir(tmp_path)
    assert gradio_app.find_examples() is None


# --- Build ---------------------------------------------------------------------------------


def test_build_space_assembles_the_upload(tmp_path):
    out = tmp_path / "space"
    subprocess.run(["bash", str(REPO_ROOT / "scripts" / "build_space.sh"), str(out)], check=True)
    for rel in (
        "app.py",
        "README.md",
        "requirements.txt",
        "params.yaml",
        "src/brain_tumor/__init__.py",
        "src/brain_tumor/inference.py",
        "api/gradio_app.py",
        "examples/2879.mat",
    ):
        assert (out / rel).exists(), rel
    assert not list(out.rglob("__pycache__"))
    assert not list(out.rglob("*.pt"))  # the model comes from the Hub, never from the build


def test_build_space_refuses_dangerous_output():
    result = subprocess.run(
        ["bash", str(REPO_ROOT / "scripts" / "build_space.sh"), "/"], capture_output=True
    )
    assert result.returncode != 0


# --- Model upload --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def push_script() -> ModuleType:
    return load_module(REPO_ROOT / "scripts" / "push_model_to_hub.py", "push_model_to_hub")


@pytest.fixture
def comparison_csv(tmp_path) -> Path:
    path = tmp_path / "comparison.csv"
    header = (
        "run,model,split,val macro-F1,test accuracy,test macro-F1,recall meningioma,"
        "recall glioma,recall pituitary,parameters,ms / image,train min"
    )
    rows = [
        "tiny-run,custom_cnn,split,0.957434,0.921429,0.916201,0.93,0.95,0.88,1000,2.5,2.3",
        "other-run,custom_cnn,split,0.95,0.895,0.888,0.95,0.95,0.76,1000,2.7,1.6",
        "tiny-fold0,custom_cnn,split,0.9,0.93,0.925,0.9,0.9,0.9,1000,2.4,2.5",
        "tiny-fold1,custom_cnn,split,0.9,0.92,0.917,0.9,0.9,0.9,1000,2.4,2.5",
    ]
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def test_push_uploads_checkpoint_card_and_manifest(
    push_script, tiny_checkpoint, comparison_csv, tmp_path, capsys
):
    staged = tmp_path / "staged"

    def fake_upload(**kwargs):
        import shutil

        shutil.copytree(kwargs["folder_path"], staged)
        return SimpleNamespace(commit_url="https://huggingface.co/u/m/commit/1", oid="1")

    api = mock.MagicMock()
    api.upload_folder.side_effect = fake_upload
    push_script.push(
        tiny_checkpoint, "u/m", "msg", comparison_csv=comparison_csv, token=FAKE_TOKEN, api=api
    )

    api.create_repo.assert_called_once_with(repo_id="u/m", repo_type="model", exist_ok=True)
    assert sorted(p.name for p in staged.iterdir()) == ["README.md", "best.pt", "manifest.json"]
    manifest = json.loads((staged / "manifest.json").read_text())
    assert manifest["run_name"] == "tiny-run"  # matched on the validation macro-F1
    assert manifest["metrics"]["test_macro_f1"] == pytest.approx(0.916201)
    assert manifest["cross_validation"]["n_folds"] == 2
    card = (staged / "README.md").read_text()
    assert "Educational project, not a medical device" in card
    assert "0.916" in card and "Patient-level split" in card and "1512427" in card
    everything = card + json.dumps(manifest) + capsys.readouterr().out
    assert FAKE_TOKEN not in everything


def test_push_requires_a_token(push_script, tiny_checkpoint, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        push_script.push(tiny_checkpoint, "u/m", "msg", api=mock.MagicMock())


def test_find_run_by_name_and_ambiguity(push_script, comparison_csv):
    comparison = push_script.load_comparison(comparison_csv)
    info = {"model_name": "custom_cnn", "best_val_macro_f1": 0.95}
    assert push_script.find_run(info, comparison, "other-run")["run"] == "other-run"
    assert push_script.find_run(info, comparison, None)["run"] == "other-run"
    assert push_script.find_run({**info, "best_val_macro_f1": 0.1}, comparison, None) is None
    with pytest.raises(ValueError):
        push_script.find_run(info, comparison, "missing-run")


# --- Space deployment ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def deploy_script() -> ModuleType:
    return load_module(REPO_ROOT / "scripts" / "deploy_space.py", "deploy_space")


def test_deploy_creates_space_sets_variables_and_mirrors(deploy_script, tmp_path):
    (tmp_path / "app.py").write_text("")
    api = mock.MagicMock()
    api.get_space_variables.return_value = {"MODEL_REVISION": object()}
    api.upload_folder.return_value = SimpleNamespace(oid="hubsha")
    oid = deploy_script.deploy(tmp_path, "u/s", "u/m", None, "0123456789abcdef", api=api)

    assert oid == "hubsha"
    kwargs = api.create_repo.call_args.kwargs
    assert kwargs["repo_type"] == "space" and kwargs["space_sdk"] == "gradio"
    assert kwargs["space_hardware"] == "cpu-basic" and kwargs["exist_ok"]
    api.add_space_variable.assert_called_once_with("u/s", "MODEL_REPO_ID", "u/m")
    api.delete_space_variable.assert_called_once_with("u/s", "MODEL_REVISION")
    upload = api.upload_folder.call_args.kwargs
    assert "0123456" in upload["commit_message"] and upload["delete_patterns"] == "*"


def test_deploy_pins_a_model_revision(deploy_script, tmp_path):
    (tmp_path / "app.py").write_text("")
    api = mock.MagicMock()
    deploy_script.deploy(tmp_path, "u/s", "u/m", "oldsha", "abc", api=api)
    api.add_space_variable.assert_any_call("u/s", "MODEL_REVISION", "oldsha")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def runtimes(*stages: tuple[str, str | None]) -> mock.MagicMock:
    api = mock.MagicMock()
    api.get_space_runtime.side_effect = [
        SimpleNamespace(stage=s, raw={"sha": sha} if sha else {}) for s, sha in stages
    ]
    return api


def test_wait_ignores_the_previous_build(deploy_script):
    api = runtimes(("RUNNING", "old"), ("BUILDING", "new"), ("RUNNING", "new"))
    deploy_script.wait_until_running("u/s", "new", api=api, clock=FakeClock())
    assert api.get_space_runtime.call_count == 3


def test_wait_without_sha_needs_a_restart_or_grace(deploy_script):
    api = runtimes(("RUNNING", None), ("APP_STARTING", None), ("RUNNING", None))
    deploy_script.wait_until_running("u/s", "new", api=api, clock=FakeClock())
    assert api.get_space_runtime.call_count == 3


def test_wait_fails_on_build_error_and_timeout(deploy_script):
    with pytest.raises(SystemExit, match="BUILD_ERROR"):
        deploy_script.wait_until_running(
            "u/s", "x", api=runtimes(("BUILD_ERROR", None)), clock=FakeClock()
        )
    api = mock.MagicMock()
    api.get_space_runtime.return_value = SimpleNamespace(stage="BUILDING", raw={})
    with pytest.raises(SystemExit, match="not running"):
        deploy_script.wait_until_running("u/s", "x", timeout=60, api=api, clock=FakeClock())


def test_smoke_test_checks_the_prediction(deploy_script, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", FAKE_TOKEN)
    good = {
        "label": "glioma",
        "confidences": [
            {"label": "glioma", "confidence": 0.9},
            {"label": "meningioma", "confidence": 0.06},
            {"label": "pituitary", "confidence": 0.04},
        ],
    }
    client = mock.MagicMock()
    client.predict.return_value = (good, "gradcam.webp")
    factory = mock.MagicMock(return_value=client)
    example = SPACE / "examples" / "2879.mat"
    assert deploy_script.smoke_test("u/s", example, client_factory=factory) == "glioma"
    factory.assert_called_once_with("u/s", token=FAKE_TOKEN)
    assert client.predict.call_args.kwargs["api_name"] == "/analyse"

    bad_sum = {**good, "confidences": [{**c, "confidence": 0.5} for c in good["confidences"]]}
    with pytest.raises(SystemExit, match="sum"):
        deploy_script.check_prediction((bad_sum, None))
    with pytest.raises(SystemExit, match="not one of"):
        deploy_script.check_prediction(({**good, "label": "cat"}, None))
