"""Deployment to Hugging Face: ONNX export, in-browser preprocessing, Space, upload scripts.

No test touches the network: huggingface_hub is mocked and the checkpoints are small models
written on the fly. The JavaScript of the page (space/preprocess.js) is run with Node.js and
compared with the Python pipeline; those tests are skipped when Node.js is not installed.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import h5py
import numpy as np
import pytest
import yaml

from brain_tumor.config import apply_overrides, load_params
from brain_tumor.data.mat_io import read_mat
from brain_tumor.data.preprocess import preprocess_image
from brain_tumor.models.factory import build_model
from brain_tumor.train import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
SPACE = REPO_ROOT / "space"
EXAMPLES = {132: "meningioma", 2879: "glioma", 1217: "pituitary"}
FAKE_TOKEN = "hf_FAKE_TOKEN_never_printed"
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def node(request: dict) -> dict:
    result = subprocess.run(
        ["node", str(REPO_ROOT / "scripts" / "preprocess_cli.mjs")],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def node_preprocess(image: np.ndarray, size: int = 224) -> np.ndarray:
    request = {
        "image": {
            "data": image.astype(float).flatten().tolist(),
            "height": image.shape[0],
            "width": image.shape[1],
        },
        "size": size,
        "clip": [0.5, 99.5],
    }
    return np.array(node(request)["preprocessed"]).reshape(size, size)


def checkpoint(tmp: Path, overrides: dict) -> Path:
    cfg = apply_overrides(load_params(REPO_ROOT / "params.yaml"), overrides)
    extra = {"best_epoch": 3, "best_val_macro_f1": 0.957434}
    return save_checkpoint(tmp / "best.pt", build_model(cfg), cfg, extra)


@pytest.fixture(scope="module")
def resnet_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Untrained ResNet-18 on 64 × 64 inputs (2 × 2 Grad-CAM maps): fast, same graph."""
    overrides = {
        "train.model": "resnet18",
        "models.pretrained.weights": "none",
        "preprocess.image_size": 64,
    }
    return checkpoint(tmp_path_factory.mktemp("resnet"), overrides)


@pytest.fixture(scope="module")
def cnn_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    overrides = {
        "train.model": "custom_cnn",
        "models.custom_cnn.filters": [4, 8],
        "models.custom_cnn.dense_units": 8,
        "preprocess.image_size": 32,
    }
    return checkpoint(tmp_path_factory.mktemp("cnn"), overrides)


# --- Space configuration -------------------------------------------------------------------


def front_matter(readme: Path) -> dict:
    match = re.match(r"^---\n(.*?)\n---\n", readme.read_text(encoding="utf-8"), re.S)
    assert match, f"{readme} has no YAML front matter"
    return yaml.safe_load(match.group(1))


def test_space_is_static_and_complete():
    meta = front_matter(SPACE / "README.md")
    assert meta["sdk"] == "static"  # free on Hugging Face (Gradio/Docker Spaces need PRO)
    assert meta["app_file"] == "index.html"
    assert len(meta["short_description"]) <= 60  # Hugging Face limit
    for key in ("title", "emoji", "colorFrom", "colorTo", "license", "pinned"):
        assert key in meta, key
    for name in ("index.html", "app.js", "preprocess.js", "style.css", "config.json"):
        assert (SPACE / name).exists(), name
    assert not list(SPACE.glob("*.py")), "a static Space runs no Python"
    html = (SPACE / "index.html").read_text()
    assert "not a medical device" in html and 'src="app.js"' in html


def test_space_config_names_a_model():
    config = json.loads((SPACE / "config.json").read_text())
    assert re.fullmatch(r"[\w.-]+/[\w.-]+", config["model_repo_id"])
    assert config["model_revision"]


def test_example_files_are_small_and_readable():
    for image_id, label in EXAMPLES.items():
        path = SPACE / "examples" / f"{image_id}.mat"
        assert path.stat().st_size < 2 * 1024 * 1024  # pre-commit blocks bigger files
        assert read_mat(path).label == ("meningioma", "glioma", "pituitary").index(label)


# --- Browser preprocessing = Python preprocessing ------------------------------------------


@needs_node
@pytest.mark.parametrize("image_id", sorted(EXAMPLES))
def test_js_reads_mat_and_preprocesses_like_python(image_id):
    path = SPACE / "examples" / f"{image_id}.mat"
    with h5py.File(path, "r") as f:
        stored = np.array(f["cjdata/image"])  # what h5wasm gives the page
    image = read_mat(path).image
    out = node({"matlab": {"values": stored.flatten().tolist(), "shape": list(stored.shape)}})
    decoded = np.array(out["matlab"]["data"]).reshape(out["matlab"]["height"], -1)
    assert np.array_equal(decoded, image)  # MATLAB column-major transpose
    np.testing.assert_allclose(node_preprocess(image), preprocess_image(image, 224), atol=1e-6)


@needs_node
@pytest.mark.parametrize(
    "shape",
    [(256, 256), (150, 150), (300, 200), (230, 100), (600, 400), (200, 300), (224, 224)],
)
def test_js_resizes_like_opencv(shape):
    """Every resize path: area (shrink), bilinear (enlarge) and OpenCV's mixed case."""
    image = np.random.default_rng(sum(shape)).normal(300, 80, shape)
    np.testing.assert_allclose(node_preprocess(image), preprocess_image(image, 224), atol=1e-6)


@needs_node
def test_js_gradcam_colours_and_gray_match_python():
    from matplotlib import colormaps
    from PIL import Image

    from brain_tumor.export import cam_heatmap

    rng = np.random.default_rng(0)
    cam = rng.normal(0, 1, (7, 7))
    out = node({"cam": {"data": cam.flatten().tolist(), "h": 7, "w": 7}, "size": 224})
    heat = np.array(out["heatmap"]).reshape(224, 224)
    np.testing.assert_allclose(heat, cam_heatmap(cam, 224), atol=1e-6)

    xs = np.linspace(0, 1, 57)
    jet = np.array(node({"jet": xs.tolist()})["jet"])
    np.testing.assert_allclose(jet, colormaps["jet"](xs)[:, :3], atol=1e-9)

    rgb = rng.integers(0, 256, (5, 7, 3), dtype=np.uint8)
    rgba = np.dstack([rgb, np.full((5, 7), 255, np.uint8)])
    gray = node({"rgba": {"data": rgba.flatten().tolist(), "height": 5, "width": 7}})["gray"]
    expected = np.asarray(Image.fromarray(rgb).convert("L"))
    assert np.array_equal(np.array(gray).reshape(5, 7), expected)


# --- ONNX export ---------------------------------------------------------------------------


def test_onnx_export_matches_predictor_and_gradcam(resnet_checkpoint, tmp_path):
    ort = pytest.importorskip("onnxruntime")
    from brain_tumor.explain.gradcam import GradCAM
    from brain_tumor.export import cam_heatmap, export_onnx
    from brain_tumor.inference import Predictor
    from brain_tumor.models.factory import gradcam_target

    meta = export_onnx(resnet_checkpoint, tmp_path / "model.onnx")
    assert meta["file"] == "model.onnx" and meta["image_size"] == 64
    session = ort.InferenceSession(str(tmp_path / "model.onnx"))
    predictor = Predictor(resnet_checkpoint)
    image = read_mat(SPACE / "examples" / "2879.mat").image
    clean, x = predictor.prepare(image)
    probs, cam = session.run(None, {"image": clean[None, None].astype(np.float32)})

    expected = np.array(list(predictor.predict(image)["probabilities"].values()))
    np.testing.assert_allclose(probs[0], expected, atol=1e-5)
    with GradCAM(predictor.model, gradcam_target(predictor.model, "resnet18")) as gradcam:
        heat, cls = gradcam(x)
    assert int(probs.argmax()) == cls
    np.testing.assert_allclose(cam_heatmap(cam[0, cls], 64), heat, atol=1e-4)


def test_onnx_export_refuses_models_without_linear_head(cnn_checkpoint, tmp_path):
    from brain_tumor.export import export_onnx

    with pytest.raises(ValueError, match="Grad-CAM"):
        export_onnx(cnn_checkpoint, tmp_path / "model.onnx")


# --- Build ---------------------------------------------------------------------------------


def test_build_space_assembles_the_upload(tmp_path):
    out = tmp_path / "space"
    subprocess.run(["bash", str(REPO_ROOT / "scripts" / "build_space.sh"), str(out)], check=True)
    for rel in ("index.html", "app.js", "preprocess.js", "style.css", "config.json", "README.md"):
        assert (out / rel).exists(), rel
    assert (out / "examples" / "2879.mat").exists()
    assert not list(out.rglob("*.pt")) and not list(out.rglob("*.onnx"))  # model: Hub only
    assert not list(out.rglob("*.py"))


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
        "tiny-run,resnet18,split,0.957434,0.921429,0.916201,0.93,0.95,0.88,1000,2.5,2.3",
        "other-run,resnet18,split,0.95,0.895,0.888,0.95,0.95,0.76,1000,2.7,1.6",
        "tiny-fold0,resnet18,split,0.9,0.93,0.925,0.9,0.9,0.9,1000,2.4,2.5",
        "tiny-fold1,resnet18,split,0.9,0.92,0.917,0.9,0.9,0.9,1000,2.4,2.5",
    ]
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def fake_api(staged: Path) -> mock.MagicMock:
    def upload(**kwargs):
        shutil.copytree(kwargs["folder_path"], staged)
        return SimpleNamespace(commit_url="https://huggingface.co/u/m/commit/1", oid="1")

    api = mock.MagicMock()
    api.upload_folder.side_effect = upload
    return api


def test_push_uploads_checkpoint_onnx_card_and_manifest(
    push_script, resnet_checkpoint, comparison_csv, tmp_path, capsys
):
    pytest.importorskip("onnx")
    staged = tmp_path / "staged"
    api = fake_api(staged)
    push_script.push(
        resnet_checkpoint, "u/m", "msg", comparison_csv=comparison_csv, token=FAKE_TOKEN, api=api
    )

    api.create_repo.assert_called_once_with(repo_id="u/m", repo_type="model", exist_ok=True)
    names = sorted(p.name for p in staged.iterdir())
    assert names == ["README.md", "best.pt", "manifest.json", "model.json", "model.onnx"]
    manifest = json.loads((staged / "manifest.json").read_text())
    assert manifest["run_name"] == "tiny-run"  # matched on the validation macro-F1
    assert manifest["metrics"]["test_macro_f1"] == pytest.approx(0.916201)
    assert manifest["cross_validation"]["n_folds"] == 2
    model_json = json.loads((staged / "model.json").read_text())
    assert model_json["class_names"] == ["meningioma", "glioma", "pituitary"]
    assert model_json["run_name"] == "tiny-run" and model_json["image_size"] == 64
    card = (staged / "README.md").read_text()
    assert "Educational project, not a medical device" in card
    assert "0.916" in card and "Patient-level split" in card and "1512427" in card
    everything = card + json.dumps(manifest) + json.dumps(model_json) + capsys.readouterr().out
    assert FAKE_TOKEN not in everything


def test_push_needs_onnx_compatible_model_or_no_onnx(push_script, cnn_checkpoint, tmp_path):
    with pytest.raises(SystemExit, match="--no-onnx"):
        push_script.push(cnn_checkpoint, "u/m", "msg", token=FAKE_TOKEN, api=mock.MagicMock())
    staged = tmp_path / "staged"
    push_script.push(
        cnn_checkpoint, "u/m", "msg", token=FAKE_TOKEN, api=fake_api(staged), onnx=False
    )
    assert sorted(p.name for p in staged.iterdir()) == ["README.md", "best.pt", "manifest.json"]


def test_push_requires_a_token(push_script, resnet_checkpoint, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        push_script.push(resnet_checkpoint, "u/m", "msg", api=mock.MagicMock())


def test_find_run_by_name_and_ambiguity(push_script, comparison_csv):
    comparison = push_script.load_comparison(comparison_csv)
    info = {"model_name": "resnet18", "best_val_macro_f1": 0.95}
    assert push_script.find_run(info, comparison, "other-run")["run"] == "other-run"
    assert push_script.find_run(info, comparison, None)["run"] == "other-run"
    assert push_script.find_run({**info, "best_val_macro_f1": 0.1}, comparison, None) is None
    with pytest.raises(ValueError):
        push_script.find_run(info, comparison, "missing-run")


# --- Space deployment ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def deploy_script() -> ModuleType:
    return load_module(REPO_ROOT / "scripts" / "deploy_space.py", "deploy_space")


def test_deploy_creates_static_space_writes_config_and_mirrors(deploy_script, tmp_path):
    (tmp_path / "index.html").write_text("")
    api = mock.MagicMock()
    api.file_exists.return_value = True
    api.upload_folder.return_value = SimpleNamespace(oid="hubsha")
    oid = deploy_script.deploy(tmp_path, "u/s", "u/m", None, "0123456789abcdef", api=api)

    assert oid == "hubsha"
    kwargs = api.create_repo.call_args.kwargs
    assert kwargs["repo_type"] == "space" and kwargs["space_sdk"] == "static"
    assert kwargs["exist_ok"] and not kwargs["private"]
    config = json.loads((tmp_path / "config.json").read_text())
    assert config == {"model_repo_id": "u/m", "model_revision": "main"}
    upload = api.upload_folder.call_args.kwargs
    assert "0123456" in upload["commit_message"] and upload["delete_patterns"] == "*"


def test_deploy_pins_a_model_revision(deploy_script, tmp_path):
    (tmp_path / "index.html").write_text("")
    api = mock.MagicMock()
    api.file_exists.return_value = True
    deploy_script.deploy(tmp_path, "u/s", "u/m", "oldsha", "abc", api=api)
    api.file_exists.assert_any_call("u/m", "model.onnx", revision="oldsha")
    assert json.loads((tmp_path / "config.json").read_text())["model_revision"] == "oldsha"


def test_deploy_stops_when_the_model_is_not_on_the_hub(deploy_script, tmp_path):
    (tmp_path / "index.html").write_text("")
    api = mock.MagicMock()
    api.file_exists.return_value = False
    with pytest.raises(SystemExit, match="make push-model"):
        deploy_script.deploy(tmp_path, "u/s", "u/m", None, "abc", api=api)
    api.upload_folder.assert_not_called()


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


def test_wait_ignores_the_previous_version(deploy_script):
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


def test_check_prediction_and_page(deploy_script):
    classes = ["meningioma", "glioma", "pituitary"]
    probs = {"meningioma": 0.06, "glioma": 0.9, "pituitary": 0.04}
    good = {"label": "glioma", "probabilities": probs}
    assert deploy_script.check_prediction(good, classes) == "glioma"
    with pytest.raises(SystemExit, match="sum"):
        deploy_script.check_prediction(
            {**good, "probabilities": dict.fromkeys(classes, 0.5)}, classes
        )
    with pytest.raises(SystemExit, match="not one of"):
        deploy_script.check_prediction({**good, "label": "cat"}, classes)

    html = (SPACE / "index.html").read_text()
    config = {"model_repo_id": "u/m", "model_revision": "main"}
    deploy_script.check_page(html, config, config)
    with pytest.raises(SystemExit, match="title"):
        deploy_script.check_page("<html></html>", config, config)
    with pytest.raises(SystemExit, match="model_revision"):
        deploy_script.check_page(html, config, {**config, "model_revision": "abc"})


@needs_node
def test_smoke_test_end_to_end_without_network(deploy_script, resnet_checkpoint, tmp_path):
    """Page + config from a fake Space, model from a fake Hub, preprocessing in Node.js."""
    pytest.importorskip("onnxruntime")
    from brain_tumor.export import export_onnx

    meta = export_onnx(resnet_checkpoint, tmp_path / "model.onnx")
    (tmp_path / "model.json").write_text(json.dumps(meta))
    config = {"model_repo_id": "u/m", "model_revision": "main"}
    served = {
        "https://u-s.static.hf.space/config.json": json.dumps(config).encode(),
        "https://u-s.static.hf.space/index.html": (SPACE / "index.html").read_bytes(),
    }
    api = mock.MagicMock()
    api.space_info.return_value = SimpleNamespace(host="https://u-s.static.hf.space")

    def fake_download(repo, filename, revision=None):
        assert (repo, revision) == ("u/m", "main")
        return str(tmp_path / filename)

    with mock.patch("huggingface_hub.hf_hub_download", side_effect=fake_download):
        label = deploy_script.smoke_test(
            "u/s", SPACE / "examples" / "2879.mat", api=api, fetcher=served.__getitem__
        )
    assert label in ("meningioma", "glioma", "pituitary")
