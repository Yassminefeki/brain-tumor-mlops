"""scripts/migrate_mlflow.py: copy runs between two local MLflow stores (no network)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def migrate_script():
    spec = importlib.util.spec_from_file_location(
        "migrate_mlflow", REPO_ROOT / "scripts" / "migrate_mlflow.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["migrate_mlflow"] = module
    spec.loader.exec_module(module)
    return module


def make_source(uri: str) -> None:
    client = MlflowClient(uri)
    exp = client.create_experiment("brain-tumor/resnet18")
    run = client.create_run(exp, run_name="resnet18-aug", tags={"model": "resnet18"})
    rid = run.info.run_id
    client.log_param(rid, "train.lr", "0.001")
    for epoch, f1 in enumerate([0.70, 0.85, 0.95], start=1):
        client.log_metric(rid, "val_macro_f1", f1, step=epoch)
    client.log_metric(rid, "test_macro_f1", 0.916)
    client.set_terminated(rid, "FINISHED")

    tune = client.create_experiment("brain-tumor/custom_cnn-tuning")
    parent = client.create_run(tune, run_name="custom_cnn-optuna")
    trial = client.create_run(
        tune,
        run_name="trial-0",
        tags={"mlflow.parentRunId": parent.info.run_id, "pruned": "true"},
    )
    client.set_terminated(trial.info.run_id, "FAILED")
    client.set_terminated(parent.info.run_id, "FINISHED")


def test_migrate_copies_runs_history_and_parents_once(migrate_script, tmp_path):
    source, target = f"sqlite:///{tmp_path / 'src.db'}", f"sqlite:///{tmp_path / 'dst.db'}"
    make_source(source)

    counts = migrate_script.migrate(source, target)
    assert counts == {"experiments": 2, "copied": 3, "skipped": 0}

    client = MlflowClient(target)
    exp = client.get_experiment_by_name("brain-tumor/resnet18")
    (run,) = client.search_runs([exp.experiment_id])
    assert run.info.run_name == "resnet18-aug" and run.info.status == "FINISHED"
    assert run.data.params == {"train.lr": "0.001"}
    assert run.data.tags["model"] == "resnet18"
    history = client.get_metric_history(run.info.run_id, "val_macro_f1")
    assert [(m.step, m.value) for m in history] == [(1, 0.70), (2, 0.85), (3, 0.95)]

    tune = client.get_experiment_by_name("brain-tumor/custom_cnn-tuning")
    runs = {r.info.run_name: r for r in client.search_runs([tune.experiment_id], run_view_type=3)}
    assert runs["trial-0"].info.status == "FAILED"
    assert runs["trial-0"].data.tags["mlflow.parentRunId"] == runs["custom_cnn-optuna"].info.run_id

    again = migrate_script.migrate(source, target)  # idempotent
    assert again == {"experiments": 2, "copied": 0, "skipped": 3}


def test_migrate_dry_run_writes_nothing(migrate_script, tmp_path):
    source, target = f"sqlite:///{tmp_path / 'src.db'}", f"sqlite:///{tmp_path / 'dst.db'}"
    make_source(source)
    assert migrate_script.migrate(source, target, dry_run=True)["copied"] == 3
    assert MlflowClient(target).get_experiment_by_name("brain-tumor/resnet18") is None


def test_migrate_refuses_same_store(migrate_script, tmp_path):
    uri = f"sqlite:///{tmp_path / 'one.db'}"
    with pytest.raises(SystemExit, match="same"):
        migrate_script.migrate(uri, uri)
