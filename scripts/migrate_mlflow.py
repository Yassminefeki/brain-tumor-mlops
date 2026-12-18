"""Copy MLflow runs from one tracking server to another (e.g. local mlflow.db -> DagsHub).

Usage::

    # target = DagsHub's MLflow server; credentials from the environment (never on the command line)
    export MLFLOW_TRACKING_USERNAME=<dagshub user>
    read -s MLFLOW_TRACKING_PASSWORD && export MLFLOW_TRACKING_PASSWORD   # DagsHub token
    python scripts/migrate_mlflow.py --target https://dagshub.com/<user>/brain-tumor-mlops.mlflow

For every experiment of the source, the experiment of the same name is created on the target
if needed; each run is copied with its name, status, start/end times, parameters, tags and the
full history of every metric (per-epoch curves). Optuna trials keep their parent run.

Re-running is safe: a run already copied (tag ``migrated_from_run_id``) is skipped.
Artifacts (plots, checkpoints) are not copied: those of the Colab runs are on Google Drive and
in ``models/``; models registered in the source registry are not copied either.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterable
from typing import Any

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient

MIGRATED_TAG = "migrated_from_run_id"
PARENT_TAG = "mlflow.parentRunId"
BATCH = 900  # MLflow log_batch accepts at most 1000 entries per call


def chunks(items: list, size: int = BATCH) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def all_runs(client: MlflowClient, experiment_id: str) -> list[Any]:
    runs, token = [], None
    while True:
        page = client.search_runs(
            [experiment_id], run_view_type=3, max_results=1000, page_token=token
        )  # 3 = ViewType.ALL (active and deleted)
        runs.extend(page)
        token = page.token
        if not token:
            return runs


def parents_first(runs: list[Any]) -> list[Any]:
    """Runs without a parent first, so nested runs can point to their copied parent."""
    return sorted(runs, key=lambda r: PARENT_TAG in r.data.tags)


def ensure_experiment(target: MlflowClient, name: str, dry_run: bool) -> str | None:
    existing = target.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    return None if dry_run else target.create_experiment(name)


def already_copied(target: MlflowClient, experiment_id: str | None) -> dict[str, str]:
    """source run id -> target run id, for runs copied by an earlier migration."""
    if experiment_id is None:
        return {}
    copied = {}
    for run in all_runs(target, experiment_id):
        source_id = run.data.tags.get(MIGRATED_TAG)
        if source_id:
            copied[source_id] = run.info.run_id
    return copied


def copy_run(
    source: MlflowClient, target: MlflowClient, run: Any, experiment_id: str, parent: str | None
) -> str:
    tags = {k: v for k, v in run.data.tags.items() if k != PARENT_TAG}
    tags[MIGRATED_TAG] = run.info.run_id
    if parent:
        tags[PARENT_TAG] = parent
    new = target.create_run(
        experiment_id,
        start_time=run.info.start_time,
        tags=tags,
        run_name=run.info.run_name,
    )
    new_id = new.info.run_id
    params = [Param(k, v) for k, v in run.data.params.items()]
    metrics = [
        Metric(m.key, m.value, m.timestamp, m.step)
        for key in run.data.metrics
        for m in source.get_metric_history(run.info.run_id, key)
    ]
    for part in chunks(params, 100):  # params: at most 100 per call
        target.log_batch(new_id, params=part)
    for part in chunks(metrics):
        target.log_batch(new_id, metrics=part)
    target.log_batch(new_id, tags=[RunTag(MIGRATED_TAG, run.info.run_id)])
    target.set_terminated(new_id, status=run.info.status, end_time=run.info.end_time)
    return new_id


def migrate(source_uri: str, target_uri: str, dry_run: bool = False) -> dict[str, int]:
    if source_uri.rstrip("/") == target_uri.rstrip("/"):
        raise SystemExit("Source and target are the same tracking server.")
    source, target = MlflowClient(source_uri), MlflowClient(target_uri)
    counts = {"experiments": 0, "copied": 0, "skipped": 0}
    for experiment in source.search_experiments(view_type=3):
        runs = all_runs(source, experiment.experiment_id)
        if not runs:
            continue
        counts["experiments"] += 1
        experiment_id = ensure_experiment(target, experiment.name, dry_run)
        mapping = already_copied(target, experiment_id)
        for run in parents_first(runs):
            if run.info.run_id in mapping:
                counts["skipped"] += 1
                continue
            if dry_run:
                counts["copied"] += 1
                continue
            parent = mapping.get(run.data.tags.get(PARENT_TAG, ""))
            mapping[run.info.run_id] = copy_run(source, target, run, experiment_id, parent)
            counts["copied"] += 1
        print(f"{experiment.name}: {len(runs)} runs")
    verb = "would copy" if dry_run else "copied"
    print(
        f"{counts['experiments']} experiments, {verb} {counts['copied']} runs, "
        f"skipped {counts['skipped']} already there"
    )
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="sqlite:///mlflow.db")
    parser.add_argument("--target", default=os.environ.get("MLFLOW_TRACKING_URI") or None)
    parser.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    args = parser.parse_args(argv)
    if not args.target:
        raise SystemExit(
            "Give --target (or set MLFLOW_TRACKING_URI), e.g. the DagsHub .mlflow URL."
        )
    migrate(args.source, args.target, args.dry_run)


if __name__ == "__main__":
    main()
