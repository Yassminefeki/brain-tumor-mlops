"""Hugging Face Space entry point: the Gradio demo of the repository, model from the Hub.

The Space is assembled by ``scripts/build_space.sh`` (this file + ``src/`` + ``api/`` +
``params.yaml`` + ``examples/``) and uploaded by the ``deploy-space`` workflow.

Environment variables (Space settings → Variables, or set by the deploy workflow):

* ``MODEL_REPO_ID``    Hub model repository (default ``yesm1f/brain-tumor-resnet18``);
* ``MODEL_REVISION``   optional Hub commit / tag / branch, to pin or roll back the model;
* ``MODEL_CHECKPOINT`` path of a local checkpoint: when set, nothing is downloaded.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_REPO_ID = "yesm1f/brain-tumor-resnet18"
CHECKPOINT_FILE = "best.pt"

# Make the copied packages importable: src/brain_tumor and api/.
for path in (HERE / "src", HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def resolve_checkpoint() -> str:
    """Path of the checkpoint to serve; downloads it from the Hub unless MODEL_CHECKPOINT is set."""
    local = os.environ.get("MODEL_CHECKPOINT")
    if local:
        return local
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=os.environ.get("MODEL_REPO_ID") or DEFAULT_MODEL_REPO_ID,
        filename=CHECKPOINT_FILE,
        revision=os.environ.get("MODEL_REVISION") or None,
    )
    os.environ["MODEL_CHECKPOINT"] = path  # read by api.gradio_app at import
    return path


resolve_checkpoint()

from api.gradio_app import demo  # noqa: E402  (needs MODEL_CHECKPOINT set first)

if __name__ == "__main__":
    demo.launch()
