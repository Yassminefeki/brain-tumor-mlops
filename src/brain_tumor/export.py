"""Export a checkpoint to ONNX for in-browser inference (static Hugging Face Space).

The exported graph takes the **preprocessed** slice (the output of
:func:`brain_tumor.data.preprocess.preprocess_image`: one channel, 224 × 224, values in [0, 1])
and returns:

* ``probs`` (1, K): softmax probabilities (no test-time augmentation, like the API);
* ``cam``   (1, K, h, w): the Grad-CAM map of every class, before ReLU and normalisation.

The 3-channel repeat and the ImageNet normalisation are inside the graph, so a client only has
to reproduce the intensity clipping, the min-max scaling and the resize.

Why Grad-CAM can live inside the graph: for ResNet and EfficientNet the Grad-CAM layer is
followed only by global average pooling and a linear classifier (dropout is off at
inference). The gradient of the class score ``y_c`` with respect to the activation map
``A_k(i, j)`` is therefore the constant ``W[c, k] / (h · w)``, so the Grad-CAM channel weights
are exactly ``W[c, k] / (h · w)`` and ``cam_c = Σ_k W[c, k] / (h · w) · A_k``. Applying ReLU,
bilinear upsampling and min-max normalisation to ``cam`` gives the same heat map as
:class:`brain_tumor.explain.gradcam.GradCAM` (checked by the tests).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from brain_tumor.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from brain_tumor.evaluate import load_checkpoint

SUPPORTED = ("resnet18", "resnet50", "efficientnet_b0")
OPSET = 17


class BrowserModel(nn.Module):
    """Preprocessed 1-channel slice -> (probabilities, per-class Grad-CAM maps)."""

    def __init__(self, model: nn.Module, name: str) -> None:
        super().__init__()
        if name not in SUPPORTED:
            raise ValueError(
                f"In-graph Grad-CAM needs GAP + linear head; supported: {SUPPORTED}, got {name!r}"
            )
        self.model, self.name = model.eval(), name
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        m = self.model
        if self.name.startswith("resnet"):
            x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            return m.layer4(m.layer3(m.layer2(m.layer1(x))))
        return m.features(x)  # efficientnet: Grad-CAM layer is features[-1]

    def linear(self) -> nn.Linear:
        head = self.model.fc if self.name.startswith("resnet") else self.model.classifier
        return [m for m in head.modules() if isinstance(m, nn.Linear)][-1]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        a = self.features(x)  # (1, C, h, w)
        fc = self.linear()
        logits = fc(a.mean(dim=(2, 3)))
        b, c, h, w = a.shape
        cam = (fc.weight @ a.reshape(c, h * w)).reshape(b, -1, h, w) / (h * w)
        return torch.softmax(logits, dim=1), cam


def export_onnx(checkpoint: str | Path, output: str | Path) -> dict[str, Any]:
    """Write ``output`` (ONNX) from ``checkpoint``; return what a client needs to use it."""
    model, ckpt = load_checkpoint(checkpoint, torch.device("cpu"))
    name, size = ckpt["model_name"], int(ckpt["image_size"])
    wrapper = BrowserModel(model, name).eval()
    example = torch.rand(1, 1, size, size)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (example,),
            str(output),
            input_names=["image"],
            output_names=["probs", "cam"],
            opset_version=OPSET,
            dynamo=False,
        )
    return {
        "file": output.name,
        "model_name": name,
        "input": {"name": "image", "shape": [1, 1, size, size], "range": [0.0, 1.0]},
        "outputs": {
            "probs": "softmax (1, K)",
            "cam": "Grad-CAM per class before ReLU (1, K, h, w)",
        },
        "class_names": list(ckpt["class_names"]),
        "image_size": size,
        "clip_percentiles": [float(v) for v in ckpt.get("clip_percentiles", (0.5, 99.5))],
        "opset": OPSET,
    }


def cam_heatmap(cam: np.ndarray, size: int) -> np.ndarray:
    """ReLU -> bilinear upsample (align_corners=False) -> min-max, like GradCAM.__call__."""
    t = torch.from_numpy(np.maximum(cam, 0)).float()[None, None]
    t = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    t = t[0, 0] - t.min()
    return (t / t.max() if t.max() > 0 else t).numpy()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export a checkpoint to ONNX (browser demo)")
    parser.add_argument("--checkpoint", default="models/best.pt")
    parser.add_argument("--output", default="models/model.onnx")
    args = parser.parse_args(argv)
    info = export_onnx(args.checkpoint, args.output)
    mb = Path(args.output).stat().st_size / 1024**2
    print(f"Exported {info['model_name']} to {args.output} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
