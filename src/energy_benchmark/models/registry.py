"""Explicit torchvision CNN registry; framework imports are lazy."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn

MODEL_NAMES = ("resnet18", "resnet50", "mobilenet_v3_small", "efficientnet_b0")


def create_model(name: str, *, weights: str | None = None) -> "nn.Module":
    """Build on CPU with random weights; a future resolver can handle weight IDs.

    Reject weight requests explicitly in this stage so no constructor can
    trigger a pretrained download. Keep this policy outside benchmark timing.
    """
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
    if weights is not None:
        raise ValueError("Pretrained weights are not enabled; use weights=None")
    from torchvision import models

    return models.get_model(name, weights=None)
