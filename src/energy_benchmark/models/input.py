"""Deterministic synthetic NCHW float32 CPU inputs, prepared outside timing."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


def create_input(shape: tuple[int, int, int, int], *, seed: int, dtype: str = "float32") -> "Tensor":
    if len(shape) != 4 or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError("shape must contain four positive integers (N, C, H, W)")
    if dtype != "float32":
        raise ValueError("Only float32 inputs are supported")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")
