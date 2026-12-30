"""Explicit adapters for the registered operator panel; synthetic CPU FP32 only."""
from collections.abc import Callable
from dataclasses import dataclass
import operator
from typing import Any

import torch
from torch import nn


@dataclass
class PreparedOperation:
    invoke: Callable[[], torch.Tensor]
    reset: Callable[[], None]
    inputs: list[torch.Tensor]
    module: nn.Module | None
    inplace: bool


def resolve(value: Any, inputs: list[torch.Tensor]) -> Any:
    if isinstance(value, dict):
        if set(value) == {"input_index"}:
            return inputs[value["input_index"]]
        return {key: resolve(item, inputs) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item, inputs) for item in value]
    return value


def prepare_operation(descriptor: dict[str, Any], *, seed: int, device: str = "cpu") -> PreparedOperation:
    """Meta device is accepted only for allocation-free adapter tests.

    BN running mean/variance are initialized to zero/one, affine weights to
    one/zero; all other module initialization uses PyTorch defaults under seed.
    Constant operands use the same seeded normal distribution as other inputs.
    """
    if device not in ("cpu", "meta"):
        raise ValueError("Only CPU FP32 and meta validation are supported")
    operation = descriptor["operation"]
    constructors = {"Conv2d": nn.Conv2d, "Linear": nn.Linear, "BatchNorm2d": nn.BatchNorm2d,
                    "LayerNorm": nn.LayerNorm, "SiLU": nn.SiLU,
                    "AdaptiveAvgPool2d": nn.AdaptiveAvgPool2d}
    functions = {"_operator.add": operator.add, "_operator.mul": operator.mul, "torch.cat": torch.cat}
    config = descriptor["module_config"].copy()
    # Verified on pinned torchvision 0.29.0 constructors, explicit in protocol.
    if operation == "BatchNorm2d":
        config.update(affine=True, track_running_stats=True, momentum=0.1)
    if operation == "LayerNorm":
        config.update(elementwise_affine=True)
    if operation not in constructors and operation not in functions:
        raise ValueError(f"Unsupported operation: {operation}")
    inputs = []
    with torch.random.fork_rng(devices=[]), torch.device(device):
        torch.manual_seed(seed)
        module = constructors[operation](**config).eval() if operation in constructors else None
        for spec in descriptor["inputs"]:
            if len(spec["tensors"]) != 1:
                raise ValueError("Adapter requires one tensor per input reference")
            meta = spec["tensors"][0]
            if meta["dtype"] != "torch.float32":
                raise ValueError("Only float32 is supported")
            tensor = torch.empty_strided(meta["shape"], meta["stride"], dtype=torch.float32)
            tensor.normal_()
            inputs.append(tensor)
    args = resolve(descriptor["args"], inputs)
    kwargs = resolve(descriptor["kwargs"], inputs)
    call = module if module is not None else functions[operation]
    inplace = bool(config.get("inplace", False))
    originals = [tensor.clone(memory_format=torch.preserve_format) for tensor in inputs] if inplace else []

    def reset() -> None:
        for tensor, original in zip(inputs, originals, strict=inplace):
            tensor.copy_(original)

    def invoke() -> torch.Tensor:
        return call(*args, **kwargs)

    return PreparedOperation(invoke, reset, inputs, module, inplace)


def validate_output(output: torch.Tensor, descriptor: dict[str, Any]) -> dict[str, Any]:
    expected, = descriptor["outputs"]
    if list(output.shape) != expected["shape"] or str(output.dtype) != expected["dtype"]:
        raise ValueError("Output shape/dtype differs from the audited static descriptor")
    return {"shape": list(output.shape), "dtype": str(output.dtype), "stride": list(output.stride()),
            "static_expected_stride": expected["stride"],
            "stride_matches_meta_audit": list(output.stride()) == expected["stride"]}
