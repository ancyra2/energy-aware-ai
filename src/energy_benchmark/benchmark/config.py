"""Validated inference settings; YAML defaults with explicit CLI overrides."""
from dataclasses import MISSING, dataclass, fields
import math
from pathlib import Path
from typing import Any

import yaml

from energy_benchmark.models.registry import MODEL_NAMES


@dataclass(frozen=True)
class InferenceConfig:
    model: str
    batch_size: int
    channels: int
    height: int
    width: int
    dtype: str
    warmup: int
    iterations: int | None
    seed: int
    threads: int
    target_duration_s: float | None = None
    environment_label: str | None = None

    def __post_init__(self) -> None:
        if self.model not in MODEL_NAMES:
            raise ValueError(f"model must be one of {MODEL_NAMES}")
        for key in ("batch_size", "channels", "height", "width", "threads"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if (self.iterations is None) == (self.target_duration_s is None):
            raise ValueError("Specify exactly one of iterations or target_duration_s")
        if self.iterations is not None and (type(self.iterations) is not int or self.iterations <= 0):
            raise ValueError("iterations must be a positive integer")
        if self.target_duration_s is not None and (
            type(self.target_duration_s) not in (int, float)
            or not math.isfinite(self.target_duration_s) or self.target_duration_s <= 0
        ):
            raise ValueError("target_duration_s must be finite and positive")
        if self.environment_label is not None and (
            not isinstance(self.environment_label, str) or not self.environment_label.strip()
        ):
            raise ValueError("environment_label must be a nonempty string")
        if self.channels != 3:
            raise ValueError("The registered torchvision CNNs require channels=3")
        if self.dtype != "float32":
            raise ValueError("Only dtype=float32 is supported")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError("warmup must be an integer >= 0")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        return self.batch_size, self.channels, self.height, self.width


def load_inference_config(path: Path, overrides: dict[str, Any] | None = None) -> tuple[InferenceConfig, Path]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {path}") from exc
    if not isinstance(raw, dict) or set(raw) != {"inference", "output_directory"}:
        raise ValueError("Config requires exactly inference and output_directory")
    expected = {field.name for field in fields(InferenceConfig)}
    required = {field.name for field in fields(InferenceConfig) if field.default is MISSING}
    if (not isinstance(raw["inference"], dict) or not required <= set(raw["inference"])
            or set(raw["inference"]) - expected):
        raise ValueError(f"inference requires {sorted(required)}; allowed fields: {sorted(expected)}")
    values = dict(raw["inference"])
    if overrides:
        if set(overrides) - expected:
            raise ValueError("Unknown inference override")
        if overrides.get("iterations") is not None and overrides.get("target_duration_s") is not None:
            raise ValueError("iterations and target_duration_s cannot be combined")
        values.update({key: value for key, value in overrides.items() if value is not None})
        # Explicit CLI mode selection replaces the YAML default, never combines modes.
        if overrides.get("target_duration_s") is not None:
            values["iterations"] = None
        elif overrides.get("iterations") is not None:
            values["target_duration_s"] = None
    directory = raw["output_directory"]
    if not isinstance(directory, str) or not directory.strip():
        raise ValueError("output_directory must be a nonempty path")
    return InferenceConfig(**values), (path.resolve().parent / directory).resolve()
