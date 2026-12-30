"""Strict YAML configuration loading without hardware access."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class BenchmarkConfig:
    warmup_iterations: int
    measured_iterations: int
    repetitions: int

    def __post_init__(self) -> None:
        for name, minimum in (("warmup_iterations", 0), ("measured_iterations", 1), ("repetitions", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"benchmark.{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class AppConfig:
    benchmark: BenchmarkConfig
    measurement_backend: str
    telemetry_metrics: tuple[str, ...]
    output_directory: Path
    output_formats: tuple[str, ...]
    log_level: str


def _mapping(value: Any, keys: set[str], section: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{section} must contain exactly: {', '.join(sorted(keys))}")
    return value


def _choices(value: Any, allowed: set[str], section: str) -> tuple[str, ...]:
    if (not isinstance(value, list) or not value
            or any(not isinstance(item, str) or item not in allowed for item in value)
            or len(value) != len(set(value))):
        raise ValueError(f"{section} must be a nonempty unique list from {sorted(allowed)}")
    return tuple(value)


def load_config(path: Path) -> AppConfig:
    """Resolve relative output paths against the configuration file's directory."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML configuration: {path}") from exc
    root = _mapping(raw, {"benchmark", "measurement", "telemetry", "results", "logging"}, "config")
    benchmark = _mapping(root["benchmark"], {"warmup_iterations", "measured_iterations", "repetitions"}, "benchmark")
    measurement = _mapping(root["measurement"], {"backend"}, "measurement")
    telemetry = _mapping(root["telemetry"], {"metrics"}, "telemetry")
    results = _mapping(root["results"], {"directory", "formats"}, "results")
    logging_config = _mapping(root["logging"], {"level"}, "logging")
    if measurement["backend"] != "pi_telemetry":
        raise ValueError("Only the pi_telemetry skeleton is registered")
    if logging_config["level"] not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ValueError("logging.level is invalid")
    if not isinstance(results["directory"], str) or not results["directory"].strip():
        raise ValueError("results.directory must be a nonempty path")
    return AppConfig(
        benchmark=BenchmarkConfig(**benchmark),
        measurement_backend=measurement["backend"],
        telemetry_metrics=_choices(telemetry["metrics"], {"cpu_temperature", "cpu_frequency", "cpu_utilization", "ram", "throttling"}, "telemetry.metrics"),
        output_directory=(path.resolve().parent / results["directory"]).resolve(),
        output_formats=_choices(results["formats"], {"json", "csv"}, "results.formats"),
        log_level=logging_config["level"],
    )
