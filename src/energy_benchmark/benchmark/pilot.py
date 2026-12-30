"""Sequential independent inference runs with passive cooldown outside timing."""
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
import logging
import math
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from energy_benchmark.benchmark.config import InferenceConfig
from energy_benchmark.models.registry import MODEL_NAMES
from energy_benchmark.results.inference import InferenceResult
from energy_benchmark.results.pilot import summarize_models
from energy_benchmark.results.writer import write_document, write_json
from energy_benchmark.telemetry.base import TelemetryProvider
from energy_benchmark.telemetry.system_info import SystemInfo

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PilotOptions:
    models: tuple[str, ...]
    repeats: int = 1
    cooldown_seconds: float = 0

    def __post_init__(self) -> None:
        if (not self.models or any(model not in MODEL_NAMES for model in self.models)
                or len(set(self.models)) != len(self.models)):
            raise ValueError(f"models must be a nonempty unique selection from {MODEL_NAMES}")
        if type(self.repeats) is not int or self.repeats <= 0:
            raise ValueError("repeats must be a positive integer")
        if (type(self.cooldown_seconds) not in (int, float)
                or not math.isfinite(self.cooldown_seconds) or self.cooldown_seconds < 0):
            raise ValueError("cooldown_seconds must be finite and nonnegative")


def run_pilot(
    config: InferenceConfig, options: PilotOptions, directory: Path, *,
    run_once: Callable[[InferenceConfig, TelemetryProvider, SystemInfo], InferenceResult],
    provider_factory: Callable[[], TelemetryProvider], system_metadata: SystemInfo,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], Path]:
    """Model-major order. New model/input (via run_once) and provider each repeat.

    No cooldown before the first or after the last run; sleep at every run
    boundary, including model transitions. No convergence/cooling policy.
    Completed files survive failure; write a partial summary then re-raise.
    """
    pilot_id = uuid4().hex
    started = datetime.now(UTC).isoformat()
    runs: list[tuple[InferenceResult, Path]] = []

    def finish(status: str, error: str | None = None) -> tuple[dict[str, Any], Path]:
        effective_config = asdict(config)
        effective_config.pop("model")  # Selected models are defined once in options.
        document = {
            "schema_version": "1.0", "result_type": "performance_pilot_v1",
            "pilot_id": pilot_id, "started_at_utc": started, "status": status, "error": error,
            "environment_label": config.environment_label,
            "options": asdict(options),
            "inference_config": {key: value for key, value in effective_config.items() if key != "environment_label"},
            "completed_run_count": len(runs),
            "definitions": {
                "statistics": "Forward latencies pooled across repeats; throughput uses summed measured wall time.",
                "run_mean_latency_cv_percent": "100 * sample stddev(ddof=1) / mean of repeat mean latencies; null for fewer than 2 repeats.",
                "boundaries": "start=after_warmup; end=after_measured. CPU frequency snapshots are not measured-interval time averages.",
                "cpu_utilization": "Host-wide utilization between successive telemetry reads, not inference-only utilization.",
                "cooldown": "Passive sleep between all adjacent runs, including model transitions; no active cooling control.",
            },
            "models": summarize_models(runs),
        }
        path = write_document(document, directory, started, "pilot_summary")
        logger.info("Pilot %s summary: %s", status, path)
        return document, path

    try:
        for model in options.models:
            for index in range(1, options.repeats + 1):
                if runs and options.cooldown_seconds:
                    logger.info("Passive cooldown: %s seconds", options.cooldown_seconds)
                    sleep(options.cooldown_seconds)
                logger.info("Pilot model=%s repeat=%d/%d", model, index, options.repeats)
                provider = provider_factory()
                try:
                    result = run_once(replace(config, model=model), provider, system_metadata)
                finally:
                    provider.close()
                result = replace(result, runtime_metadata=replace(
                    result.runtime_metadata, pilot_id=pilot_id, repeat_index=index,
                    environment_label=config.environment_label,
                ))
                path = write_json(result, directory)
                runs.append((result, path))
    except (Exception, KeyboardInterrupt) as exc:
        finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", f"{type(exc).__name__}: {exc}")
        raise
    return finish("completed")
