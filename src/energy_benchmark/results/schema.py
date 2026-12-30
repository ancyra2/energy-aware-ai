"""Versioned result records for future JSON and CSV exporters."""
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from energy_benchmark.measurement.base import MeasurementReading
from energy_benchmark.telemetry.base import TelemetryCapability, TelemetrySample
from energy_benchmark.telemetry.system_info import SystemInfo


@dataclass(frozen=True)
class RepetitionResult:
    repetition_index: int
    completed_iterations: int
    duration_s: float
    measurements: tuple[MeasurementReading, ...] = ()
    telemetry: tuple[TelemetrySample, ...] = ()


@dataclass(frozen=True)
class BenchmarkResult:
    """UTC ISO-8601 start time, zero-based repetition indexes, explicit units.

    Store the effective YAML config as JSON-compatible config data. Host
    metadata should include OS, architecture, CPU, RAM and available devices;
    workload metadata should capture model, framework, precision and input shape.
    Failed runs carry an error; missing measurements remain None, never zero.
    CSV exporters should use separate run/repetition/measurement/telemetry
    tables joined by run_id and repetition_index to avoid losing nested data.
    """
    run_id: str
    started_at_utc: str
    status: Literal["completed", "failed"]
    config: dict[str, Any]
    host: dict[str, str]
    workload: dict[str, str]
    repetitions: tuple[RepetitionResult, ...] = ()
    error: str | None = None
    schema_version: str = field(default="1.1", init=False)

    def __post_init__(self) -> None:
        if self.status not in ("completed", "failed"):
            raise ValueError("Invalid result status")
        if self.status == "failed" and not self.error:
            raise ValueError("Failed runs require an error")
        if self.status == "completed" and self.error is not None:
            raise ValueError("Completed runs cannot have an error")

    def to_dict(self) -> dict[str, Any]:
        """Return the schema structure; no file is written."""
        return asdict(self)


@dataclass(frozen=True)
class TelemetryReport:
    """Diagnostic envelope, not a benchmark/energy result.

    Capabilities describe this snapshot. Static metadata is collected separately
    so repeated samplers need not re-read it. No persistence is performed.
    """
    snapshot: TelemetrySample
    capabilities: dict[str, TelemetryCapability]
    system_metadata: SystemInfo
    schema_version: str = field(default="1.0", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
