"""CPU performance results; deliberately no energy/power fields."""
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from energy_benchmark.benchmark.statistics import LatencyStatistics
from energy_benchmark.telemetry.base import TelemetryCapability, TelemetrySample


@dataclass(frozen=True)
class RuntimeMetadata:
    """Single serialized source for effective workload, framework and host metadata."""
    python_version: str
    torch_version: str
    torchvision_version: str
    architecture: str
    cpu_model: str | None
    logical_cpu_count: int | None
    physical_core_count: int | None
    os: str | None
    os_version: str | None
    kernel: str
    model_name: str
    input_shape: tuple[int, int, int, int]
    dtype: str
    batch_size: int
    warmup_iterations: int
    measured_iterations: int
    seed: int
    torch_num_threads: int
    torch_num_interop_threads: int
    parameter_count: int
    measurement_mode: Literal["iterations", "duration"] = "iterations"
    requested_iterations: int | None = None
    target_duration_s: float | None = None
    environment_label: str | None = None
    pilot_id: str | None = None
    repeat_index: int | None = None
    execution_round: int | None = None
    sequence_index: int | None = None
    hostname: str | None = None
    system_unavailable_reasons: dict[str, str] = field(default_factory=dict)
    device: str = "cpu"
    weights: str | None = None
    input_distribution: str = "standard_normal"
    timing_clock: str = "perf_counter_ns"


@dataclass(frozen=True)
class CooldownRecord:
    cooldown_duration_actual_s: float
    cooldown_start_temperature_c: float | None
    cooldown_end_temperature_c: float | None
    cooldown_threshold_c: float | None
    cooldown_threshold_met: bool | None
    poll_count: int
    timed_out: bool = False


@dataclass(frozen=True)
class PhasedTelemetry:
    phase: Literal["before_benchmark", "before_cooldown", "before_warmup", "cooldown_last_check", "after_warmup", "after_measured"]
    snapshot: TelemetrySample
    capabilities: dict[str, TelemetryCapability]


@dataclass(frozen=True)
class InferenceResult:
    run_id: str
    started_at_utc: str
    runtime_metadata: RuntimeMetadata
    statistics: LatencyStatistics
    latencies_ns: tuple[int, ...]
    telemetry: tuple[PhasedTelemetry, ...]
    cooldown: CooldownRecord | None = None
    status: str = field(default="completed", init=False)
    schema_version: str = field(default="2.3", init=False)
    result_type: str = field(default="pytorch_cpu_inference", init=False)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.cooldown is not None:
            result["thermal_quality"] = thermal_quality(self.telemetry, self.cooldown.cooldown_threshold_c)
        return result


def thermal_quality(telemetry: tuple[PhasedTelemetry, ...], threshold: float | None) -> dict[str, Any]:
    """Diagnostic only; never filters timings or changes gate decisions."""
    phases = {item.phase: item.snapshot.cpu_temperature_c for item in telemetry}
    before, after, end = (phases.get(key) for key in ("before_warmup", "after_warmup", "after_measured"))
    # An explicit hot gate abort is false; a missing phase/sensor stays unknown.
    checked = before if before is not None else phases.get("cooldown_last_check")
    met = checked <= threshold if checked is not None and threshold is not None else None

    def delta(start: float | None, finish: float | None) -> float | None:
        return finish - start if start is not None and finish is not None else None

    return {
        "temperature_before_cooldown_c": phases.get("before_cooldown"),
        "temperature_before_warmup_c": before,
        "temperature_after_warmup_c": after,
        "temperature_after_measured_c": end,
        "thermal_start_condition_met": met,
        "warmup_temperature_delta_c": delta(before, after),
        "measured_temperature_delta_c": delta(after, end),
        "total_temperature_delta_c": delta(before, end),
    }
