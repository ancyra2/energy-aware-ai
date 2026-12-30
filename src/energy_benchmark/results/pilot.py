"""Performance Pilot v1 aggregation; boundary observations are not time averages."""
from dataclasses import asdict
from pathlib import Path
import statistics
from typing import Any

from energy_benchmark.benchmark.statistics import summarize
from energy_benchmark.results.inference import InferenceResult
from energy_benchmark.telemetry.base import TelemetrySample


def mean_latency_cv_percent(means_ms: list[float]) -> float | None:
    """Sample standard deviation / mean * 100; undefined with fewer than 2 runs."""
    if len(means_ms) < 2:
        return None
    mean = statistics.mean(means_ms)
    return 100.0 * statistics.stdev(means_ms) / mean if mean > 0 else None


def _boundary(sample: TelemetrySample) -> dict[str, Any]:
    return {key: getattr(sample, key) for key in (
        "cpu_temperature_c", "cpu_frequency_hz", "cpu_governor", "cpu_utilization_percent",
        "ram_used_bytes", "ram_total_bytes", "ram_available_bytes", "ram_usage_percent",
    )}


def summarize_models(runs: list[tuple[InferenceResult, Path]]) -> dict[str, Any]:
    """Pool forward latencies; weight throughput by total measured wall time.

    Keep per-repeat boundaries, including nulls, rather than inventing a thermal
    or frequency average. Full capabilities remain in the linked run JSONs.
    """
    groups: dict[str, list[tuple[InferenceResult, Path]]] = {}
    for result, path in runs:
        groups.setdefault(result.runtime_metadata.model_name, []).append((result, path))
    summary = {}
    for model, entries in groups.items():
        latencies = tuple(value for result, _ in entries for value in result.latencies_ns)
        wall_ns = sum(round(result.statistics.wall_clock_measured_duration_s * 1e9) for result, _ in entries)
        batch_sizes = {result.runtime_metadata.batch_size for result, _ in entries}
        if len(batch_sizes) != 1:
            raise ValueError("Cannot aggregate different batch sizes within a model")
        repeats = []
        for result, path in entries:
            phases = {item.phase: item.snapshot for item in result.telemetry}
            start, end = phases["after_warmup"], phases["after_measured"]
            delta = (end.cpu_temperature_c - start.cpu_temperature_c
                     if start.cpu_temperature_c is not None and end.cpu_temperature_c is not None else None)
            repeats.append({
                "run_id": result.run_id, "result_file": str(path.resolve()),
                "repeat_index": result.runtime_metadata.repeat_index,
                "actual_measured_iterations": result.runtime_metadata.measured_iterations,
                "statistics": asdict(result.statistics),
                "start": _boundary(start), "end": _boundary(end), "temperature_delta_c": delta,
            })
        summary[model] = {
            "repeat_count": len(entries),
            "actual_measured_iterations": [result.runtime_metadata.measured_iterations for result, _ in entries],
            "total_measured_iterations": len(latencies),
            "statistics": asdict(summarize(latencies, wall_ns, batch_sizes.pop())),
            "run_mean_latency_cv_percent": mean_latency_cv_percent([
                result.statistics.mean_latency_ms for result, _ in entries
            ]),
            "repeats": repeats,
        }
    return summary
