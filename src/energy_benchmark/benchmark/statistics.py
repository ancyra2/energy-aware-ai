"""Latency statistics with explicit units and reproducible percentile rules."""
from dataclasses import dataclass
import math
import statistics


@dataclass(frozen=True)
class LatencyStatistics:
    wall_clock_measured_duration_s: float
    summed_inference_duration_s: float
    overhead_duration_s: float
    overhead_percentage: float
    mean_latency_ms: float
    median_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    stddev_latency_ms: float
    p95_latency_ms: float
    throughput_inferences_per_s: float
    throughput_samples_per_s: float


def summarize(latencies_ns: tuple[int, ...], total_duration_ns: int, batch_size: int) -> LatencyStatistics:
    """Population stddev; p95 uses linear interpolation at index (n-1)*0.95.

    One inference is one forward call on a batch. Throughput uses the measured
    loop wall time, which includes Python timing/list/output-release overhead.
    Latencies measure individual forward calls, excluding that loop overhead.
    Wall time is monotonic elapsed time, not UTC timestamp subtraction.
    Overhead = wall - summed; percentage uses wall as denominator. This is
    only the residual inside the measured loop, not total instrumentation or
    telemetry overhead. Subtract integer nanoseconds before converting units.
    """
    if not latencies_ns or any(type(value) is not int or value <= 0 for value in latencies_ns):
        raise ValueError("latencies must be nonempty positive integer nanoseconds")
    if type(total_duration_ns) is not int or total_duration_ns < sum(latencies_ns):
        raise ValueError("total duration must cover the sum of forward latencies")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    values = sorted(value / 1_000_000 for value in latencies_ns)
    index = (len(values) - 1) * 0.95
    lower, upper = math.floor(index), math.ceil(index)
    p95 = values[lower] + (values[upper] - values[lower]) * (index - lower)
    summed_ns = sum(latencies_ns)
    overhead_ns = total_duration_ns - summed_ns
    duration = total_duration_ns / 1_000_000_000
    throughput = len(values) / duration
    return LatencyStatistics(
        wall_clock_measured_duration_s=duration,
        summed_inference_duration_s=summed_ns / 1_000_000_000,
        overhead_duration_s=overhead_ns / 1_000_000_000,
        overhead_percentage=100.0 * overhead_ns / total_duration_ns,
        mean_latency_ms=statistics.mean(values), median_latency_ms=statistics.median(values),
        min_latency_ms=values[0], max_latency_ms=values[-1],
        stddev_latency_ms=statistics.pstdev(values), p95_latency_ms=p95,
        throughput_inferences_per_s=throughput, throughput_samples_per_s=throughput * batch_size,
    )
