"""Bounded, latency-only operation timing; no model fitting or energy observer."""
from collections.abc import Callable
from dataclasses import dataclass
import math
import random
import statistics
import time
from typing import Any


@dataclass(frozen=True)
class OperationTimingConfig:
    warmup_calls: int = 10
    target_timed_s: float = 1.0
    measured_wall_timeout_s: float = 60.0
    max_calls: int = 1_000_000
    control_calls: int = 1000

    def __post_init__(self) -> None:
        for name in ("warmup_calls", "max_calls", "control_calls"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "warmup_calls" else 1):
                raise ValueError(f"{name} must be an integer in its valid range")
        for name in ("target_timed_s", "measured_wall_timeout_s"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.measured_wall_timeout_s <= self.target_timed_s:
            raise ValueError("wall timeout must exceed accumulated timed target")


def execution_order(case_ids: list[str], repeats: int, seed: int) -> list[dict[str, Any]]:
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("case IDs must be nonempty and unique")
    if type(repeats) is not int or repeats < 1 or type(seed) is not int:
        raise ValueError("repeats must be positive and order seed must be an integer")
    rng = random.Random(seed)
    result = []
    for round_index in range(1, repeats + 1):
        order = case_ids.copy()
        rng.shuffle(order)
        for case_id in order:
            result.append(dict(case_id=case_id, round=round_index,
                               repeat_index=round_index, sequence_index=len(result) + 1))
    return result


def latency_statistics(samples_ns: list[int]) -> dict[str, float | int]:
    if not samples_ns or any(type(x) is not int or x <= 0 for x in samples_ns):
        raise ValueError("latency samples must be positive integer nanoseconds")
    ordered = sorted(samples_ns)
    position = (len(ordered) - 1) * .95
    lower = math.floor(position)
    upper = math.ceil(position)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return dict(call_count=len(samples_ns), summed_timed_duration_s=sum(samples_ns) / 1e9,
                mean_latency_us=statistics.mean(samples_ns) / 1000,
                median_latency_us=statistics.median(samples_ns) / 1000,
                p95_latency_us=p95 / 1000, min_latency_us=min(samples_ns) / 1000,
                max_latency_us=max(samples_ns) / 1000,
                population_stddev_latency_us=statistics.pstdev(samples_ns) / 1000)


def time_calls(
    invoke: Callable[[], Any], reset: Callable[[], None], config: OperationTimingConfig,
    *, clock_ns: Callable[[], int] = time.perf_counter_ns,
) -> dict[str, Any]:
    """One call per block. Reset, bookkeeping and output release are not timed.

    Timings include the invocation wrapper, framework dispatch and allocation.
    The returned output is released after the end timestamp. No subtraction of
    control overhead is performed. Caller owns warm-up and telemetry boundaries.
    """
    samples: list[int] = []
    total = 0
    began = clock_ns()
    reason = None
    while total < config.target_timed_s * 1e9:
        if len(samples) >= config.max_calls:
            reason = "Maximum call count reached before accumulated timed target"
            break
        if (clock_ns() - began) / 1e9 >= config.measured_wall_timeout_s:
            reason = "Measured wall timeout before accumulated timed target"
            break
        reset()
        start = clock_ns()
        output = invoke()
        end = clock_ns()
        del output
        elapsed = end - start
        if elapsed <= 0:
            reason = "Nonpositive clock interval"
            break
        samples.append(elapsed)
        total += elapsed
    ended = clock_ns()
    wall = (ended - began) / 1e9
    stats = latency_statistics(samples) if samples else None
    if stats is not None:
        stats.update(measured_wall_duration_s=wall,
                     outside_timed_blocks_duration_s=wall - total / 1e9)
    return dict(status="aborted" if reason else "completed", reason=reason,
                measured_started_perf_counter_ns=began, measured_ended_perf_counter_ns=ended,
                latency_ns=samples, statistics=stats)


def control_timing(count: int, *, clock_ns: Callable[[], int] = time.perf_counter_ns) -> dict[str, Any]:
    """Diagnostic null-call floor, not an estimate of framework dispatch cost."""
    def empty() -> None:
        return None
    samples = []
    for _ in range(count):
        start = clock_ns()
        output = empty()
        end = clock_ns()
        del output
        samples.append(end - start)
    return {"latency_ns": samples, "mean_latency_ns": statistics.mean(samples),
            "subtracted_from_operation_latency": False}


def summarize_cases(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        if result["status"] == "completed":
            grouped.setdefault(result["case_id"], []).append(result)
    summary = {}
    for case_id, runs in grouped.items():
        means = [run["statistics"]["mean_latency_us"] for run in runs]
        # Sample SD across independent repeats; null until two repeats exist.
        cv = statistics.stdev(means) / statistics.mean(means) * 100 if len(means) > 1 else None
        summary[case_id] = {"completed_repeat_count": len(runs), "repeat_mean_latency_us": means,
                            "mean_of_repeat_means_us": statistics.mean(means),
                            "run_to_run_cv_percent": cv,
                            "cv_above_10_percent": cv > 10 if cv is not None else None}
    return summary
