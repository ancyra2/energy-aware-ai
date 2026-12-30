"""Execution planning only. Real inference loops are intentionally deferred."""
from dataclasses import dataclass
import logging

from energy_benchmark.config import BenchmarkConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BenchmarkPlan:
    warmup_iterations_per_repetition: int
    measured_iterations_per_repetition: int
    repetitions: int

    @property
    def total_measured_iterations(self) -> int:
        return self.measured_iterations_per_repetition * self.repetitions


class BenchmarkRunner:
    """Plan future runs without invoking workloads or measurement backends.

    Intended execution: prepare workload once; for each repetition, warm up
    outside the measurement window, start backends, invoke measured iterations,
    stop backends, collect one RepetitionResult; finally close all resources.
    A failed repetition must not be reported as a successful measurement.
    Warm-up is repeated for every repetition. Timing will use a monotonic clock.
    """

    def __init__(self, config: BenchmarkConfig) -> None:
        self._config = config

    def plan(self) -> BenchmarkPlan:
        plan = BenchmarkPlan(
            self._config.warmup_iterations,
            self._config.measured_iterations,
            self._config.repetitions,
        )
        logger.info("Prepared benchmark plan: %s", plan)
        return plan
