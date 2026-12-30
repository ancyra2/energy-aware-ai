"""CPU-only eager inference loop; model/input creation and telemetry are untimed."""
from collections.abc import Callable
from datetime import UTC, datetime
from dataclasses import replace
import logging
import time
from uuid import uuid4
from typing import Literal

import torch
import torchvision

from energy_benchmark.benchmark.config import InferenceConfig
from energy_benchmark.benchmark.cooldown import CooldownOutcome
from energy_benchmark.benchmark.statistics import summarize
from energy_benchmark.models.input import create_input
from energy_benchmark.models.registry import create_model
from energy_benchmark.results.inference import InferenceResult, PhasedTelemetry, RuntimeMetadata
from energy_benchmark.telemetry.base import TelemetryProvider
from energy_benchmark.telemetry.system_info import SystemInfo

logger = logging.getLogger(__name__)


class PyTorchInferenceRunner:
    """One run, one batch per forward. Caller owns the telemetry provider.

    Thread/RNG state is temporarily changed within this process and restored
    even on errors. Run sequentially, not concurrently in one process. Interop
    threads and OS settings are only observed, never changed. Failure propagates
    without producing a successful result. The same input is reused per call.
    """

    def __init__(self, *, clock_ns: Callable[[], int] = time.perf_counter_ns) -> None:
        self._clock = clock_ns

    def run(self, config: InferenceConfig, telemetry: TelemetryProvider, system_metadata: SystemInfo, *,
            before_warmup: Callable[[RuntimeMetadata], CooldownOutcome] | None = None) -> InferenceResult:
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(config.threads)
            # Isolate deterministic random model initialization from caller RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config.seed)
                model = create_model(config.model, weights=None).to(device="cpu", dtype=torch.float32)
            model.eval()
            inputs = create_input(config.input_shape, seed=config.seed, dtype=config.dtype)
            runtime_metadata = RuntimeMetadata(
                python_version=system_metadata.python_version,
                torch_version=str(torch.__version__), torchvision_version=str(torchvision.__version__),
                architecture=system_metadata.architecture, cpu_model=system_metadata.cpu_model,
                logical_cpu_count=system_metadata.logical_cpu_count,
                physical_core_count=system_metadata.physical_core_count,
                os=system_metadata.os, os_version=system_metadata.os_version, kernel=system_metadata.kernel,
                hostname=system_metadata.hostname,
                system_unavailable_reasons=dict(system_metadata.unavailable_reasons),
                model_name=config.model, input_shape=config.input_shape, dtype=config.dtype,
                batch_size=config.batch_size, warmup_iterations=config.warmup,
                measured_iterations=0, seed=config.seed,
                measurement_mode="duration" if config.target_duration_s is not None else "iterations",
                requested_iterations=config.iterations, target_duration_s=config.target_duration_s,
                environment_label=config.environment_label,
                torch_num_threads=torch.get_num_threads(),
                torch_num_interop_threads=torch.get_num_interop_threads(),
                parameter_count=sum(parameter.numel() for parameter in model.parameters()),
            )
            snapshots: list[PhasedTelemetry] = []

            def capture(phase: Literal["before_benchmark", "after_warmup", "after_measured"]) -> None:
                snapshot = telemetry.sample()
                snapshots.append(PhasedTelemetry(phase, snapshot, telemetry.capabilities))

            latencies: list[int] = []
            logger.info("Running %s: shape=%s, warmup=%d, iterations=%s, target_duration_s=%s, threads=%d",
                        config.model, config.input_shape, config.warmup, config.iterations,
                        config.target_duration_s, config.threads)
            started = datetime.now(UTC).isoformat()
            cooldown = None
            with torch.inference_mode():
                if before_warmup is None:
                    capture("before_benchmark")
                else:
                    # Gate AFTER preparation, immediately before warm-up. No allocation
                    # or model initialization is allowed between gate and warm-up.
                    outcome = before_warmup(runtime_metadata)
                    cooldown = outcome.record
                    snapshots.extend((outcome.before, outcome.final))
                for _ in range(config.warmup):
                    model(inputs)
                # Boundary frequency snapshots are not interval-average CPU frequency.
                # They remain outside timing; continuous polling is intentionally absent.
                capture("after_warmup")
                window_start = self._clock()
                # Check only between completed CPU forwards; always execute at least one.
                while True:
                    start = self._clock()
                    output = model(inputs)
                    end = self._clock()
                    latencies.append(end - start)
                    del output
                    if config.iterations is not None:
                        if len(latencies) >= config.iterations:
                            break
                    elif (self._clock() - window_start) / 1_000_000_000 >= config.target_duration_s:
                        break
                window_end = self._clock()
                capture("after_measured")
            durations = tuple(latencies)
            return InferenceResult(
                run_id=uuid4().hex, started_at_utc=started,
                runtime_metadata=replace(runtime_metadata, measured_iterations=len(durations)),
                statistics=summarize(durations, window_end - window_start, config.batch_size),
                latencies_ns=durations, telemetry=tuple(snapshots), cooldown=cooldown,
            )
        finally:
            torch.set_num_threads(previous_threads)
