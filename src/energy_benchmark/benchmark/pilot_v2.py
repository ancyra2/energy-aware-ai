"""Shuffled rounds with passive, fail-closed temperature gating before warm-up."""
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
import logging
from itertools import permutations
from pathlib import Path
import random
import time
from typing import Any
from uuid import uuid4

from energy_benchmark.benchmark.config import InferenceConfig
from energy_benchmark.benchmark.cooldown import CooldownAborted, CooldownOutcome, CooldownPolicy, wait_for_temperature
from energy_benchmark.benchmark.pilot import PilotOptions
from energy_benchmark.results.inference import InferenceResult, RuntimeMetadata, thermal_quality
from energy_benchmark.results.pilot_v2 import summarize_v2_campaign, summarize_v2_models
from energy_benchmark.results.writer import write_document, write_json
from energy_benchmark.telemetry.base import TelemetryProvider
from energy_benchmark.telemetry.system_info import SystemInfo

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PilotV2Options(PilotOptions):
    order_strategy: str = "random"
    order_seed: int = 42
    start_temp_max: float | None = None
    cooldown_poll_seconds: float = 5
    cooldown_timeout_seconds: float = 600

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.order_strategy not in ("fixed", "rotate", "random"):
            raise ValueError("order_strategy must be fixed, rotate or random")
        if type(self.order_seed) is not int or not 0 <= self.order_seed < 2**63:
            raise ValueError("order_seed must be an integer in [0, 2**63)")
        self.policy()  # validate even before preparation or sensor access
        if self.start_temp_max is not None and self.cooldown_seconds > self.cooldown_timeout_seconds:
            raise ValueError("cooldown_seconds cannot exceed cooldown_timeout_seconds")

    def policy(self) -> CooldownPolicy:
        return CooldownPolicy(self.start_temp_max, self.cooldown_poll_seconds, self.cooldown_timeout_seconds)


def execution_plan(options: PilotV2Options) -> list[dict[str, Any]]:
    """Rotate the supplied list by round, or seeded shuffle without early reuse.

    Rotate preserves the supplied first-round order and does not use order_seed.

    Synthetic callers use four models; image-pilot callers use at most eight
    (40,320 permutations in the fallback). No unbounded retry loop. On a new cycle, avoid repeating the preceding round where possible.
    This is randomized round ordering, not a Latin-square counterbalance.
    """
    rng = random.Random(options.order_seed)
    plan = []
    previous = None
    seen: set[tuple[str, ...]] = set()
    for round_index in range(1, options.repeats + 1):
        order = list(options.models)
        if options.order_strategy == "rotate":
            offset = (round_index - 1) % len(order)
            order = order[offset:] + order[:offset]
        elif options.order_strategy == "random":
            rng.shuffle(order)
            if tuple(order) in seen:
                remaining = [candidate for candidate in permutations(options.models) if candidate not in seen]
                if remaining:
                    order = list(rng.choice(remaining))
                else:
                    seen.clear()
            if len(order) > 1 and order == previous:
                order = order[1:] + order[:1]
            seen.add(tuple(order))
        for model in order:
            plan.append({"round": round_index, "sequence_index": len(plan) + 1,
                         "model": model, "repeat_index": round_index})
        previous = order
    return plan


def run_pilot_v2(
    config: InferenceConfig, options: PilotV2Options, directory: Path, *,
    run_once: Callable[..., InferenceResult], provider_factory: Callable[[], TelemetryProvider],
    system_metadata: SystemInfo, sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[dict[str, Any], Path]:
    """Stop suite on any aborted/failed run; save that attempt plus a partial summary.

    Fixed cooldown remains a minimum wait between runs (not before run 1).
    Temperature gating applies to every run, including the first, after model
    preparation. Both happen in the runner's before_warmup hook, never in timing.
    """
    suite_start = clock()
    pilot_id = uuid4().hex
    started = datetime.now(UTC).isoformat()
    plan = execution_plan(options)
    runs: list[tuple[InferenceResult, Path]] = []
    attempts: list[dict[str, Any]] = []
    records = []
    status, error = "completed", None
    for entry in plan:
        run_id = uuid4().hex
        attempt_started = datetime.now(UTC).isoformat()
        runtime: RuntimeMetadata | None = None
        outcome: CooldownOutcome | None = None
        provider = None
        logger.info("Pilot v2 round=%d sequence=%d model=%s", entry["round"], entry["sequence_index"], entry["model"])

        def gate(metadata: RuntimeMetadata) -> CooldownOutcome:
            nonlocal runtime, outcome
            runtime = replace(metadata, pilot_id=pilot_id, repeat_index=entry["repeat_index"],
                              execution_round=entry["round"], sequence_index=entry["sequence_index"])
            logger.info("Pre-warmup cooldown: threshold=%s C", options.start_temp_max)
            outcome = wait_for_temperature(provider, options.policy(),
                                           minimum_wait_s=options.cooldown_seconds if attempts else 0,
                                           sleep=sleep, clock=clock)
            return outcome

        try:
            provider = provider_factory()
            result = run_once(replace(config, model=entry["model"]), provider, system_metadata, before_warmup=gate)
            if outcome is None or runtime is None:
                raise RuntimeError("Runner did not execute the before_warmup gate")
            result = replace(result, run_id=run_id, runtime_metadata=replace(
                result.runtime_metadata, pilot_id=pilot_id, repeat_index=entry["repeat_index"],
                execution_round=entry["round"], sequence_index=entry["sequence_index"],
            ))
            path = write_json(result, directory)
            runs.append((result, path))
            attempt_status = "completed"
        except (Exception, KeyboardInterrupt) as exc:
            if isinstance(exc, CooldownAborted):
                outcome = exc.outcome
                status = "aborted"
            else:
                status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            attempt_status = status
            error = f"{type(exc).__name__}: {exc}"
            failure = {
                "schema_version": "1.1", "result_type": "pytorch_cpu_inference_attempt",
                "run_id": run_id, "started_at_utc": attempt_started, "status": status, "error": error,
                "runtime_metadata": asdict(runtime) if runtime else None,
                "requested_config": asdict(replace(config, model=entry["model"])) if runtime is None else None,
                "statistics": None, "latencies_ns": [],
                "cooldown": asdict(outcome.record) if outcome else None,
                "thermal_quality": thermal_quality((outcome.before, outcome.final) if outcome else (), options.start_temp_max),
                "telemetry": [asdict(outcome.before), asdict(outcome.final)] if outcome else [],
            }
            path = write_document(failure, directory, attempt_started, entry["model"] + "_" + status)
            logger.error("Pilot v2 stopped: %s (attempt: %s)", error, path)
        finally:
            if provider is not None:
                provider.close()
        records.append(outcome.record if outcome else None)
        attempts.append({**entry, "run_id": run_id, "status": attempt_status, "result_file": str(path.resolve())})
        if status != "completed":
            break
    document = {
        "schema_version": "1.2", "result_type": "performance_pilot_v2",
        "pilot_id": pilot_id, "started_at_utc": started, "status": status, "error": error,
        "environment_label": config.environment_label, "options": asdict(options),
        "inference_config": {key: value for key, value in asdict(config).items() if key not in ("model", "environment_label")},
        "planned_execution_order": plan, "execution_order": attempts,
        "completed_run_count": len(runs), "aborted_run_count": sum(item["status"] == "aborted" for item in attempts),
        "failed_run_count": sum(item["status"] == "failed" for item in attempts),
        "not_started_run_count": len(plan) - len(attempts),
        "temperature_threshold_violations": sum(record.cooldown_threshold_met is False for record in records if record),
        "total_cooldown_time_s": sum(record.cooldown_duration_actual_s for record in records if record),
        "definitions": {
            "telemetry": "CPU frequency/utilization snapshots are boundary observations, not measured-interval time averages. Utilization internally uses deltas since the previous read; no continuous measured-interval sampler exists.",
            "cooldown": "After model/input preparation, before warm-up. Includes fixed minimum wait, polling and reads; excludes preparation, warm-up and measured inference. Threshold applies before warm-up, not after it.",
            "threshold_violations": "Attempt count whose FINAL cooldown temperature is known above the threshold. Earlier hot polls are not violations. Missing temperature aborts with threshold_met=null.",
            "elapsed": "Monotonic suite time through summary construction; includes preparation, cooldown, warm-up, inference and run JSON writes, but excludes final summary publication.",
            "thermal_quality": "thermal_start_condition_met compares before_warmup against requested threshold. False when a gate aborts above threshold; null when unknown or no threshold. Deltas: warmup=after_warmup-before_warmup, measured=after_measured-after_warmup, total=after_measured-before_warmup. Diagnostic only.",
            "order": "fixed: supplied list each round. rotate: list left-rotated by round-1. fixed/rotate ignore seed. random: local seeded shuffle; unseen orders selected until permutations exhausted, then a new cycle avoiding adjacent duplicates. Not fully counterbalanced positions. Indexes are one-based; execution_order includes attempted/aborted runs.",
            "campaign": "Temperature ranges use completed runs: starting=before_warmup, ending=after_measured. Cooldowns include aborted attempts. Threshold failure includes unavailable temperature with an enabled gate; unknown is its subset. Disabled gates and attempts without a gate record are not evaluated. Missing ranges/spreads are null.",
            "statistics": "Completed runs only. Pooled forward latencies; throughput uses summed measured wall time. CV=100*sample stddev(ddof=1)/mean of run mean latencies; null with fewer than two runs.",
            "temperatures": "start_temperature_c is before_warmup; after_warmup/end are separate. Inherited repeats.start/end describe after_warmup/after_measured. Summary ranges include completed runs only and report non-null count. Total cooldown includes aborted attempts.",
        },
        "models": summarize_v2_models(runs),
    }
    document["campaign"] = summarize_v2_campaign(runs, attempts, records)
    document["total_elapsed_time_s"] = max(0.0, clock() - suite_start)
    document["campaign"]["total_elapsed_time_s"] = document["total_elapsed_time_s"]
    path = write_document(document, directory, started, "pilot_v2_summary")
    logger.info("Pilot v2 %s summary: %s", status, path)
    return document, path
