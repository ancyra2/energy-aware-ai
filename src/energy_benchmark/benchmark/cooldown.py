"""Passive pre-warmup temperature gate. Never used inside measured inference."""
from collections.abc import Callable
from dataclasses import dataclass, replace
import math
import time

from energy_benchmark.results.inference import CooldownRecord, PhasedTelemetry
from energy_benchmark.telemetry.base import TelemetryProvider, TelemetrySample


@dataclass(frozen=True)
class CooldownPolicy:
    start_temp_max: float | None = None
    poll_seconds: float = 5
    timeout_seconds: float = 600

    def __post_init__(self) -> None:
        if self.start_temp_max is not None and (
            type(self.start_temp_max) not in (int, float) or not math.isfinite(self.start_temp_max)
        ):
            raise ValueError("start_temp_max must be finite")
        for name in ("poll_seconds", "timeout_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class CooldownOutcome:
    record: CooldownRecord
    before: PhasedTelemetry
    final: PhasedTelemetry


class CooldownAborted(RuntimeError):
    def __init__(self, reason: str, outcome: CooldownOutcome) -> None:
        super().__init__(reason)
        self.outcome = outcome


def wait_for_temperature(
    provider: TelemetryProvider, policy: CooldownPolicy, *, minimum_wait_s: float = 0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> CooldownOutcome:
    """Include fixed minimum wait in cooldown; temperature timeout covers both.

    Model/input preparation must finish before calling this function. Missing or
    malformed temperature with an enabled gate aborts immediately (fail closed).
    A successful last check is the before_warmup boundary; an aborted last check
    is cooldown_last_check, because warm-up never started. No intermediate polls
    are persisted. If no wait is needed, both boundaries share the initial read.
    """
    if type(minimum_wait_s) not in (int, float) or not math.isfinite(minimum_wait_s) or minimum_wait_s < 0:
        raise ValueError("minimum_wait_s must be finite and nonnegative")
    if policy.start_temp_max is not None and minimum_wait_s > policy.timeout_seconds:
        raise ValueError("fixed cooldown cannot exceed gated cooldown timeout")
    def read() -> TelemetrySample:
        sample = provider.sample()
        if sample.cpu_temperature_c is not None and not math.isfinite(sample.cpu_temperature_c):
            sample = replace(sample, cpu_temperature_c=None)
        return sample

    began = clock()
    snapshot = read()
    before = PhasedTelemetry("before_cooldown", snapshot, provider.capabilities)
    count = 1
    while True:
        elapsed = max(0.0, clock() - began)
        temperature = snapshot.cpu_temperature_c
        valid = temperature is not None and math.isfinite(temperature)
        met = (temperature <= policy.start_temp_max
               if valid and policy.start_temp_max is not None else None)
        reason = None
        timed_out = False
        ready = elapsed >= minimum_wait_s and (policy.start_temp_max is None or met is True)
        if policy.start_temp_max is not None and not valid:
            capability = provider.capabilities.get("cpu_temperature")
            reason = "CPU temperature unavailable; cannot enforce threshold"
            if capability and capability.reason:
                reason += f": {capability.reason}"
        elif not ready and policy.start_temp_max is not None and elapsed >= policy.timeout_seconds:
            reason = f"Cooldown timeout: {temperature} C exceeds start threshold {policy.start_temp_max} C"
            timed_out = True
        if ready or reason:
            outcome = CooldownOutcome(
                CooldownRecord(
                    cooldown_duration_actual_s=elapsed,
                    cooldown_start_temperature_c=before.snapshot.cpu_temperature_c,
                    cooldown_end_temperature_c=temperature,
                    cooldown_threshold_c=policy.start_temp_max,
                    cooldown_threshold_met=met, poll_count=count, timed_out=timed_out,
                ), before,
                PhasedTelemetry("cooldown_last_check" if reason else "before_warmup", snapshot, provider.capabilities),
            )
            if reason:
                raise CooldownAborted(reason, outcome)
            return outcome
        if elapsed < minimum_wait_s:
            # Preserve the first boundary, then finish the passive minimum
            # before repeated temperature polling (outside inference timing).
            delay = minimum_wait_s - elapsed
        else:
            delay = min(policy.poll_seconds, policy.timeout_seconds - elapsed)
        sleep(delay)
        snapshot = read()
        count += 1
