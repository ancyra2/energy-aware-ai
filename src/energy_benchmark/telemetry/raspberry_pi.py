"""Read-only Raspberry Pi Linux telemetry via /sys and /proc, without commands."""
from collections.abc import Callable
from datetime import UTC, datetime
import logging
from pathlib import Path
import re
import time

from energy_benchmark.telemetry import linux
from energy_benchmark.telemetry.base import (
    CpuFrequency, TelemetryCapability, TelemetryProvider, TelemetrySample,
)

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class RaspberryPiTelemetryProvider(TelemetryProvider):
    """Nonblocking sequential sampler; use one instance per sampling stream.

    The first sample primes utilization and returns None for that metric.
    Later samples calculate utilization since the preceding successful read.
    root and clocks are injectable for host-independent tests. Instances are
    not thread-safe. No descriptors, worker threads or subprocesses are held.
    """

    def __init__(
        self, root: Path = Path("/"), *,
        wall_clock: Callable[[], datetime] = _utc_now,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._root = root
        self._wall_clock = wall_clock
        self._monotonic = monotonic_clock
        self._previous_cpu: tuple[tuple[int, ...], float] | None = None
        self._capabilities = {
            metric: TelemetryCapability(False, reason="Not sampled yet")
            for metric in ("cpu_temperature", "cpu_frequency", "cpu_governor", "cpu_utilization", "ram")
        }
        self._capabilities["throttling"] = TelemetryCapability(
            False, reason="No reliable Raspberry Pi throttling source is implemented in /sys or /proc; "
            "vcgencmd and /dev/vcio are not used. Frequency alone is not throttling evidence.",
        )

    @property
    def capabilities(self) -> dict[str, TelemetryCapability]:
        return dict(self._capabilities)

    def _read[T](self, metric: str, path: Path, parse: Callable[[str], T]) -> T | None:
        try:
            value = parse(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            self._capabilities[metric] = TelemetryCapability(False, str(path), reason)
            logger.debug("Telemetry %s unavailable: %s", metric, reason)
            return None
        self._capabilities[metric] = TelemetryCapability(True, str(path))
        return value

    def _frequencies(self) -> tuple[CpuFrequency, ...]:
        base = self._root / "sys/devices/system/cpu"
        # Re-discover for hotplug; drop stale per-CPU capability entries.
        self._capabilities = {
            key: value for key, value in self._capabilities.items()
            if not key.startswith("cpu_frequency.")
        }
        try:
            cpus = sorted(
                (path for path in base.iterdir() if re.fullmatch(r"cpu[0-9]+", path.name)),
                key=lambda path: int(path.name[3:]),
            )
        except OSError as exc:
            self._capabilities["cpu_frequency"] = TelemetryCapability(False, str(base), str(exc))
            return ()
        readings = []
        for cpu in cpus:
            values = [
                self._read(f"cpu_frequency.{cpu.name}.{field}", cpu / "cpufreq" / filename, linux.frequency_hz)
                for field, filename in (
                    ("current", "scaling_cur_freq"), ("min", "scaling_min_freq"), ("max", "scaling_max_freq"),
                )
            ]
            readings.append(CpuFrequency(int(cpu.name[3:]), *values))
        available = sum(reading.current_hz is not None for reading in readings)
        complete = bool(readings) and all(
            value is not None for reading in readings
            for value in (reading.current_hz, reading.min_hz, reading.max_hz)
        )
        reason = None if complete else (
            f"Current frequency readable for {available}/{len(readings)} logical CPUs; "
            "limits may be missing. See per-CPU capabilities; aggregates use readable values only."
        )
        self._capabilities["cpu_frequency"] = TelemetryCapability(available > 0, str(base), reason)
        return tuple(readings)

    def _utilization(self) -> tuple[float | None, float | None]:
        path = self._root / "proc/stat"
        current = self._read("cpu_utilization", path, linux.cpu_times)
        now = self._monotonic()
        previous = self._previous_cpu
        self._previous_cpu = (current, now) if current is not None else None
        if current is None:
            return None, None
        try:
            if previous is None:
                raise ValueError("Two /proc/stat reads required; this sample established the baseline")
            interval = now - previous[1]
            if interval <= 0:
                raise ValueError("Monotonic clock did not advance; baseline reset")
            return linux.cpu_utilization(previous[0], current), interval
        except ValueError as exc:
            self._capabilities["cpu_utilization"] = TelemetryCapability(False, str(path), str(exc))
            return None, None

    def sample(self) -> TelemetrySample:
        timestamp = self._wall_clock().astimezone(UTC).isoformat()
        monotonic = self._monotonic()
        temperature = self._read(
            "cpu_temperature", self._root / "sys/class/thermal/thermal_zone0/temp", linux.temperature_c,
        )
        frequencies = self._frequencies()
        current = [item.current_hz for item in frequencies if item.current_hz is not None]
        minimum = [item.min_hz for item in frequencies if item.min_hz is not None]
        maximum = [item.max_hz for item in frequencies if item.max_hz is not None]
        governor = self._read(
            "cpu_governor", self._root / "sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", linux.governor,
        )
        utilization, interval = self._utilization()
        memory = self._read("ram", self._root / "proc/meminfo", linux.memory)
        return TelemetrySample(
            timestamp_utc=timestamp, timestamp_monotonic_s=monotonic,
            cpu_temperature_c=temperature, cpu_frequencies=frequencies,
            cpu_frequency_hz=sum(current) / len(current) if current else None,
            cpu_frequency_min_hz=min(minimum) if minimum else None,
            cpu_frequency_max_hz=max(maximum) if maximum else None,
            cpu_governor=governor, cpu_utilization_percent=utilization,
            cpu_utilization_interval_s=interval,
            ram_total_bytes=memory.total_bytes if memory else None,
            ram_available_bytes=memory.available_bytes if memory else None,
            ram_used_bytes=memory.used_bytes if memory else None,
            ram_usage_percent=memory.usage_percent if memory else None,
        )

    def close(self) -> None:
        """Reset the utilization baseline; no system resources are held."""
        self._previous_cpu = None
