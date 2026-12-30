"""Composable telemetry contracts, independent of benchmark execution."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class TelemetryCapability:
    """Availability for the latest sample, with source and failure/partial reason."""
    available: bool
    source: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class CpuFrequency:
    """One logical CPU's current frequency and scaling policy limits, in Hz."""
    cpu_id: int
    current_hz: int | None = None
    min_hz: int | None = None
    max_hz: int | None = None


@dataclass(frozen=True)
class TelemetrySample:
    """None means unavailable, never zero. Reads are sequential, not atomic.

    UTC/monotonic timestamps mark sample start; CPU utilization describes the
    interval between /proc/stat reads. Frequency mean includes readable CPUs
    only; min/max are scaling policy bounds, not observed extrema over time.
    RAM used is total minus available (includes the kernel's reclaim estimate).
    """
    timestamp_monotonic_s: float
    cpu_temperature_c: float | None = None
    cpu_frequency_hz: float | None = None
    cpu_utilization_percent: float | None = None
    ram_used_bytes: int | None = None
    ram_total_bytes: int | None = None
    throttled: bool | None = None
    timestamp_utc: str | None = None
    cpu_frequencies: tuple[CpuFrequency, ...] = ()
    cpu_frequency_min_hz: int | None = None
    cpu_frequency_max_hz: int | None = None
    cpu_governor: str | None = None
    cpu_utilization_interval_s: float | None = None
    ram_available_bytes: int | None = None
    ram_usage_percent: float | None = None


class TelemetryProvider(ABC):
    @property
    @abstractmethod
    def capabilities(self) -> dict[str, TelemetryCapability]:
        """Return a copy of capabilities from the latest sample; no new reads."""

    @abstractmethod
    def sample(self) -> TelemetrySample:
        """Read metrics without altering settings; unavailable values are None."""

    @abstractmethod
    def close(self) -> None:
        """Idempotently release provider resources."""
