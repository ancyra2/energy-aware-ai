"""Hardware-independent measurement lifecycle contracts."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


class BackendUnavailableError(RuntimeError):
    """The requested backend cannot perform measurements on this host."""


@dataclass(frozen=True)
class BackendCapabilities:
    available: bool
    energy: bool
    power: bool
    telemetry: bool
    reason: str | None = None


@dataclass(frozen=True)
class MeasurementReading:
    """One backend window. None means unavailable, never zero energy.

    Energy domains from different backends may overlap and must not be summed
    without an explicit attribution policy. Estimated energy must be marked.
    """
    backend: str
    domain: str
    duration_s: float
    energy_j: float | None = None
    average_power_w: float | None = None
    estimated: bool = False


class MeasurementBackend(ABC):
    """One instance per measurement window; implementations own their resources.

    Future lifecycle: probe -> start -> stop, with close in a finally block.
    start/stop must reject invalid lifecycle transitions. close must be
    idempotent and clean up partially started resources. Use monotonic clocks
    for durations; never change host settings as a side effect of probing.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable backend identifier."""

    @abstractmethod
    def probe(self) -> BackendCapabilities:
        """Report availability and capabilities without starting measurement."""

    @abstractmethod
    def start(self) -> None:
        """Begin a measurement window or raise BackendUnavailableError."""

    @abstractmethod
    def stop(self) -> MeasurementReading:
        """End a window and return its reading."""

    @abstractmethod
    def close(self) -> None:
        """Release resources, including after failure."""
