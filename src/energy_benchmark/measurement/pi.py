"""Measurement lifecycle placeholder, separate from the read-only telemetry provider."""
import logging

from energy_benchmark.measurement.base import (
    BackendCapabilities, BackendUnavailableError, MeasurementBackend, MeasurementReading,
)

logger = logging.getLogger(__name__)


class PiTelemetryBackend(MeasurementBackend):
    @property
    def name(self) -> str:
        return "pi_telemetry"

    def probe(self) -> BackendCapabilities:
        logger.debug("Probing Pi telemetry skeleton; no hardware access")
        return BackendCapabilities(
            available=False, energy=False, power=False, telemetry=False,
            reason="Pi measurement lifecycle is not implemented; use telemetry --once for read-only telemetry",
        )

    def start(self) -> None:
        raise BackendUnavailableError(self.probe().reason)

    def stop(self) -> MeasurementReading:
        raise BackendUnavailableError(self.probe().reason)

    def close(self) -> None:
        """No resources are allocated by the skeleton."""
