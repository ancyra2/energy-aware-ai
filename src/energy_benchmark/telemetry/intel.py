"""Discover coretemp by driver and labels, never by a guessed hwmon index."""
from datetime import UTC, datetime
from pathlib import Path
import math
import time

from energy_benchmark.telemetry.base import TelemetryCapability, TelemetryProvider, TelemetrySample


class IntelTemperatureTelemetry(TelemetryProvider):
    def __init__(self, hwmon=Path('/sys/class/hwmon')):
        self.hwmon = Path(hwmon)
        self.latest_channels = []
        self.latest_errors = []
        self._capabilities = {}

    @property
    def capabilities(self):
        return dict(self._capabilities)

    def sample(self):
        monotonic = time.monotonic()
        utc = datetime.now(UTC).isoformat()
        channels, errors = [], []
        for device in sorted(self.hwmon.glob('hwmon*')):
            try:
                if (device / 'name').read_text().strip() != 'coretemp':
                    continue
                for label_file in sorted(device.glob('temp*_label')):
                    label = label_file.read_text().strip()
                    if label != 'Package id 0' and not label.startswith('Core '):
                        continue
                    path = label_file.with_name(label_file.name.replace('_label', '_input'))
                    try:
                        value = int(path.read_text()) / 1000
                        if not math.isfinite(value) or not 0 <= value <= 150:
                            raise ValueError('Invalid coretemp value')
                        channels.append({'label': label, 'path': str(path), 'temperature_c': value})
                    except (OSError, ValueError) as error:
                        errors.append(f'{path}: {type(error).__name__}: {error}')
            except (OSError, ValueError) as error:
                errors.append(f'{device}: {type(error).__name__}: {error}')
        package = [r for r in channels if r['label'] == 'Package id 0']
        value = package[0]['temperature_c'] if len(package) == 1 else None
        reason = None if value is not None else 'Expected one readable coretemp Package id 0 channel'
        self.latest_channels, self.latest_errors = channels, errors
        self._capabilities = {
            'cpu_temperature': TelemetryCapability(value is not None, 'coretemp Package id 0', reason),
            **{key: TelemetryCapability(False, reason='Not collected by this temperature-only adapter')
               for key in ('cpu_frequency', 'cpu_governor', 'cpu_utilization', 'ram', 'throttling')},
        }
        return TelemetrySample(timestamp_monotonic_s=monotonic, timestamp_utc=utc,
                               cpu_temperature_c=value)

    def close(self):
        pass
