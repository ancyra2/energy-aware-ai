"""Read-only package-0 RAPL endpoints for a development CPU diagnostic."""
from dataclasses import asdict, dataclass
from pathlib import Path
import time


@dataclass(frozen=True)
class CounterEndpoint:
    energy_uj: int
    read_before_ns: int
    read_after_ns: int
    domain: str
    max_energy_range_uj: int


class IntelPackageCounter:
    def __init__(self, zone=Path('/sys/class/powercap/intel-rapl:0'), *,
                 clock_ns=time.perf_counter_ns):
        self.zone = Path(zone)
        self.clock_ns = clock_ns

    def read(self):
        domain = (self.zone / 'name').read_text().strip()
        if domain != 'package-0':
            raise ValueError('Expected package-0; no psys/core/uncore substitution')
        limit = int((self.zone / 'max_energy_range_uj').read_text())
        before = self.clock_ns()
        value = int((self.zone / 'energy_uj').read_text())
        after = self.clock_ns()
        if limit <= 0 or not 0 <= value < limit or after < before:
            raise ValueError('Invalid RAPL counter/range/read timestamps')
        return CounterEndpoint(value, before, after, domain, limit)


def account_package_energy(start, end, window_start_ns, window_end_ns, images):
    """Retain raw endpoints; never guess a wrap count or attribute process energy."""
    result = {
        'schema_version': '1.0', 'source': 'linux_powercap_intel_rapl',
        'domain': 'package-0', 'source_kind': 'hardware_reported_counter',
        'status': 'unavailable', 'reason': None, 'energy_j': None,
        'energy_j_per_processed_image': None,
        'start': asdict(start), 'end': asdict(end),
        'pipeline_start_ns': window_start_ns, 'pipeline_end_ns': window_end_ns,
        'counter_window_duration_bounds_s': None,
        'boundary_gap_upper_bound_s': None, 'processed_images': images,
        'local_physical_validation': False, 'idle_subtracted': False,
        'process_attribution': False, 'whole_laptop_energy': False,
        'assumption': 'No counter reset or unobserved full wraps between endpoints',
        'wrap_policy': 'A decrease is unavailable: wrap versus reset is ambiguous',
        'sensor_update_latency_s': None,
    }
    reason = None
    if type(images) is not int or images <= 0:
        reason = 'Invalid processed-image denominator'
    elif any(r.domain != 'package-0' or r.max_energy_range_uj <= 0
             or not 0 <= r.energy_uj < r.max_energy_range_uj for r in (start, end)):
        reason = 'Invalid package counter endpoint'
    elif start.domain != end.domain or start.max_energy_range_uj != end.max_energy_range_uj:
        reason = 'RAPL domain or counter range changed'
    elif not (start.read_before_ns <= start.read_after_ns <= window_start_ns
              < window_end_ns <= end.read_before_ns <= end.read_after_ns):
        reason = 'RAPL endpoints do not bracket the pipeline interval'
    elif end.energy_uj < start.energy_uj:
        reason = 'Counter decreased: wrap/reset cannot be distinguished'
    if reason:
        result['reason'] = reason
        return result
    energy = (end.energy_uj - start.energy_uj) / 1e6
    result.update(status='available_under_counter_continuity_assumption',
                  energy_j=energy, energy_j_per_processed_image=energy / images,
                  counter_window_duration_bounds_s=[
                      (end.read_before_ns - start.read_after_ns) / 1e9,
                      (end.read_after_ns - start.read_before_ns) / 1e9],
                  boundary_gap_upper_bound_s=((window_start_ns - start.read_before_ns)
                      + (end.read_after_ns - window_end_ns)) / 1e9)
    return result
