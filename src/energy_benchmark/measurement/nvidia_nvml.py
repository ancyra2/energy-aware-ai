"""Read-only NVML cumulative endpoints; no polling, settings writes or fallback."""
import ctypes as c
from dataclasses import asdict, dataclass
import time


class NvmlError(OSError):
    pass


@dataclass(frozen=True)
class GpuCounterEndpoint:
    energy_mj: int
    read_before_ns: int
    read_after_ns: int
    device_uuid: str
    driver_version: str


class NvidiaCounter:
    def __init__(self, expected_name, *, clock_ns=time.perf_counter_ns, library=None):
        self.clock_ns = clock_ns
        self.closed = True
        self.shutdown_error = None
        self.lib = library if library is not None else c.CDLL('libnvidia-ml.so.1')
        self._call('nvmlInit_v2', [])
        self.closed = False
        try:
            count = c.c_uint()
            self._call('nvmlDeviceGetCount_v2', [c.POINTER(c.c_uint)], c.byref(count))
            if count.value != 1:
                raise ValueError('Readiness requires exactly one NVML GPU; no index guessing')
            self.handle = c.c_void_p()
            self._call('nvmlDeviceGetHandleByIndex_v2', [c.c_uint, c.POINTER(c.c_void_p)],
                       0, c.byref(self.handle))
            self.name = self._string('nvmlDeviceGetName', True)
            self.uuid = self._string('nvmlDeviceGetUUID', True)
            self.driver = self._string('nvmlSystemGetDriverVersion', False)
            if self.name != expected_name or not self.uuid or not self.driver:
                raise ValueError('Unexpected NVML identity; no device substitution')
        except BaseException:
            self.close()
            raise

    def _call(self, name, types, *args):
        try:
            function = getattr(self.lib, name)
        except AttributeError as error:
            raise NvmlError(f'{name}: API symbol unavailable') from error
        function.argtypes = types
        function.restype = c.c_int
        rc = function(*args)
        if rc != 0:
            error = self.lib.nvmlErrorString
            error.argtypes = [c.c_int]
            error.restype = c.c_char_p
            raise NvmlError(f'{name}: NVML code {rc}: {error(rc).decode()}')

    def _string(self, name, device):
        buf = c.create_string_buffer(128)
        types = [c.c_char_p, c.c_uint]
        args = [buf, len(buf)]
        if device:
            types.insert(0, c.c_void_p)
            args.insert(0, self.handle)
        self._call(name, types, *args)
        return buf.value.decode()

    def read(self):
        if self.closed:
            raise NvmlError('NVML session is closed')
        value = c.c_ulonglong()
        before = self.clock_ns()
        self._call('nvmlDeviceGetTotalEnergyConsumption',
                   [c.c_void_p, c.POINTER(c.c_ulonglong)], self.handle, c.byref(value))
        after = self.clock_ns()
        if after < before:
            raise ValueError('Counter read clock moved backwards')
        return GpuCounterEndpoint(value.value, before, after, self.uuid, self.driver)

    def temperature(self):
        if self.closed:
            raise NvmlError('NVML session is closed')
        value = c.c_uint()
        self._call('nvmlDeviceGetTemperature',
                   [c.c_void_p, c.c_uint, c.POINTER(c.c_uint)], self.handle, 0, c.byref(value))
        if value.value > 200:
            raise ValueError('Invalid GPU temperature')
        return value.value

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self._call('nvmlShutdown', [])
            except OSError as error:
                self.shutdown_error = str(error)


def account_gpu_energy(start, end, pipeline_start_ns, pipeline_end_ns, images):
    result = dict(schema_version='1.0', source='nvidia_nvml_total_energy_consumption',
        domain='nvml_device_energy', source_kind='hardware_reported_counter',
        status='unavailable', reason=None, energy_j=None, energy_j_per_processed_image=None,
        start=asdict(start), end=asdict(end), pipeline_start_ns=pipeline_start_ns,
        pipeline_end_ns=pipeline_end_ns, processed_images=images,
        counter_window_duration_bounds_s=None, boundary_gap_upper_bound_s=None,
        local_physical_validation=False, domain_locally_validated=False,
        idle_subtracted=False, process_attribution=False, whole_laptop_energy=False,
        sensor_update_latency_s=None,
        assumption='No counter reset/driver reload or unobserved full wrap between endpoints',
        wrap_policy='A decrease is unavailable; no modulo correction')
    reason = None
    if type(images) is not int or images <= 0:
        reason = 'Invalid processed-image denominator'
    elif any(type(e.energy_mj) is not int or not 0 <= e.energy_mj < 2**64
             or not e.device_uuid or not e.driver_version for e in (start, end)):
        reason = 'Invalid counter endpoint'
    elif start.device_uuid != end.device_uuid or start.driver_version != end.driver_version:
        reason = 'NVML device or driver identity changed'
    elif not (start.read_before_ns <= start.read_after_ns <= pipeline_start_ns
              < pipeline_end_ns <= end.read_before_ns <= end.read_after_ns):
        reason = 'Counter endpoints do not bracket the synchronized pipeline interval'
    elif end.energy_mj < start.energy_mj:
        reason = 'Counter decreased: reset/wrap cannot be distinguished'
    elif end.energy_mj == start.energy_mj:
        reason = 'Counter did not advance; short-window update/resolution remains unresolved'
    if reason:
        result['reason'] = reason
        return result
    joules = (end.energy_mj - start.energy_mj) / 1000
    result.update(status='available_under_counter_continuity_assumption', energy_j=joules,
        energy_j_per_processed_image=joules/images,
        counter_window_duration_bounds_s=[(end.read_before_ns-start.read_after_ns)/1e9,
                                         (end.read_after_ns-start.read_before_ns)/1e9],
        boundary_gap_upper_bound_s=((pipeline_start_ns-start.read_before_ns)
                                   +(end.read_after_ns-pipeline_end_ns))/1e9)
    return result
