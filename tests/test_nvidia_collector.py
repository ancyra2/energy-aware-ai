"""Device-free G acceptance using fake NVML calls and inherited endpoints."""
import ctypes as c
import json
import unittest
from unittest.mock import patch

from energy_benchmark.benchmark.nvidia_collector import CollectorTelemetry
from energy_benchmark.measurement.nvidia_interval import NvidiaIntervalCollector, QUERIES
from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter, account_gpu_energy
from test_nvidia_readiness import FakeLibrary, Function


class CollectorTests(unittest.TestCase):
    def counter(self):
        lib = FakeLibrary()
        calls = []
        energy = iter([1000, 3000])
        def endpoint(handle, out):
            calls.append('energy')
            out._obj.value = next(energy)
            return 0
        lib.nvmlDeviceGetTotalEnergyConsumption = Function(endpoint)
        for _, api, _, _ in QUERIES:
            if api == 'nvmlDeviceGetTemperature':
                continue
            def query(*args, api=api):
                calls.append(api)
                if api == 'nvmlDeviceGetPowerManagementLimit':
                    return 3
                out = args[-1]._obj
                if hasattr(out, 'value'):
                    out.value = 60000 if api == 'nvmlDeviceGetPowerUsage' else 1
                else:
                    out.gpu, out.memory = 80, 20
                return 0
            setattr(lib, api, Function(query))
        ticks = iter([100, 110, 400, 410])
        counter = NvidiaCounter('fixture-gpu', library=lib, clock_ns=lambda: next(ticks))
        self.addCleanup(counter.close)
        return counter, calls

    def test_full_lifecycle_two_endpoints_and_no_interval_energy(self):
        counter, calls = self.counter()
        telemetry = CollectorTelemetry(counter)
        # Synchronously tick the actual collector at each lifecycle phase.
        with patch.object(telemetry.collector, 'start', side_effect=telemetry.collector.tick):
            telemetry.sample()  # Before warm-up.
            telemetry.sample()  # After warm-up.
            telemetry.start_energy()
            for _ in range(5):
                telemetry.collector.tick()
            telemetry.sample()  # End endpoint before third temperature.
        with patch('energy_benchmark.benchmark.nvidia_collector.time.sleep') as sleep:
            record = telemetry.finish()
            sleep.assert_called_once_with(1.2)
        self.assertEqual(calls.count('energy'), 2)
        self.assertEqual([x['phase'] for x in telemetry.endpoint_calls], ['start', 'end'])
        self.assertEqual(len(telemetry.boundaries), 3)
        result = account_gpu_energy(telemetry.start, telemetry.end, 120, 380, 4)
        self.assertEqual(result['energy_j'], 2)
        self.assertFalse(result['local_physical_validation'])
        self.assertTrue(record['completed'])
        self.assertEqual(len(record['query_order']), 8)
        for row in record['rows']:
            self.assertNotIn('energy_mj', row['fields'])
            self.assertIsNone(row['fields']['power_limit_mw']['value'])
            self.assertIn('Not Supported', row['fields']['power_limit_mw']['reason'])
            self.assertEqual(row['fields']['power_mw']['value'], 60000)
        json.dumps(record, allow_nan=False)
        telemetry.close()
        self.assertFalse(counter.closed)  # Session ownership remains with caller.

    def test_exact_registered_G_order_and_arguments(self):
        self.assertEqual([(q[0], q[1], q[3]) for q in QUERIES], [
            ('utilization_percent','nvmlDeviceGetUtilizationRates',()),
            ('power_limit_mw','nvmlDeviceGetPowerManagementLimit',()),
            ('power_mw','nvmlDeviceGetPowerUsage',()),
            ('sm_clock_mhz','nvmlDeviceGetClockInfo',(1,)),
            ('memory_clock_mhz','nvmlDeviceGetClockInfo',(2,)),
            ('pstate','nvmlDeviceGetPerformanceState',()),
            ('temperature_c','nvmlDeviceGetTemperature',(0,)),
            ('clock_event_reasons','nvmlDeviceGetCurrentClocksThrottleReasons',())])
        self.assertIs(QUERIES[-1][2], c.c_ulonglong)

    def test_background_failure_and_cleanup_are_visible(self):
        counter, _ = self.counter()
        collector = NvidiaIntervalCollector(counter)
        with patch.object(collector, 'reader', side_effect=RuntimeError('fixture failure')):
            collector.start()
            collector.stop()
        self.assertIn('fixture failure', collector.failure)
        self.assertFalse(collector.thread.is_alive())
        with self.assertRaises(ValueError):
            collector.start()

    def test_invalid_period_and_incomplete_lifecycle_rejected(self):
        counter, _ = self.counter()
        for period in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                NvidiaIntervalCollector(counter, period=period)
        telemetry = CollectorTelemetry(counter)
        with self.assertRaises(ValueError):
            telemetry.finish()
        self.assertFalse(telemetry.record()['completed'])

    def test_import_does_not_initialize_NVML(self):
        import subprocess, sys
        code = "import ctypes; ctypes.CDLL=lambda *a,**k: (_ for _ in ()).throw(AssertionError('NVML')); from energy_benchmark.benchmark.nvidia_collector import CollectorTelemetry"
        subprocess.run([sys.executable, '-c', code], check=True, capture_output=True)
