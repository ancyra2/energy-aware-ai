"""Temporary sysfs, fake clocks and a tiny model; no real hardware workload."""
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import sys
import shutil
import tempfile
import unittest
from unittest.mock import patch

from energy_benchmark.measurement.intel_rapl import CounterEndpoint, IntelPackageCounter, account_package_energy
from energy_benchmark.telemetry.intel import IntelTemperatureTelemetry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_laptop_cpu_energy as runner


class IntelCounterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.zone = Path(self.tmp.name)
        for name, value in [('name', 'package-0'), ('max_energy_range_uj', '10000000'),
                            ('energy_uj', '1000000')]:
            (self.zone / name).write_text(value)

    def test_read_raw_counter_with_timestamp_bounds(self):
        ticks = iter([10, 20])
        reading = IntelPackageCounter(self.zone, clock_ns=lambda: next(ticks)).read()
        self.assertEqual(asdict(reading), dict(energy_uj=1000000, read_before_ns=10,
            read_after_ns=20, domain='package-0', max_energy_range_uj=10000000))

    def test_wrong_domain_missing_denied_and_bad_counter_fail(self):
        (self.zone / 'name').write_text('psys')
        with self.assertRaisesRegex(ValueError, 'package-0'):
            IntelPackageCounter(self.zone).read()
        (self.zone / 'name').write_text('package-0')
        for text in ('-1', '10000000', 'invalid'):
            (self.zone / 'energy_uj').write_text(text)
            with self.assertRaises(ValueError):
                IntelPackageCounter(self.zone).read()
        (self.zone / 'energy_uj').unlink()
        with self.assertRaises(FileNotFoundError):
            IntelPackageCounter(self.zone).read()
        with patch.object(Path, 'read_text', side_effect=PermissionError('fixture')):
            with self.assertRaises(PermissionError):
                IntelPackageCounter(self.zone).read()

    def test_joules_and_bracketing_without_idle_or_domain_double_counting(self):
        a = CounterEndpoint(1000000, 100, 110, 'package-0', 10000000)
        b = CounterEndpoint(3000000, 400, 410, 'package-0', 10000000)
        result = account_package_energy(a, b, 120, 380, 4)
        self.assertEqual(result['energy_j'], 2)
        self.assertEqual(result['energy_j_per_processed_image'], .5)
        self.assertEqual(result['boundary_gap_upper_bound_s'], 50 / 1e9)
        self.assertEqual(result['counter_window_duration_bounds_s'], [290 / 1e9, 310 / 1e9])
        self.assertFalse(result['whole_laptop_energy'])
        self.assertFalse(result['process_attribution'])

    def test_wrap_or_reset_is_unavailable_not_guessed_modulo_energy(self):
        a = CounterEndpoint(9000000, 100, 110, 'package-0', 10000000)
        b = CounterEndpoint(1000000, 400, 410, 'package-0', 10000000)
        result = account_package_energy(a, b, 120, 380, 4)
        self.assertIsNone(result['energy_j'])
        self.assertIn('wrap/reset', result['reason'])

    def test_changed_range_invalid_denominator_and_window_unavailable(self):
        a = CounterEndpoint(1, 100, 110, 'package-0', 100)
        b = CounterEndpoint(2, 400, 410, 'package-0', 100)
        for endpoint, start, stop, count in [
            (CounterEndpoint(2, 400, 410, 'package-0', 101), 120, 380, 1),
            (b, 120, 380, 0), (b, 105, 380, 1), (b, 120, 405, 1),
        ]:
            self.assertIsNone(account_package_energy(a, endpoint, start, stop, count)['energy_j'])


class IntelTemperatureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def channel(self, device, driver, index, label, value):
        path = self.root / device
        path.mkdir(exist_ok=True)
        (path / 'name').write_text(driver)
        (path / f'temp{index}_label').write_text(label)
        (path / f'temp{index}_input').write_text(value)
        return path / f'temp{index}_input'

    def test_discovers_package_by_driver_and_label_not_hwmon_index(self):
        self.channel('hwmon0', 'nvme', 1, 'Package id 0', '99000')
        self.channel('hwmon9', 'coretemp', 4, 'Package id 0', '51000')
        self.channel('hwmon9', 'coretemp', 2, 'Core 0', '49000')
        provider = IntelTemperatureTelemetry(self.root)
        self.assertEqual(provider.sample().cpu_temperature_c, 51)
        self.assertEqual(len(provider.latest_channels), 2)
        self.assertTrue(provider.capabilities['cpu_temperature'].available)
        self.assertIsNone(provider.sample().throttled)

    def test_missing_ambiguous_or_bad_package_never_uses_other_temperature(self):
        self.channel('hwmon1', 'coretemp', 2, 'Core 0', '50000')
        provider = IntelTemperatureTelemetry(self.root)
        self.assertIsNone(provider.sample().cpu_temperature_c)
        path = self.channel('hwmon1', 'coretemp', 1, 'Package id 0', '-1000')
        self.assertIsNone(provider.sample().cpu_temperature_c)
        self.assertTrue(provider.latest_errors)
        path.write_text('50000')
        self.channel('hwmon2', 'coretemp', 1, 'Package id 0', '51000')
        self.assertIsNone(provider.sample().cpu_temperature_c)


class ReadinessRunnerTests(unittest.TestCase):
    def test_default_plan_does_not_read_counter_or_load_models(self):
        with patch.object(runner.IntelPackageCounter, 'read', side_effect=AssertionError('read')), \
             patch('energy_benchmark.benchmark.real_data.load_checkpoint', side_effect=AssertionError('load')):
            plan = runner.run(execute=False)
        self.assertEqual(plan['status'], 'plan_only')
        self.assertEqual(plan['measured_images'], 300)
        self.assertEqual(plan['warmup_images'], 40)

    def test_counter_stop_precedes_third_temperature_snapshot(self):
        events = []
        class Counter:
            def read(self):
                events.append('counter')
                return CounterEndpoint(1, 1, 2, 'package-0', 100)
        def sample(provider):
            from energy_benchmark.telemetry.base import TelemetrySample
            events.append('temperature')
            return TelemetrySample(timestamp_monotonic_s=0)
        recorder = runner.BoundaryRecorder(Counter())
        with patch.object(IntelTemperatureTelemetry, 'sample', sample):
            recorder.sample()
            recorder.sample()
            recorder.start_energy()
            recorder.sample()
        self.assertEqual(events, ['temperature', 'temperature', 'counter', 'counter', 'temperature'])

    def test_failed_stop_retains_reason_without_inventing_endpoint(self):
        class Counter:
            def read(self):
                raise PermissionError('lost access')
        recorder = runner.BoundaryRecorder(Counter(), hwmon=Path('/nonexistent-fixture'))
        for _ in range(3):
            recorder.sample()
        self.assertIsNone(recorder.end)
        self.assertIn('PermissionError', recorder.energy_error)


class TinyPipelineIntegrationTests(unittest.TestCase):
    def test_owner_runner_writes_linked_sidecar_and_retains_failed_energy(self):
        spec = importlib.util.spec_from_file_location('cpu_full_readiness_fixture', ROOT / 'tests/test_real_data.py')
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        case = fixture.RealDataTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        for name in ('scripts/run_laptop_cpu_energy.py',
                     'src/energy_benchmark/measurement/intel_rapl.py',
                     'src/energy_benchmark/telemetry/intel.py',
                     'src/energy_benchmark/benchmark/real_data.py'):
            dest = case.root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        checkpoint = case.root / 'models/resnet18/best_checkpoint.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'fixture')
        hwmon = case.root / 'hwmon/hwmon8'
        hwmon.mkdir(parents=True)
        for name, value in [('name', 'coretemp'), ('temp3_label', 'Package id 0'), ('temp3_input', '51000')]:
            (hwmon / name).write_text(value)
        configs = case.root / 'configs'
        configs.mkdir()
        config = dict(model='resnet18', batch_size=1, threads=1, warmup_images=2,
            panel_images=4, panel_cycles=2, environment_label='fixture-readiness',
            output_directory='artifacts/results/fixture', rapl_zone='unused-fixture')
        import yaml
        (configs / 'laptop_cpu_energy_readiness.yaml').write_text(yaml.safe_dump(config))
        runtime = yaml.safe_load((ROOT / 'configs/laptop_smoke.yaml').read_text())
        runtime.update(groups=[dict(checkpoint_root='models', checkpoint_audit='audit.json')],
                       manifest='manifest.json', binding='binding.json', dataset_root='.')
        (configs / 'laptop_smoke.yaml').write_text(yaml.safe_dump(runtime))
        original_recorder = runner.BoundaryRecorder
        start = CounterEndpoint(1000000, 0, 1, 'package-0', 10000000)
        # Use real monotonic bounds for the tiny fixture, not a physical counter.
        import time
        def fake_read():
            tick = time.perf_counter_ns()
            return CounterEndpoint(1000000, tick, tick, 'package-0', 10000000)
        for fail_stop in (False, True):
            counter = unittest.mock.Mock()
            if fail_stop:
                counter.read.side_effect = [fake_read(), fake_read(), PermissionError('lost after inference')]
            else:
                counter.read.side_effect = fake_read
            with patch.object(runner, 'IntelPackageCounter', return_value=counter), \
                 patch.object(runner, 'BoundaryRecorder', side_effect=lambda c: original_recorder(c, hwmon=hwmon.parent)), \
                 patch.object(runner, 'IntelTemperatureTelemetry', return_value=IntelTemperatureTelemetry(hwmon.parent)), \
                 patch('energy_benchmark.benchmark.real_data.load_checkpoint', return_value=case.loaded):
                result = runner.run(case.root, execute=True)
            energy = json.loads(Path(result['energy_file']).read_text())
            inference = json.loads(Path(result['result_file']).read_text())
            self.assertEqual(energy['inference_run_id'], inference['run_id'])
            self.assertEqual(inference['statistics']['measured_images'], 8)
            self.assertEqual(energy['plan']['status'], 'resolved_readiness_plan')
            self.assertEqual(len(energy['temperature_boundaries']), 3)
            if fail_stop:
                self.assertEqual(result['status'], 'energy_unavailable')
                self.assertIsNone(result['energy']['energy_j'])
            else:
                self.assertEqual(result['status'], 'completed')
                self.assertEqual(result['package_temperatures_c'], [51, 51, 51])

    def test_endpoints_bracket_real_runner_and_exclude_temperature_reads(self):
        # Reuse the existing five-image fixture with a tiny mean-only classifier.
        spec = importlib.util.spec_from_file_location('cpu_readiness_real_fixture', ROOT / 'tests/test_real_data.py')
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        case = fixture.RealDataTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        zone = case.root / 'rapl'
        zone.mkdir()
        for name, value in [('name', 'package-0'), ('max_energy_range_uj', '10000000'), ('energy_uj', '1000000')]:
            (zone / name).write_text(value)
        counter = IntelPackageCounter(zone, clock_ns=case.clock)
        recorder = runner.BoundaryRecorder(counter, hwmon=case.root / 'hwmon')
        bounds = []
        from energy_benchmark.benchmark.real_data import run_real_data, RealDataConfig
        with patch('energy_benchmark.benchmark.real_data.load_checkpoint', return_value=case.loaded):
            result = run_real_data(RealDataConfig(batch_size=1, warmup=1, iterations=3, threads=1),
                case.root/'checkpoint', case.audit, case.manifest, case.binding, case.root,
                recorder, case.system, clock_ns=case.clock, before_measured=recorder.start_energy,
                after_measured=lambda a,b: bounds.extend([a,b]))
        self.assertEqual(recorder.count, 3)
        energy = account_package_energy(recorder.start, recorder.end, *bounds,
                                        result['statistics']['measured_images'])
        self.assertIsNotNone(energy['energy_j'])
        self.assertGreater(energy['boundary_gap_upper_bound_s'], 0)
        self.assertEqual(result['statistics']['measured_images'], 3)
