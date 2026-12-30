"""Corrected main wiring: file-only registration and fake hardware fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import prospective_v6_main_v2 as current
from energy_benchmark.benchmark import prospective_v6_campaign as base


class MainAdapterTests(unittest.TestCase):
    def test_original_code_objects_defaults_and_globals_preserved(self):
        original = base.acquire.__globals__['real_data_adapter']
        functions = current.runtime()
        for key in ('run', 'worker', 'dispatch', 'acquire'):
            self.assertIs(functions[key].__code__, getattr(base, key).__code__)
        self.assertIs(functions['acquire'].__globals__['real_data_adapter'], current.real_data_adapter)
        self.assertIs(base.acquire.__globals__['real_data_adapter'], original)
        self.assertEqual(functions['dispatch'].__globals__['MODULE'], current.MODULE)
        self.assertEqual(base.MODULE, 'energy_benchmark.benchmark.prospective_v6_campaign')
        self.assertIsNot(functions['worker'].__kwdefaults__['acquisition'], base.acquire)
        self.assertIs(functions['run'].__kwdefaults__['capture'], base.target_environment)

    def test_cli_cannot_launch_without_dataset_and_acknowledgement(self):
        for args in (['--run'], ['--run', '--dataset', 'intel'], ['--dataset', 'pi'], ['--applications-closed']):
            with patch('sys.stderr'), patch.object(current, 'runtime', side_effect=AssertionError('No run')), \
                 self.assertRaises(SystemExit):
                current.cli(args)

    def test_file_only_default_and_local_plans_exactly_match_base(self):
        with patch.object(current, 'runtime', side_effect=AssertionError('No runtime')), \
             patch.object(current, 'check', return_value={'fixture': True}) as check, patch('builtins.print'):
            current.cli([])
        check.assert_called_once_with(dataset=None)
        plan = current.prepare()
        self.assertFalse(plan['pi_enabled'])
        self.assertEqual(plan['datasets'], ['intel', 'gpu_short', 'gpu_long', 'gpu_large'])
        self.assertEqual(sum(len(base.check(dataset=ds)['schedule']) for ds in current.DATASETS), 234)

    def test_supplemental_registration_rejects_changed_live_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); (root/'fixture.py').write_text('original')
            def prepare(root):
                return {'input_hashes': {'fixture.py': current.digest(root/'fixture.py')}}
            with patch.object(current, 'prepare', side_effect=prepare), \
                 patch.object(base, 'check', return_value={'schedule': []}):
                current.register(root)
                (root/'fixture.py').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'source/readiness changed'):
                    current.check(root)

    def test_fake_main_parent_worker_exclusive_claims_and_module(self):
        from test_prospective_v6_runtime import RegistrationTests
        fixture = RegistrationTests(); fixture.setUp()
        try:
            binding = fixture.binding(); receipt, _ = fixture.readiness(binding)
            with patch.object(current, 'check', side_effect=lambda root, ds: base.check(root, ds)):
                runtime = current.runtime(fixture.root)
            calls = []
            def launch(job, timeout, *, module):
                self.assertEqual(module, current.MODULE); calls.append(job)
                runtime['worker'](job, fixture.root, capture=lambda *a: fixture.environment,
                    acquisition=lambda p, e, d, r: {'status': 'completed', 'entry': e, 'fixture_only': True})
            result = runtime['run']('intel', receipt, fixture.root, applications_closed=True,
                capture=lambda *a: fixture.environment, launch=launch, capability_check=lambda *a: None)
            self.assertEqual(result['completed_count'], 1)
            with self.assertRaises(ValueError):
                runtime['run']('intel', receipt, fixture.root, applications_closed=True,
                    capture=lambda *a: fixture.environment, launch=launch, capability_check=lambda *a: None)
            self.assertEqual(len(calls), 1)
        finally:
            fixture.doCleanups()

    def test_corrected_acquire_keeps_original_intel_energy_boundaries(self):
        from test_prospective_v6_runtime import LifecycleTests
        from energy_benchmark.measurement.intel_rapl import CounterEndpoint
        from energy_benchmark.telemetry.base import TelemetrySample
        fixture = LifecycleTests(); fixture.setUp()
        try:
            plan, entry = fixture.plan(); counter = Mock()
            counter.read.side_effect = [CounterEndpoint(100,1,2,'package-0',1000000),
                                       CounterEndpoint(200,21,22,'package-0',1000000)]
            with patch.object(current, 'real_data_adapter', return_value=fixture.adapter(plan, entry)) as adapter, \
                 patch('energy_benchmark.measurement.intel_rapl.IntelPackageCounter', return_value=counter), \
                 patch('energy_benchmark.telemetry.intel.IntelTemperatureTelemetry.sample', return_value=TelemetrySample(timestamp_monotonic_s=0)), \
                 patch('energy_benchmark.telemetry.system_info.SystemInfoCollector.collect', return_value={}), \
                 patch('energy_benchmark.benchmark.intel_cpu_suite.power_context', return_value=[]):
                result = current.runtime(fixture.root)['acquire'](plan, entry, fixture.root, fixture.root)
            self.assertEqual(adapter.call_count, 1)
            self.assertEqual(counter.read.call_count, 2)
            self.assertEqual(len(result['temperature_boundaries']), 3)
            self.assertEqual(result['status'], 'completed')
            self.assertTrue((fixture.root/'instrument-boundaries.json').exists())
        finally:
            fixture.doCleanups()


if __name__ == '__main__':
    unittest.main()
