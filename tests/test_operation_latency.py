"""Tiny numeric fixtures, meta adapters and fake clocks; no real operator panel."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from energy_benchmark.benchmark.cooldown import wait_for_temperature
from energy_benchmark.benchmark.operation_latency import (
    OperationTimingConfig, execution_order, latency_statistics, summarize_cases, time_calls,
)
from energy_benchmark.models.operation import prepare_operation, validate_output
from energy_benchmark.telemetry.base import TelemetrySample

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import run_pi_latency_characterization as runner


class Clock:
    def __init__(self):
        self.now = 0

    def ns(self):
        return self.now

    def sleep(self, seconds):
        self.now += round(seconds * 1e9)


class Provider:
    capabilities = {}

    def __init__(self, temperature=50):
        self.temperature = temperature
        self.reads = 0
        self.closed = False

    def sample(self):
        self.reads += 1
        return TelemetrySample(0, cpu_temperature_c=self.temperature)

    def close(self):
        self.closed = True


def tiny_silu():
    meta = dict(shape=[1, 2], stride=[2, 1], dtype="torch.float32", elements=2)
    return dict(operation="SiLU", module_config={"inplace": True},
                inputs=[dict(tensors=[meta], parameter_or_constant=False)],
                outputs=[meta], args=[{"input_index": 0}], kwargs={})


class TimingTests(unittest.TestCase):
    def test_accumulated_target_excludes_reset_and_stops_at_boundary(self):
        clock = Clock()
        calls = []
        def invoke():
            clock.now += 10
            calls.append(1)
        def reset():
            clock.now += 100
        result = time_calls(invoke, reset, OperationTimingConfig(target_timed_s=25e-9), clock_ns=clock.ns)
        self.assertEqual(result['latency_ns'], [10, 10, 10])
        self.assertEqual(result['statistics']['measured_wall_duration_s'], 330e-9)
        self.assertEqual(result['status'], 'completed')

    def test_timeout_and_call_cap_are_aborted(self):
        for timeout, maximum in ((1e-6, 2), (15e-9, 100)):
            clock = Clock()
            def invoke():
                clock.now += 10
            result = time_calls(invoke, lambda: None, OperationTimingConfig(
                target_timed_s=12e-9 if maximum == 100 else 100e-9,
                measured_wall_timeout_s=timeout, max_calls=maximum), clock_ns=clock.ns)
            # A long single operation can cross the wall timeout while meeting
            # the timed target. Deadline is checked before starting each block.
            self.assertEqual(result['status'], 'aborted' if maximum == 2 else 'completed')
        clock = Clock()
        result = time_calls(lambda: setattr(clock, 'now', clock.now + 1),
                            lambda: setattr(clock, 'now', clock.now + 100),
                            OperationTimingConfig(target_timed_s=50e-9, measured_wall_timeout_s=60e-9),
                            clock_ns=clock.ns)
        self.assertEqual(result['status'], 'aborted')
        self.assertIn('wall timeout', result['reason'])

    def test_nonpositive_timer_fails_closed(self):
        result = time_calls(lambda: None, lambda: None, OperationTimingConfig(), clock_ns=lambda: 0)
        self.assertEqual(result['status'], 'aborted')
        self.assertIsNone(result['statistics'])

    def test_invalid_config(self):
        for kwargs in ({'warmup_calls': True}, {'target_timed_s': float('nan')},
                       {'max_calls': 0}, {'control_calls': 0}, {'measured_wall_timeout_s': .5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OperationTimingConfig(**kwargs)

    def test_statistics_and_cv_retain_all_repeats(self):
        stats = latency_statistics([1000, 2000, 3000])
        self.assertEqual(stats['mean_latency_us'], 2)
        self.assertAlmostEqual(stats['p95_latency_us'], 2.9)
        runs = [dict(case_id='a', status='completed', statistics={'mean_latency_us': value}) for value in [1, 2, 3]]
        runs.append(dict(case_id='a', status='aborted'))
        summary = summarize_cases(runs)['a']
        self.assertEqual(summary['run_to_run_cv_percent'], 50)
        self.assertEqual(summary['completed_repeat_count'], 3)
        self.assertTrue(summary['cv_above_10_percent'])

    def test_deterministic_round_schedule(self):
        ids = [str(i) for i in range(12)]
        order = execution_order(ids, 3, 42)
        self.assertEqual(order, execution_order(ids, 3, 42))
        for round_index in range(1, 4):
            self.assertCountEqual([x['case_id'] for x in order if x['round'] == round_index], ids)
        self.assertNotEqual([x['case_id'] for x in order[:12]], [x['case_id'] for x in order[12:24]])
        with self.assertRaises(ValueError):
            execution_order(['a', 'a'], 3, 42)


class AdapterTests(unittest.TestCase):
    def test_all_registered_adapters_on_meta_only(self):
        _, panel = runner.load_config(runner.CONFIG)
        with torch.inference_mode():
            for case in panel['cases']:
                with self.subTest(case=case['case_id']):
                    descriptor = case['static_descriptor']
                    prepared = prepare_operation(descriptor, seed=42, device='meta')
                    for tensor, spec in zip(prepared.inputs, descriptor['inputs'], strict=True):
                        self.assertEqual(tensor.device.type, 'meta')
                        self.assertEqual(list(tensor.stride()), spec['tensors'][0]['stride'])
                    validate_output(prepared.invoke(), descriptor)

    def test_inplace_reset_and_determinism_tiny_tensor(self):
        with torch.inference_mode():
            prepared = prepare_operation(tiny_silu(), seed=42)
            other = prepare_operation(tiny_silu(), seed=42)
            self.assertTrue(torch.equal(prepared.inputs[0], other.inputs[0]))
            initial = prepared.inputs[0].clone()
            first = prepared.invoke().clone()
            self.assertFalse(torch.equal(first, initial))
            prepared.reset()
            self.assertTrue(torch.equal(prepared.inputs[0], initial))
            self.assertTrue(torch.equal(prepared.invoke(), first))

    def test_output_stride_difference_is_reported_not_converted(self):
        descriptor = tiny_silu()
        descriptor['outputs'][0]['stride'] = [1, 1]
        result = validate_output(torch.zeros(1, 2), descriptor)
        self.assertFalse(result['stride_matches_meta_audit'])
        descriptor['outputs'][0]['shape'] = [2, 2]
        with self.assertRaises(ValueError):
            validate_output(torch.zeros(1, 2), descriptor)

    def test_unsupported_operation_rejected(self):
        descriptor = tiny_silu()
        descriptor['operation'] = 'unknown'
        with self.assertRaises(ValueError):
            prepare_operation(descriptor, seed=42)

    def test_missing_options_match_pinned_torchvision_meta_modules(self):
        import torchvision
        with torch.device('meta'):
            bn = torchvision.models.efficientnet_b0(weights=None).features[2][0].block[3][1]
            ln = torchvision.models.convnext_tiny(weights=None).features[5][0].block[2]
        _, panel = runner.load_config(runner.CONFIG)
        actual_bn = prepare_operation(panel['cases'][5]['static_descriptor'], seed=42, device='meta').module
        actual_ln = prepare_operation(panel['cases'][6]['static_descriptor'], seed=42, device='meta').module
        for name in ('eps', 'momentum', 'affine', 'track_running_stats'):
            self.assertEqual(getattr(bn, name), getattr(actual_bn, name))
        for name in ('eps', 'elementwise_affine', 'normalized_shape'):
            self.assertEqual(getattr(ln, name), getattr(actual_ln, name))


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.config, _ = runner.load_config(runner.CONFIG)
        self.config['timing'] = dict(warmup_calls=2, target_timed_s=10e-9, control_calls=1)
        self.config['cooldown_seconds'] = 0

    def test_boundaries_and_no_measured_polling(self):
        clock = Clock()
        provider = Provider()
        with torch.inference_mode():
            prepared = prepare_operation(tiny_silu(), seed=42)
            real_invoke = prepared.invoke
            reads = []
            def invoke():
                reads.append(provider.reads)
                clock.now += 10
                return real_invoke()
            prepared.invoke = invoke
            gate = lambda p, policy, **kw: wait_for_temperature(p, policy, clock=lambda: clock.now / 1e9,
                                                               sleep=clock.sleep, **kw)
            result = runner.run_case({'static_descriptor': tiny_silu()}, self.config, {}, provider=provider,
                                     prepared=prepared, gate=gate, clock_ns=clock.ns)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual([t['phase'] for t in result['telemetry']],
                         ['before_cooldown', 'before_warmup', 'after_warmup', 'after_measured'])
        self.assertEqual(reads, [0, 1, 1, 2])  # validation, two warm-ups, one timed invocation
        self.assertTrue(provider.closed)
        json.dumps(result, allow_nan=False)

    def test_missing_temperature_aborts_before_warmup(self):
        provider = Provider(None)
        with torch.inference_mode():
            prepared = prepare_operation(tiny_silu(), seed=42)
            result = runner.run_case({'static_descriptor': tiny_silu()}, self.config, {},
                                     provider=provider, prepared=prepared)
        self.assertEqual(result['status'], 'aborted')
        self.assertIn('temperature unavailable', result['reason'])
        self.assertEqual(result['telemetry'][-1]['phase'], 'cooldown_last_check')
        self.assertNotIn('statistics', result)

    def test_configuration_hash_and_field_validation(self):
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            for field, value in [('panel_sha256', 'bad'), ('threads', 0), ('start_temp_max', None)]:
                config = copy.deepcopy(self.config)
                config[field] = value
                path.write_text(yaml.safe_dump(config))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    runner.load_config(path)

    def test_campaign_stops_after_failed_worker_and_preserves_schedule(self):
        config, panel = runner.load_config(runner.CONFIG)
        with tempfile.TemporaryDirectory() as directory:
            config['output_directory'] = directory
            with patch.object(runner.subprocess, 'run', return_value=type('Exit', (), {'returncode': 1})()) as launch:
                summary_path = runner.campaign(runner.CONFIG, config, panel)
            summary = json.loads(summary_path.read_text())
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(summary['status'], 'aborted')
            self.assertEqual(summary['aborted_run_count'], 1)
            self.assertEqual(summary['not_run_count'], 35)
            manifest = json.loads((summary_path.parent / 'manifest.json').read_text())
            self.assertEqual(len({x['run_id'] for x in manifest['execution_order']}), 36)
            self.assertEqual(manifest['config']['timing']['target_timed_s'], 1)

    def test_successful_campaign_uses_one_worker_per_repeat_and_writes_csv(self):
        import csv
        config, panel = runner.load_config(runner.CONFIG)
        def complete(command, **kwargs):
            path = Path(command[3])
            manifest = json.loads(path.read_text())
            attempt = manifest['execution_order'][int(command[5]) - 1]
            runner.save(path.parent / f"{attempt['run_id']}.json", {
                **attempt, 'status': 'completed', 'reason': None,
                'statistics': {'mean_latency_us': attempt['round']}})
            return type('Exit', (), {'returncode': 0})()
        with tempfile.TemporaryDirectory() as directory:
            config['output_directory'] = directory
            with patch.object(runner.subprocess, 'run', side_effect=complete) as launch, patch('builtins.print'):
                path = runner.campaign(runner.CONFIG, config, panel)
            summary = json.loads(path.read_text())
            self.assertEqual(launch.call_count, 36)
            self.assertEqual(summary['completed_run_count'], 36)
            self.assertEqual(summary['not_run_count'], 0)
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(len(summary['cases']), 12)
            for values in summary['cases'].values():
                self.assertEqual(values['repeat_mean_latency_us'], [1, 2, 3])
            with (path.parent / 'summary.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 12)
            self.assertEqual(rows[0]['completed_repeat_count'], '3')

    def test_plan_does_not_launch_workers(self):
        with patch.object(sys, 'argv', ['runner']), patch.object(runner, 'campaign') as run, patch('builtins.print'):
            self.assertEqual(runner.main(), 0)
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
