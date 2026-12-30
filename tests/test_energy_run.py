"""Prospective command fixture tests. No CNN, real observer, sensors or waiting."""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from energy_benchmark.benchmark.energy_run import execute, prepare, main
from energy_benchmark.measurement.observer import digest
from energy_benchmark.measurement.powerjoular_adapter import PINNED_BINARY_SHA256
from energy_benchmark.telemetry.base import TelemetrySample

ROOT=Path(__file__).resolve().parents[1]


class Telemetry:
    capabilities={}
    def sample(self):return TelemetrySample(timestamp_monotonic_s=0,cpu_temperature_c=50)


class EnergyRunTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);self.root=Path(temp.name)
        self.now=0
        self.closed=0
        c=yaml.safe_load((ROOT/'configs/energy_run.yaml').read_text())
        c.update(panel_images=4,panel_cycles=1,warmup_images=2,batch_size=2)
        self.plan={'config':c,'paths':{k:str(self.root/k) for k in ('output_directory','checkpoint','checkpoint_audit','manifest','binding','dataset_root')},
             'binary':str(self.root/'binary'),'input_hashes':{},'lock':{'version':'1.1.1','binary_sha256':PINNED_BINARY_SHA256,'model_id':'rbp5b1.0-64'}}
        test=self
        class FakeObserver:
            def __init__(self,binary,directory,**kwargs):
                self.directory=directory;self.csv=directory/'raw.csv';self.started=False
            def start(self):
                self.started=True;self.directory.mkdir()
                self.csv.write_text('Date,CPU Utilization,Total Power,CPU Power,GPU Power\n'+''.join(
                    f'2026-01-01 00:00:{i:02d},0.5,99,2,97\n' for i in range(5)))
            def assert_alive(self):
                if not self.started:raise RuntimeError('not started')
            def close(self):test.closed+=1
            def sidecar(self,**kwargs):
                return {'status':'completed','reason':None,'raw_files':{'raw.csv':{'sha256':digest(self.csv),'path':str(self.csv)}}}
        self.factory=FakeObserver
        self.anchors=iter([{'clock':'perf_counter_ns','before_ns':0,'after_ns':0,'utc':'2026-01-01T00:00:00+00:00'},
            {'clock':'perf_counter_ns','before_ns':4000000000,'after_ns':4000000000,'utc':'2026-01-01T00:00:04+00:00'}])

    def sleep(self,seconds):self.now+=seconds

    def fake_run(self,config,*args,**kwargs):
        kwargs['before_warmup']()
        kwargs['before_measured']()
        kwargs['after_measured'](1000000000,3000000000)
        return {'schema_version':'1.1','result_type':'checkpoint_image_inference','run_id':'replaced','started_at_utc':'2026-01-01T00:00:00+00:00',
                'runtime_metadata':{'model_name':'resnet18','device':'cpu','dtype':'float32','checkpoint_sha256':'fixture','config':asdict(config)},
                'dataset':{'manifest_sha256':'fixture'},'statistics':{'measured_images':4,'measured_batches':2,
                 'mean_latency_ms':900,'wall_clock_measured_duration_s':2}}

    def run_fixture(self,**overrides):
        kwargs={'run_once':self.fake_run,'provider':Telemetry(),'system':object(),'observer_factory':self.factory,
                'check':lambda *a:{},'sleep':self.sleep,'clock':lambda:self.now,'anchor':lambda:next(self.anchors)}
        kwargs.update(overrides)
        return execute(self.plan,**kwargs)

    def test_complete_run_links_json_csv_and_preserves_raw(self):
        report=self.run_fixture()
        self.assertEqual(report['status'],'completed')
        self.assertEqual(report['estimation_status'],'estimated_under_assumptions')
        self.assertEqual(report['metrics']['estimated_total_energy_j'],4)
        self.assertEqual(report['metrics']['estimated_energy_per_image_j'],1)
        summary=json.loads(Path(report['summary_file']).read_text())
        for key in ('inference_json','estimate_json'):
            self.assertEqual(json.loads(Path(summary['files'][key]).read_text())['run_id'],report['run_id'])
        estimate=json.loads(Path(summary['files']['estimate_json']).read_text())
        self.assertIsNone(estimate['window']['timing_uncertainty_s'])
        with Path(summary['files']['estimate_csv']).open() as stream:
            row=next(csv.DictReader(stream))
        self.assertEqual(row['status'],'estimated_under_assumptions')
        self.assertEqual(row['timing_mode'],'nominal_write_time')
        self.assertEqual(row['timing_uncertainty_s'],'')
        self.assertEqual(self.now,12)  # 10s settling plus 2s tail; fake clock only.

    def test_strict_mode_preserves_performance_but_no_estimate(self):
        self.plan['config']['timing_mode']='strict'
        report=self.run_fixture()
        self.assertEqual(report['status'],'completed_with_unavailable_estimate')
        self.assertTrue(all(v is None for v in report['metrics'].values()))
        summary=json.loads(Path(report['summary_file']).read_text())
        self.assertTrue(Path(summary['files']['inference_json']).exists())

    def test_inference_failure_cleans_observer_and_records_reason(self):
        def failure(*args,**kwargs):
            kwargs['before_warmup']()
            raise RuntimeError('fixture inference failure')
        report=self.run_fixture(run_once=failure)
        self.assertEqual(report['status'],'aborted')
        self.assertIn('fixture inference failure',report['reason'])
        self.assertGreater(self.closed,0)
        self.assertIsNone(report['metrics'])

    def test_input_change_aborts_before_preflight(self):
        p=self.root/'input';p.write_text('a');self.plan['input_hashes']={str(p):digest(p)};p.write_text('b')
        def forbidden(*a):raise AssertionError('must not probe')
        result=self.run_fixture(check=forbidden)
        self.assertIn('Pinned input changed',result['reason'])
        self.assertEqual(result['status'],'aborted')

    def test_failed_observer_preserves_inference(self):
        original=self.factory
        class Failed(original):
            def sidecar(self,**kwargs):
                d=super().sidecar(**kwargs);d.update(status='failed',reason='fixture observer failure');return d
        report=self.run_fixture(observer_factory=Failed)
        self.assertEqual(report['status'],'aborted')
        d=json.loads(Path(report['summary_file']).read_text())
        self.assertTrue(Path(d['files']['inference_json']).exists())
        self.assertNotIn('estimate_json',d['files'])

    def test_cli_without_run_never_executes(self):
        with patch('energy_benchmark.benchmark.energy_run.prepare',return_value={'status':'planned_only'}), \
             patch('energy_benchmark.benchmark.energy_run.execute') as run, patch('builtins.print'):
            self.assertEqual(main([]),0)
        run.assert_not_called()

    def test_invalid_configuration_rejected_before_file_loading(self):
        original=self.plan['config']
        for changes in ({'batch_size':0},{'timing_mode':'guess'},{'panel_images':3},
                        {'post_measurement_seconds':float('nan')},{'extra':1},{'start_temp_max':None},
                        {'allow_approximate_alignment':False},{'post_settling_policy':'abort'}):
            p=self.root/'invalid.yaml';p.write_text(yaml.safe_dump({**original,**changes}))
            with self.subTest(changes=changes),self.assertRaises(ValueError):prepare(p)
