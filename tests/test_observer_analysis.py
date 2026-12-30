"""Offline analysis fixtures; no real benchmark data or hardware access."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('observer_analysis',ROOT/'scripts/analyze_observer_pilot.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ObserverAnalysisTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        phases=[{'phase':p,'snapshot':{'cpu_temperature_c':50}} for p in ('before_warmup','after_warmup','after_measured')]
        result={'run_id':'fixture','batches':[{'forward_latency_ns':1000000,'sample_ids':['a']}],
                'statistics':{'mean_latency_ms':1,'wall_clock_measured_duration_s':.002,'pipeline_images_per_s':500},
                'dataset':{},'runtime_metadata':{'checkpoint_sha256':'fixture'},'telemetry':phases}
        self.result=self.root/'result.json';self.result.write_text(json.dumps(result))
        self.summary=self.root/'summary.json'
        self.data={'result_type':'observer_overhead_pilot','campaign_id':'fixture','pairs':[],
                   'attempts':[{'sequence_index':1,'status':'completed','condition':'observer_off','model':'resnet18',
                    'run_id':'fixture','result_file':str(self.result),'statistics':result['statistics'],'settling_actual_s':10}]}
        self.summary.write_text(json.dumps(self.data))

    def test_trace_statistics_and_hashes(self):
        result=module.analyze(self.summary)
        self.assertEqual(result['runs'][0]['blocks_25_mean_ms'],[1])
        self.assertEqual(result['source_hashes'][str(self.result)],module.sha(self.result))

    def test_mismatched_mean_is_rejected(self):
        self.data['attempts'][0]['statistics']['mean_latency_ms']=2
        self.summary.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError,'Summary mean'):
            module.analyze(self.summary)

    def test_aborted_run_is_retained(self):
        self.data['attempts'][0]['status']='aborted'
        self.summary.write_text(json.dumps(self.data))
        result=module.analyze(self.summary)
        self.assertEqual(result['runs'][0]['status'],'aborted')
        self.assertNotIn('mean_latency_ms',result['runs'][0])
