"""Campaign fixtures: no real model, counter, sysfs writes or subprocess work."""
import copy
from datetime import UTC, datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import yaml

from energy_benchmark.benchmark import intel_cpu_campaign as campaign
from energy_benchmark.benchmark import intel_cpu_suite as suite
from energy_benchmark.measurement.intel_rapl import CounterEndpoint


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = yaml.safe_load((suite.ROOT / 'configs/intel_cpu_protocol.yaml').read_text())
        _, draft = suite.schedules(self.config)
        self.config.update(protocol_id=campaign.PROTOCOL,
                           output_directory='artifacts/results/campaign-fixture')
        source = self.root / 'source.py'
        source.write_text('preserved fixture source')
        checkpoint = self.root / 'checkpoint.pt'
        checkpoint.write_bytes(b'fixture checkpoint, never loaded')
        self.environment = {'os': 'Linux', 'architecture':'x86_64', 'kernel':'fixture',
            'cpu_model':'fixture CPU', 'python':'3.14.4', 'packages':dict(campaign.VERSIONS)}
        self.plan = {'schema_version':'1.0', 'protocol_id':campaign.PROTOCOL,
            'config':self.config, 'schedule':[{**r,'treatment':'on'} for r in draft],
            'input_hashes':{'source.py':suite.digest(source)},
            'checkpoints':{m:{'path':'checkpoint.pt','sha256':suite.digest(checkpoint),
                               'audit':'audit.json'} for m in self.config['models']},
            'environment':self.environment, 'scope':{'thermal_admission':False},
            'registered_at_utc':datetime.now(UTC).isoformat()}

    def outcome(self, entry):
        return {'entry':entry, 'status':'completed', 'run_id':str(entry['sequence_index']),
            'statistics':{'measured_images':300, 'measured_batches':300//entry['batch_size'],
                'wall_clock_measured_duration_s':3.+entry['round']/10,
                'summed_inference_duration_s':2., 'mean_latency_ms':10.},
            'dataset':{'unique_measured_images':100,'completed_panel_cycles':3},
            'energy':{'energy_j':6.+entry['round'], 'energy_j_per_processed_image':(6.+entry['round'])/300,
                'domain':'package-0','source_kind':'hardware_reported_counter',
                'boundary_gap_upper_bound_s':.0003},
            'temperatures_c':[84,90,93]}

    def register(self):
        result = campaign.register(self.plan, self.root)
        return Path(result['plan_file'])

    def test_registration_is_exclusive_and_preserves_source_bytes(self):
        path = self.register()
        self.assertEqual((path.parent/'inputs/source.py').read_text(), 'preserved fixture source')
        loaded, seal = campaign.load_registration(path, self.root)
        self.assertEqual(loaded, self.plan)
        self.assertEqual(seal['plan_sha256'], suite.digest(path))
        with self.assertRaises(FileExistsError):
            self.register()

    def test_plan_and_snapshot_tampering_rejected(self):
        path = self.register()
        saved = path.read_bytes()
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'seal'):
            campaign.load_registration(path, self.root)
        path.write_bytes(saved)
        (path.parent/'inputs/source.py').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'snapshot changed'):
            campaign.load_registration(path, self.root)

    def test_same_180_jobs_equal_image_work_and_no_hidden_pilot_dispatch(self):
        rows = campaign.expected_schedule(self.plan)
        self.assertEqual(len(rows),180)
        self.assertTrue(all(r['treatment']=='on' for r in rows))
        for r in rows:
            self.assertEqual(r['batch_size']*r['warmup'],40)
            self.assertEqual(r['batch_size']*r['iterations'],300)
        modified = copy.deepcopy(self.plan)
        modified['schedule'][0]['batch_size'] = 4
        with self.assertRaises(ValueError):
            campaign.expected_schedule(modified)

    def test_all_180_mock_workers_complete_three_retained_repeats(self):
        path = self.register()
        calls = []
        def launch(job_path, timeout, *, module):
            entry = json.loads(job_path.read_text())['entry']
            calls.append((entry, timeout, module))
            suite.save(job_path.parent/'outcome.json',self.outcome(entry))
        with patch.object(campaign,'environment',return_value=self.environment), \
             patch.object(campaign.IntelPackageCounter,'read'):
            result = campaign.execute(path,self.root,launch=launch)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['completed_count'],180)
        self.assertEqual(len(calls),180)
        self.assertTrue(all(t==1800 and m==campaign.MODULE for _,t,m in calls))
        summary = json.loads(Path(result['summary_file']).read_text())
        self.assertEqual(len(summary['conditions']),60)
        self.assertFalse(summary['thermal_admission'])
        self.assertEqual(summary['cooldown_seconds'],0)
        for condition in summary['conditions'].values():
            self.assertEqual(condition['completed_repeats'],3)
            self.assertEqual(len(condition['package_counter_j_per_image']['values']),3)
            self.assertIsNotNone(condition['package_counter_j_per_image']['sample_stddev'])
        with patch.object(campaign,'environment',return_value=self.environment), \
             patch.object(campaign.IntelPackageCounter,'read'), self.assertRaises(FileExistsError):
            campaign.execute(path,self.root,launch=launch)
        self.assertEqual(len(calls),180)

    def test_failure_stops_without_retry_and_retains_not_attempted_count(self):
        path = self.register()
        launch = Mock(side_effect=KeyboardInterrupt())
        with patch.object(campaign,'environment',return_value=self.environment), \
             patch.object(campaign.IntelPackageCounter,'read'):
            result = campaign.execute(path,self.root,launch=launch)
        launch.assert_called_once()
        self.assertEqual(result['status'],'aborted')
        self.assertEqual(result['not_attempted_count'],179)
        self.assertEqual(result['failed_count'],1)
        self.assertTrue((path.parent/'claim.json').exists())

    def test_zero_energy_is_retained_failed_not_filled_or_retried(self):
        path = self.register()
        def launch(job_path, timeout, *, module):
            entry = json.loads(job_path.read_text())['entry']
            outcome = self.outcome(entry)
            outcome['energy']['energy_j'] = 0
            suite.save(job_path.parent/'outcome.json',outcome)
        with patch.object(campaign,'environment',return_value=self.environment), \
             patch.object(campaign.IntelPackageCounter,'read'):
            result = campaign.execute(path,self.root,launch=launch)
        summary = json.loads(Path(result['summary_file']).read_text())
        self.assertEqual(result['status'],'aborted')
        self.assertEqual(summary['attempts'][0]['outcome']['energy']['energy_j'],0)
        self.assertEqual(summary['conditions'],{})

    def test_changed_sources_or_environment_fail_before_claim(self):
        path = self.register()
        wrong = {**self.environment,'kernel':'new kernel'}
        with patch.object(campaign,'environment',return_value=wrong), self.assertRaises(ValueError):
            campaign.execute(path,self.root,launch=Mock())
        self.assertFalse((path.parent/'claim.json').exists())
        (self.root/'source.py').write_text('changed live source')
        with patch.object(campaign,'environment',return_value=self.environment), self.assertRaises(ValueError):
            campaign.execute(path,self.root,launch=Mock())
        self.assertFalse((path.parent/'claim.json').exists())

    def test_malformed_worker_output_keeps_progress_summary(self):
        path = self.register()
        def launch(job_path, timeout, *, module):
            suite.save(job_path.parent/'outcome.json',{'status':'completed'})
        with patch.object(campaign,'environment',return_value=self.environment), \
             patch.object(campaign.IntelPackageCounter,'read'):
            result = campaign.execute(path,self.root,launch=launch)
        self.assertEqual(result['status'],'aborted')
        self.assertEqual(result['not_attempted_count'],179)
        self.assertTrue(Path(result['summary_csv']).exists())

    def test_partial_aggregate_retains_sd_null_and_mean_of_runs(self):
        a = self.plan['schedule'][0]
        b = {**a,'round':2,'sequence_index':99}
        attempts = [{**entry,'status':'completed','outcome':self.outcome(entry)} for entry in (a,b)]
        key = f"{a['model']}/batch-{a['batch_size']}"
        one = campaign.aggregate(attempts[:1])[key]
        self.assertIsNone(one['pipeline_ms_per_image']['sample_stddev'])
        both = campaign.aggregate(attempts)[key]
        self.assertAlmostEqual(both['pipeline_ms_per_image']['mean'],10.5)
        self.assertEqual(both['completed_repeats'],2)

    def test_worker_accepts_only_claimed_registered_job_once(self):
        path = self.register()
        directory = self.root/'artifacts/results/claimed/attempt_001'
        directory.mkdir(parents=True)
        job_path = directory/'job.json'
        _, seal = campaign.load_registration(path,self.root)
        suite.save(path.parent/'claim.json',{'output_directory':str(directory.parent),
                                           'plan_sha256':seal['plan_sha256']})
        suite.save(job_path,{'plan':self.plan,'entry':self.plan['schedule'][0],
            'registration_plan':str(path),'plan_sha256':seal['plan_sha256']})
        with patch.object(campaign,'environment',return_value=self.environment), \
             patch.object(suite,'worker',return_value={'fixture':True}) as worker:
            self.assertEqual(campaign.worker(job_path,self.root),{'fixture':True})
            self.assertEqual(worker.call_args.kwargs['result_type'],'intel_cpu_package_campaign_run')
            with self.assertRaises(FileExistsError):
                campaign.worker(job_path,self.root)
        worker.assert_called_once()

    def test_prepare_verifies_retained_pilot_evidence(self):
        pilot = self.root/'artifacts/pilot'
        (pilot/'review').mkdir(parents=True)
        suite.save(pilot/'summary.json',{'completed_count':8})
        suite.save(pilot/'plan.json',{'input_hashes':{}})
        (pilot/'review/REPORT.md').write_text('Preserved limitations')
        proof = {'status':'offline_record_checks_passed',
                 'source_and_raw_sha256':{'artifacts/pilot/summary.json':suite.digest(pilot/'summary.json')}}
        suite.save(pilot/'review/verification.json',proof)
        (self.root/'configs').mkdir()
        (self.root/'docs').mkdir()
        (self.root/'docs/INTEL_CPU_CAMPAIGN.md').write_text('fixture specification')
        (self.root/'docs/DECISIONS.md').write_text('fixture decisions')
        acquisition = {'protocol_id':campaign.PROTOCOL,'base_protocol':'configs/intel_cpu_protocol.yaml',
            'output_directory':'artifacts/results/acquisition','worker_timeout_seconds':1800,
            'pilot_directory':'artifacts/pilot'}
        (self.root/'configs/intel_cpu_campaign.yaml').write_text(yaml.safe_dump(acquisition))
        base = copy.deepcopy(self.plan)
        base['campaign_draft'] = [{k:v for k,v in row.items() if k!='treatment'} for row in self.plan['schedule']]
        base['config']['protocol_id']='intel-cpu-boundary-observer-pilot-v1'
        with patch.object(suite,'prepare',return_value=base), \
             patch.object(campaign,'environment',return_value=self.environment):
            prepared = campaign.prepare(self.root)
        self.assertEqual(len(prepared['schedule']),180)
        self.assertIn('docs/INTEL_CPU_CAMPAIGN.md', {Path(key).as_posix() for key in prepared['input_hashes']})
        (pilot/'summary.json').write_text('{"completed_count":7}')
        with patch.object(suite,'prepare',return_value=base), self.assertRaises(ValueError):
            campaign.prepare(self.root)

    def test_batch_four_uses_tiny_real_pipeline_with_300_ordered_images(self):
        spec = importlib.util.spec_from_file_location('campaign_tiny_fixture',suite.ROOT/'tests/test_real_data.py')
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        case = fixture.RealDataTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        data = json.loads(case.manifest.read_text())
        samples = []
        for i in range(100):
            original = data['samples'][i % 5]
            relative = str(Path(original['class_name']) / f'fixture-{i}.png')
            shutil.copyfile(case.root/original['relative_path'],case.root/relative)
            samples.append(dict(original,sample_id=str(i),split_position=i,relative_path=relative))
        data['samples'] = samples
        data['counts']['test'] = 100
        from energy_benchmark.data.manifest import canonical_hash
        data['assignment_sha256'] = canonical_hash(samples)
        case.manifest.write_text(json.dumps(data))
        binding = json.loads(case.binding.read_text())
        binding.update(manifest_sha256=hashlib.sha256(case.manifest.read_bytes()).hexdigest(),
                       assignment_sha256=data['assignment_sha256'])
        case.binding.write_text(json.dumps(binding))
        hwmon = case.root/'hwmon/hwmon9'
        hwmon.mkdir(parents=True)
        for name,value in [('name','coretemp'),('temp1_label','Package id 0'),('temp1_input','90000')]:
            (hwmon/name).write_text(value)
        plan = copy.deepcopy(self.plan)
        plan['runtime'] = yaml.safe_load((suite.ROOT/'configs/laptop_smoke.yaml').read_text())
        plan['runtime'].update(manifest='manifest.json',binding='binding.json',dataset_root='.')
        plan['checkpoints']['resnet18'].update(path='checkpoint.pt',audit='audit.json')
        entry = next(r for r in plan['schedule'] if r['model']=='resnet18' and r['batch_size']==4)
        directory = case.root/'job'
        directory.mkdir()
        path = directory/'job.json'
        suite.save(path,{'plan':plan,'entry':entry})
        calls = []
        class Counter:
            def read(inner):
                tick = time.perf_counter_ns()
                calls.append(tick)
                return CounterEndpoint(len(calls)*1000000,tick,tick,'package-0',10000000)
        original = suite.TreatmentTelemetry
        with patch.object(suite,'verify_inputs'), \
             patch.object(suite,'IntelPackageCounter',return_value=Counter()), \
             patch.object(suite,'TreatmentTelemetry',side_effect=lambda c:original(c,hwmon=hwmon.parent)), \
             patch.object(suite,'power_context',return_value=[]), \
             patch('energy_benchmark.benchmark.real_data.load_checkpoint',return_value=case.loaded):
            outcome = suite.worker(path,case.root,schedule_validator=campaign.expected_schedule,
                                   result_type='intel_cpu_package_campaign_run')
        campaign.validate_outcome(entry,outcome)
        self.assertEqual(outcome['statistics']['measured_batches'],75)
        self.assertEqual(outcome['dataset']['unique_measured_images'],100)
        self.assertEqual(outcome['temperatures_c'],[90,90,90])
        self.assertEqual(len(calls),2)
