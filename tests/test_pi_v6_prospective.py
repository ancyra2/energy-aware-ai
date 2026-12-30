"""Pi handoff guards and fake lifecycle tests; no real Pi/CNN/observer."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

import pi_v6_prospective as pi


class PiProspectiveTests(unittest.TestCase):
    def test_exact_original_main_and_first_round_readiness(self):
        original=pi.read(pi.ROOT/pi.PI_PLAN);stages=pi.plans()
        self.assertEqual(stages['main']['schedule'],original['schedule'])
        self.assertEqual(stages['main']['workload'],original['workload'])
        self.assertEqual(len(stages['readiness']['schedule']),18)
        self.assertEqual(stages['readiness']['schedule'],original['schedule'][:18])
        for p in stages.values():
            self.assertEqual(p['workload']['start_temp_max'],58)
            self.assertEqual(p['workload']['batch_sizes'],[1,2,4])
            for e in p['schedule']:
                self.assertEqual(e['warmup']*e['batch_size'],40)
                self.assertEqual(e['iterations']*e['batch_size'],300)

    def test_file_preparation_has_no_host_capture_or_inference(self):
        with patch.object(pi.original,'target_environment',side_effect=AssertionError('No host capture')), \
             patch.object(pi.original,'load_checkpoint',side_effect=AssertionError('No checkpoint load')):
            record=pi.prepare()
        self.assertEqual(len(record['plans']['main']['schedule']),54)

    def test_launch_gates_before_any_file_or_host_access(self):
        with self.assertRaisesRegex(ValueError,'Owner'):pi.run('main',applications_closed=False)
        for args in (['--run'],['--readiness'],['--applications-closed']):
            with patch('sys.stderr'),self.assertRaises(SystemExit):pi.cli(args)
        with patch.object(pi,'check',return_value={'fixture':True}) as check,patch('builtins.print'):
            pi.cli([])
        check.assert_called_once()

    def test_environment_drift_fails_before_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);pi.save(root/pi.REG/'seal.json',{'fixture':True})
            pi.save(root/pi.BINDING,{'environment':{'fixture':1},'registration_seal_sha256':pi.digest(root/pi.REG/'seal.json'),
                                    'original_pi_plan_sha256':pi.PI_PLAN_SHA})
            with self.assertRaisesRegex(ValueError,'environment changed'):
                pi.bound_environment(root,capture=lambda r:{'fixture':2})

    def test_fake_dispatch_stops_preserves_failure_and_rejects_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);pi.save(root/pi.REG/'seal.json',{'fixture':True});pi.save(root/pi.BINDING,{'fixture':True})
            plan={'dataset':'pi','result_directory':str(pi.RESULTS/'readiness'),
                  'workload':{'worker_timeout_seconds':1},'schedule':[
                      {'sequence_index':i,'model':'fixture','batch_size':1,'repeat_index':1} for i in (1,2,3)]}
            calls=[]
            def launch(job,timeout,*,module):
                calls.append(job);self.assertEqual(module,pi.MODULE)
                if len(calls)==2:raise TimeoutError('fixture stop')
                pi.save(job.parent/'outcome.json',{'status':'completed','entry':pi.read(job)['entry']})
            with patch.object(pi,'check',return_value={}),patch.object(pi,'bound_environment',return_value={}), \
                 patch.object(pi,'plans',return_value={'readiness':plan}),patch('sys.stderr',io.StringIO()):
                result=pi.run('readiness',root,applications_closed=True,launch=launch,capability=lambda *a:{'fixture':True})
                self.assertEqual([result[k] for k in ('completed_count','failed_count','not_attempted_count')],[1,1,1])
                with self.assertRaisesRegex(ValueError,'already claimed'):
                    pi.run('readiness',root,applications_closed=True,launch=launch,capability=lambda *a:{})
            self.assertEqual(len(calls),2)

    def test_corrected_pi_acquire_preserves_original_energy_executor(self):
        from test_prospective_v6_runtime import LifecycleTests
        fixture=LifecycleTests();fixture.setUp()
        try:
            p,e=fixture.plan('pi',1)
            config=pi.read(pi.ROOT/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json')['runs'][0]['config_json']
            pi.save(fixture.root/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json',{'runs':[{'config_json':config}]})
            pi.save(fixture.root/'configs/powerjoular.lock.json',pi.read(pi.ROOT/'configs/powerjoular.lock.json'))
            raw=fixture.root/'inference.json';pi.save(raw,fixture.result(p,e))
            summary=fixture.root/'summary.json';pi.save(summary,{'files':{'inference_json':str(raw),'inference_csv':'fixture.csv'}})
            adapter=Mock()
            with patch.object(pi,'real_data_adapter',return_value=adapter), \
                 patch('energy_benchmark.benchmark.energy_run.execute',return_value={'status':'completed','summary_file':str(summary)}) as execute:
                outcome=pi.acquire(p,e,fixture.root,fixture.root)
            args,kwargs=execute.call_args
            self.assertIs(kwargs['run_once'],adapter);self.assertTrue(kwargs['first_attempt'])
            for key in ('start_temp_max','cooldown_seconds','settling_seconds','observer_startup_seconds','observer_stop_seconds','post_measurement_seconds'):
                self.assertEqual(args[0]['config'][key],config[key])
            self.assertEqual(outcome['source_kind'],'model_estimate');self.assertFalse(outcome['local_physical_validation'])
        finally:fixture.doCleanups()


if __name__=='__main__':unittest.main()
