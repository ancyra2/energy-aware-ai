"""Fake launch/claim/loader/code-identity checks; no numeric HOLD forward."""
from contextlib import ExitStack,redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util,io,sys,tempfile,unittest
spec=importlib.util.spec_from_file_location('blind_readiness_test',Path(__file__).with_name('readiness.py'))
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)

class ReadinessTests(unittest.TestCase):
    def test_owner_ack_required_before_target_or_file_check(self):
        with patch.object(e,'check',side_effect=AssertionError('No access')),self.assertRaises(ValueError):e.run('intel')
        for args in [['--run','--dataset','intel'],['--run','--applications-closed'],['--run','--dataset','pi','--applications-closed']]:
            with patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit):e.cli(args)
    def test_exact_original_runtime_code_and_private_bindings(self):
        import prospective_v6_local_readiness_v2 as legacy
        p=dict(dataset='intel');v=legacy.acquire.__globals__['VERSION'];clone=e.adapted_acquire(p)
        self.assertIs(clone.__code__,legacy.acquire.__code__);self.assertEqual(legacy.acquire.__globals__['VERSION'],v)
        self.assertEqual(clone.__globals__['VERSION'],e.VERSION)
        self.assertIs(clone.__globals__['load_checkpoint'],e.strict_loader)
    def test_old_development_checkpoint_rejected_before_framework(self):
        p=e.read(e.PREP/'plans/g_short-bridge.json')['checkpoints']['resnet18']['path']
        with self.assertRaises(ValueError):e.strict_loader(e.ROOT/p,device='cpu')
    def test_parent_stop_on_first_failure_and_exclusive_claim(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);reg=root/'reg';results=root/'results';ds='intel'
            for p in [reg/'plans/intel.json',reg/'seal.json']:e.save(p,{})
            rows=[dict(sequence_index=i,model='fixture',batch_size=1,repeat_index=1) for i in [1,2,3]]
            p=dict(dataset=ds,stage='readiness',schedule=rows,workload={'worker_timeout_seconds':1},binding_sha256='fixture',forecast_lock_sha256='f')
            for k,v in [('ROOT',root),('REG',reg),('RESULTS',results)]:stack.enter_context(patch.object(e,k,v))
            stack.enter_context(patch.object(e,'check',return_value=p));stack.enter_context(patch.object(e.original,'bound',return_value={}))
            calls=[]
            def launch(path,timeout,*,module):
                row=e.read(path)['entry'];calls.append(row['sequence_index']);self.assertEqual(module,e.MODULE)
                if len(calls)==2:raise TimeoutError('fixture timeout')
                e.save(path.parent/'outcome.json',dict(status='completed',entry=row))
            with redirect_stdout(io.StringIO()):r=e.run(ds,applications_closed=True,launch=launch,capability=lambda p:{'energy_uj':1})
            self.assertEqual([r[k] for k in ['completed_count','failed_count','not_attempted_count']],[1,1,1]);self.assertEqual(calls,[1,2])
            with self.assertRaises(ValueError):e.run(ds,applications_closed=True,launch=launch,capability=lambda p:{})
    def test_worker_owner_claim_and_exclusivity_before_acquisition(self):
        for ack in [False,True]:
            with self.subTest(ack=ack),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);reg=root/'reg';results=root/'results';freg=root/'forecast';ds='intel';entry={'sequence_index':1}
                for path in [reg/'plans/intel.json',reg/'seal.json',freg/'forecast-lock.json',reg/'capabilities/intel.json']:e.save(path,{})
                p=dict(dataset=ds,schedule=[entry],binding_sha256='binding')
                claim=dict(version=e.VERSION,dataset=ds,stage='readiness',applications_closed=ack,plan_sha256=e.sha(reg/'plans/intel.json'),registration_seal_sha256=e.sha(reg/'seal.json'),forecast_lock_sha256=e.sha(freg/'forecast-lock.json'),binding_sha256='binding',source_capability_file='reg/capabilities/intel.json',source_capability_sha256=e.sha(reg/'capabilities/intel.json'))
                cp=reg/'claims/intel.json';e.save(cp,claim);path=results/'intel/attempt_001/job.json';e.save(path,dict(dataset=ds,stage='readiness',entry=entry,claim_sha256=e.sha(cp)))
                for k,v in [('ROOT',root),('REG',reg),('RESULTS',results),('FREG',freg)]:stack.enter_context(patch.object(e,k,v))
                stack.enter_context(patch.object(sys,'prefix',str(root/'.venv')));stack.enter_context(patch.object(e,'check',return_value=p))
                bound=stack.enter_context(patch.object(e.original,'bound',return_value={'environment':{}}));calls=[]
                def acquire(*args):calls.append(1);return dict(status='completed',entry=entry)
                if ack:
                    e.worker(path,acquisition=acquire)
                    with self.assertRaises(FileExistsError):e.worker(path,acquisition=acquire)
                    self.assertEqual(calls,[1])
                else:
                    with self.assertRaises(ValueError):e.worker(path,acquisition=acquire)
                    self.assertEqual(calls,[]);bound.assert_not_called()

if __name__=='__main__':unittest.main()
