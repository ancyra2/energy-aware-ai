"""Fake-only direct Pi phases,portable target,source replay and packet fixtures."""
from pathlib import Path
from copy import deepcopy
from contextlib import ExitStack,redirect_stdout
from unittest.mock import patch
import io,json,sys,tempfile,unittest
import support as s
c=s.load('pi_direct_fixtures_campaign',s.HERE/'campaign.py');a=s.load('pi_direct_fixtures_audit',s.HERE/'audit.py');p=s.load('pi_direct_fixtures_packet',s.HERE/'packet.py')

class PiFixtures(unittest.TestCase):
    def test_owner_ack_stage_and_no_readiness_cli(self):
        with patch.object(c,'check',side_effect=AssertionError('No access')),self.assertRaises(ValueError):c.run('main')
        for args in [['--run','--stage','main'],['--run','--applications-closed'],['--run','--stage','readiness','--applications-closed']]:
            with patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit):c.cli(args)
    def test_fake_direct_both_phases_stop_first_failure_and_keep_claim(self):
        for stage in ('main','test'):
            with self.subTest(stage=stage),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);reg=root/'reg';assets=root/'assets';results=root/'results'
                for path in (reg/'seal.json',reg/'target.json',assets/'seal.json',assets/'plans'/f'{stage}.json'):s.save(path,{})
                plan=dict(dataset='pi',stage=stage,schedule=[dict(sequence_index=i,model='fixture',batch_size=1,repeat_index=i) for i in (1,2,3)],workload={'worker_timeout_seconds':1})
                for k,v in [('REG',reg),('ASSETS',assets),('RESULTS',results)]:stack.enter_context(patch.object(s,k,v))
                stack.enter_context(patch.object(c,'check',return_value=plan));stack.enter_context(patch.object(c,'bound',return_value={}));stack.enter_context(patch.object(c,'prepare_test',return_value='f'))
                calls=[]
                def launch(path,timeout,*,module):
                    job=s.read(path);calls.append(job['entry']['sequence_index']);self.assertEqual(module,c.MODULE)
                    if len(calls)==2:raise TimeoutError('Synthetic failure')
                    s.save(path.parent/'outcome.json',dict(status='completed',entry=job['entry']))
                with redirect_stdout(io.StringIO()):result=c.run(stage,applications_closed=True,launch=launch,capability=lambda p:{})
                self.assertEqual([result[k] for k in ('completed_count','failed_count','not_attempted_count')],[1,1,1]);self.assertEqual(calls,[1,2])
                self.assertFalse(s.read(reg/'claims'/f'{stage}.json')['readiness_performed'])
                with self.assertRaises(ValueError):c.run(stage,applications_closed=True,launch=launch,capability=lambda p:{})
    def test_original_pi_acquire_code_object_and_compact_config_binding(self):
        from energy_benchmark.benchmark import prospective_v6_campaign as legacy
        old=legacy.acquire.__globals__['read'];captured=[]
        def binder(fn,**kwargs):
            captured.append((fn,kwargs));return lambda *a:{'fixture':True}
        with patch.object(c,'bind',side_effect=binder),patch.object(c,'real_data_adapter',return_value='fake-adapter'):
            self.assertEqual(c.acquire(dict(stage='main'),{},s.ROOT/'fixture'),{'fixture':True})
        self.assertIs(captured[0][0].__code__,legacy.acquire.__code__);self.assertEqual(captured[0][1]['VERSION'],s.VERSION);self.assertIs(legacy.acquire.__globals__['read'],old)
    def test_private_loader_rejects_wrong_stage_before_framework(self):
        identities=s.read(s.ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106/model-identities.json')
        with tempfile.TemporaryDirectory() as tmp,patch.object(s,'ASSETS',Path(tmp)):
            s.save(s.ASSETS/'identities.json',identities);row=next(r for r in identities['models'] if r['model']==s.DEV[0])
            with self.assertRaises(ValueError):c.strict_loader(s.ROOT/row['checkpoint_path'],allowed=s.HOLD)
            with self.assertRaises(ValueError):c.strict_loader(s.ROOT/row['checkpoint_path'],device='cuda')
    def test_native_environment_relocation_only_and_drift_rejected(self):
        from energy_benchmark.benchmark import prospective_v6_campaign as legacy
        from energy_benchmark.benchmark import environment as env
        expected=s.read(s.ROOT/'docs/analysis/pi5-v4-prospective-plan-20261014/environment.json');actual=dict(pi_snapshot=deepcopy(expected),runtime_environment={'OMP_NUM_THREADS':None})
        actual['pi_snapshot']['signature']['python_executable']['requested_path']=str(s.ROOT/'.venv/bin/python');actual['pi_snapshot']['signature_sha256']=env._digest(actual['pi_snapshot']['signature'])
        original_read=s.read
        def read(path):return expected if Path(path)==s.ASSETS/'environment-reference.json' else original_read(path)
        with patch.object(legacy,'target_environment',return_value=actual),patch.object(s,'read',side_effect=read),patch.object(sys,'prefix',str(s.ROOT/'.venv')):
            self.assertEqual(c.environment(),actual)
            actual['pi_snapshot']['signature']['system']['kernel']='changed-kernel';actual['pi_snapshot']['signature_sha256']=env._digest(actual['pi_snapshot']['signature'])
            with self.assertRaises(ValueError):c.environment()
    def test_missing_forecast_blocks_test_before_binding_and_capability(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp)
            for key,value in [('REG',root/'reg'),('RESULTS',root/'results')]:stack.enter_context(patch.object(s,key,value))
            stack.enter_context(patch.object(c,'check',return_value={}))
            stack.enter_context(patch.object(c,'prepare_test',side_effect=ValueError('No24forecasts')));bound=stack.enter_context(patch.object(c,'bound',side_effect=AssertionError('No native access')))
            with self.assertRaises(ValueError):c.run('test',applications_closed=True)
            bound.assert_not_called();self.assertFalse((root/'reg').exists())
    def test_genuine54_and72_condition_means(self):
        for stage,models in [('main',s.DEV),('test',s.HOLD)]:
            rows=[dict(model=m,batch_size=b,repeat_index=i,run_id=f'{m}-{b}-{i}',energy_j_per_image=float(i),pipeline_ms_per_image=float(i)*10) for m in models for b in (1,2,4) for i in (1,2,3)]
            cells=a.aggregate(rows,stage);self.assertEqual(len(cells),len(models)*3);self.assertEqual(cells[0]['mean_j_per_image'],2.);self.assertEqual(cells[0]['energy_cv_percent'],50.)
            rows[0]['run_id']=rows[1]['run_id']
            with self.assertRaises(ValueError):a.aggregate(rows,stage)
    def test_packet_roundtrip_idempotency_conflict_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)/'source'):
            source=s.ROOT/'artifacts/fixture/data.json';s.save(source,{'fixture':True});folder=Path(tmp)/'packet';receiver=Path(tmp)/'receiver'
            p.pack(folder,[source],'fixture');r=p.restore(folder,receiver);self.assertEqual(r['new_files'],1);self.assertEqual(p.restore(folder,receiver)['new_files'],0)
            (receiver/'artifacts/fixture/data.json').write_text('conflict')
            with self.assertRaises(ValueError):p.restore(folder,receiver)
            for name in ('../escape','/absolute','artifacts/../../escape'):
                with self.assertRaises(ValueError):p.safe(receiver,name)
    def test_packet_corruption_is_rejected_before_restore(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(s,'ROOT',Path(tmp)/'source'):
            source=s.ROOT/'artifacts/fixture/data.json';s.save(source,{'fixture':True});folder=Path(tmp)/'packet';p.pack(folder,[source],'fixture')
            (folder/'support.tar.gz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):p.restore(folder,Path(tmp)/'receiver')
    def test_saved_old_pi_energy_replay_without_sensor(self):
        row=next(r for r in s.read(s.ROOT/'artifacts/analysis/v7-energy-v1-20261104/runs.json') if r['dataset']=='pi')
        _,estimate,_,_=a.replay((s.ROOT/row['energy_file']).parent)
        self.assertAlmostEqual(estimate['metrics']['estimated_total_energy_j']/300,row['energy_j_per_image'])
    def test_no_real_framework(self):self.assertFalse({'torch','torchvision','timm','pynvml'}&set(sys.modules))
if __name__=='__main__':unittest.main()
