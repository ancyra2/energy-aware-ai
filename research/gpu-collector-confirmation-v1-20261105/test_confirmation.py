import contextlib,io,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import isolation as m
class Tests(unittest.TestCase):
    def test_six_jobs_reversal(self):
        s=m.schedule();self.assertEqual(''.join(j['arm'] for j in s),'AGFFGA')
        for arm in 'AGF':self.assertEqual(sum(j['position'] for j in s if j['arm']==arm),4)
    def test_G_exactly_full_minus_total_energy(self):
        self.assertEqual(len(m.ARMS['G']),8);self.assertNotIn('energy_mj',m.ARMS['G'])
        self.assertEqual(m.ARMS['G'],[q for q in m.ARMS['F'] if q!='energy_mj']);self.assertIn('power_mw',m.ARMS['G'])
    def test_query_order_tick(self):
        for arm in ['G','F']:
            called=[];obs=m.Observer(arm,lambda q:called.append(q[0]));r=obs.tick()
            self.assertEqual(called,m.ARMS[arm]);self.assertEqual(list(r['fields']),m.ARMS[arm])
    def test_no_A_observer(self):
        class T:
            count=0
            def sample(self):self.count+=1
            def start_energy(self):pass
        class C:phase='test'
        self.assertIsNone(m.attach_observer(T(),C(),'A',.1))
    def test_private_bindings_do_not_mutate_legacy(self):
        self.assertNotIn('G',m.legacy.ARMS);self.assertNotIn('G',m.legacy.Observer.__init__.__globals__['ARMS'])
        self.assertEqual(m.legacy.VERSION,'gpu-query-isolation-v1-20261105')
        self.assertIs(m.worker.__code__,m.legacy.worker.__code__);self.assertIs(m.Observer.tick.__code__,m.legacy.Observer.tick.__code__)
        self.assertIs(m.validate_result.__code__,m.legacy.validate_result.__code__)
    def test_shared_original_loop_and_endpoint_protocol(self):
        from energy_benchmark.benchmark.nvidia_gpu_pilot import TreatmentTelemetry
        from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint
        for arm in ['A','G','F']:
            events=[]
            class C:
                phase='test'
                def read(self):events.append('energy');return GpuCounterEndpoint(100+len(events),1,2,'uuid','driver')
                def temperature(self):events.append('temperature');return 50
            t=TreatmentTelemetry(C(),True);o=m.attach_observer(t,t.counter,arm,.1)
            def started(obs):obs.thread=object()
            with patch.object(m.Observer,'start',started):t.sample();t.sample();t.start_energy();t.sample()
            self.assertEqual(events,['temperature','temperature','energy','energy','temperature'])
    def test_refuse_unapproved_run_before_check(self):
        with patch.object(m,'check',side_effect=AssertionError('no check')):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):m.cli(['--run'])
    def test_extension_and_other_arms_not_enabled(self):
        with self.assertRaises(ValueError):m.choose_stage({'schedule':m.schedule()},'extension')
        self.assertEqual({j['arm'] for j in m.schedule()},set('AGF'))
    def test_stop_after_failure_no_retry(self):
        with tempfile.TemporaryDirectory() as d:
            run=m.bind(m.run_stage,RESULTS=Path(d),sha=lambda _:'fixture',verify_protection=lambda:None)
            calls=[]
            def launch(j):calls.append(j['id']);return int(len(calls)==2)
            with contextlib.redirect_stdout(io.StringIO()):ok=run({'schedule':m.schedule()},'confirmation',launch=launch)
            self.assertFalse(ok);self.assertEqual(len(calls),2)
            self.assertEqual(m.read(Path(d)/'confirmation-summary.json')['not_attempted_count'],4)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(FileExistsError):run({'schedule':m.schedule()},'confirmation',launch=launch)
    def test_worker_finally_uses_G_mask_without_mutating_old_worker(self):
        self.assertEqual(m.worker.__globals__['ARMS']['G'],m.ARMS['G'])
        self.assertNotIn('G',m.legacy.worker.__globals__['ARMS'])
    def test_review_helper_reads_eight_G_calls_and_two_common_endpoints(self):
        import review_results
        calls=[]
        def item(i,api,role,start,end,thread):return {'call_id':i,'api':api,'role':role,'before_ns':start,'after_ns':end,'thread_ident':thread,'raw_value':1,'reason':None}
        calls=[item(1,'nvmlDeviceGetTotalEnergyConsumption','main_endpoint',1,2,1),item(2,'nvmlDeviceGetTotalEnergyConsumption','main_endpoint',110,111,1)]
        calls += [item(3+i,'nvmlDeviceGetTemperature','main_common',i*3,i*3+1,1) for i in range(3)]
        qs=[q for q in m.QUERIES if q[0] in m.ARMS['G']]
        calls += [item(6+i,q[1],'interval_observer',20+i*2,21+i*2,2) for i,q in enumerate(qs)]
        result=review_results.helpers.audit_calls(calls,[{'fields':{}}],'G',10,100)
        self.assertEqual(sum(result['interval_api_counts'].values()),8)
        self.assertNotIn('nvmlDeviceGetTotalEnergyConsumption',result['interval_api_counts'])
        self.assertEqual(result['all_api_counts']['nvmlDeviceGetTotalEnergyConsumption'],2)
    def test_no_torch_import(self):
        p=subprocess.run([sys.executable,'-c','import sys; import isolation; isolation.schedule(); assert "torch" not in sys.modules'],cwd=m.HERE,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
if __name__=='__main__':unittest.main()
