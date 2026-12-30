"""No-device rejection tests for the saved main audit and complete means."""
from copy import deepcopy
from pathlib import Path
import importlib.util,unittest
spec=importlib.util.spec_from_file_location('long_main_test_audit',Path(__file__).with_name('audit.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

class StageTests(unittest.TestCase):
    def setUp(self):
        self.plan=a.read(a.PREP/'plans/g_long-main.json')
        self.s=dict(version=a.campaign.VERSION,dataset='g_long',stage='main',status='completed',completed_count=72,failed_count=0,not_attempted_count=0,attempts=[{}]*72,claim_sha256='fixture')
    def test_complete_stage(self):a.check_stage(self.s,self.plan,'fixture')
    def test_partial_or_wrong_claim_cannot_pass(self):
        for key,value in [('status','aborted'),('completed_count',71),('failed_count',1),('attempts',[{}]*71),('claim_sha256','other')]:
            s=deepcopy(self.s);s[key]=value
            with self.assertRaises(ValueError):a.check_stage(s,self.plan,'fixture')

class ConditionTests(unittest.TestCase):
    def rows(self):
        return [dict(model=m,batch_size=b,repeat_index=r,run_id=f'{m}-{b}-{r}',gpu_device_counter_j_per_image=r,forward_ms_per_image=r,pipeline_ms_per_image=r,counter_to_nominal_power_integral_ratio=1.2) for m in a.DEV for b in [8,16,32,64] for r in [1,2,3]]
    def test_all24_means_keep_all_three_values_and_sample_cv(self):
        cs=a.summarize_runs(self.rows());self.assertEqual(len(cs),24)
        self.assertTrue(all(c['gpu_device_counter_j_per_image']==2 and c['gpu_device_counter_j_per_image_cv_percent']==50 and c['gpu_device_counter_j_per_image_values']==[1,2,3] for c in cs))
    def test_missing_duplicate_or_holdout_is_rejected(self):
        with self.assertRaises(ValueError):a.summarize_runs(self.rows()[:-1])
        for key,value in [('repeat_index',2),('model',a.HOLD[0]),('batch_size',4)]:
            rs=self.rows();rs[0][key]=value
            with self.assertRaises(ValueError):a.summarize_runs(rs)
    def test_invalid_target_not_dropped_or_imputed(self):
        for v in [0,None,float('nan'),float('inf')]:
            rs=self.rows();rs[0]['gpu_device_counter_j_per_image']=v
            with self.assertRaises(ValueError):a.summarize_runs(rs)
    def test_unavailable_nominal_integral_not_substituted_as_energy(self):
        rs=self.rows();rs[0]['counter_to_nominal_power_integral_ratio']=None
        cs=a.summarize_runs(rs);self.assertIsNone(cs[0]['counter_to_nominal_integral_ratio_median']);self.assertEqual(cs[0]['gpu_device_counter_j_per_image'],2)

class RawGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        review=a.load('long_main_test_saved_helpers',a.ROOT/'research/v8-40cnn-local-review-v1-20261106/review_g_short_bridge.py');cls.helpers=review.load_helpers()
        p=a.read(a.PREP/'plans/g_long-main.json');f=a.ROOT/p['result_directory']/'attempt_001'
        cls.outcome=a.read(f/'outcome.json');cls.obs=a.read(f/'observer.json');cls.inst=a.read(f/'instrument-boundaries.json');cls.calls=a.read(f/'api-calls.json')['calls']
    def test_saved_record_passes_exact_query_and_energy_replay(self):
        api,power=a.check_g(self.outcome,self.obs,self.inst,self.calls,self.helpers)
        self.assertEqual(api['all_api_counts']['nvmlDeviceGetTotalEnergyConsumption'],2);self.assertGreater(power['energy_j'],0)
    def test_extra_energy_polling_is_rejected(self):
        calls=deepcopy(self.calls);calls.append(dict(api='nvmlDeviceGetTotalEnergyConsumption',role='interval_observer'))
        with self.assertRaisesRegex(ValueError,'Extra energy'):a.check_g(self.outcome,self.obs,self.inst,calls,self.helpers)
    def test_raw_api_endpoint_mismatch_rejected(self):
        calls=deepcopy(self.calls);next(c for c in calls if c['role']=='main_endpoint')['raw_value']+=1
        with self.assertRaisesRegex(ValueError,'Endpoint API'):a.check_g(self.outcome,self.obs,self.inst,calls,self.helpers)
    def test_denominator_or_nonadvancing_counter_rejected(self):
        for kind in ['denominator','nonadvancing']:
            o=deepcopy(self.outcome);inst=deepcopy(self.inst)
            if kind=='denominator':o['energy']['processed_images']=300
            else:o['energy']['end']['energy_mj']=o['energy']['start']['energy_mj'];inst['end']=deepcopy(o['energy']['end'])
            with self.assertRaisesRegex(ValueError,'arithmetic'):a.check_g(o,self.obs,inst,self.calls,self.helpers)
    def test_changed_mask_or_query_selector_rejected(self):
        obs=deepcopy(self.obs);obs['interval_energy_queries']=True
        with self.assertRaises(ValueError):a.check_g(self.outcome,obs,self.inst,self.calls,self.helpers)
        calls=deepcopy(self.calls);next(c for c in calls if c['role']=='interval_observer' and c['api']=='nvmlDeviceGetClockInfo')['scalar_arguments']=[999]
        with self.assertRaises(ValueError):a.check_g(self.outcome,self.obs,self.inst,calls,self.helpers)
if __name__=='__main__':unittest.main()
