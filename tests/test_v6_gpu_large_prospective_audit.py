"""Score/denominator/complete-cohort guards using synthetic fixtures only."""
import unittest

import audit_v6_gpu_large_prospective_v1 as audit


class ProspectiveAuditTests(unittest.TestCase):
    def test_gpu_identity_and_tf32_policy_fail_closed(self):
        identity={'name':'fixture GPU','uuid':'fixture UUID','driver':'fixture driver'}
        meta={'device_name':identity['name'],'cuda_matmul_allow_tf32':False,
              'cudnn_allow_tf32':False,'cudnn_benchmark':False,'cudnn_deterministic':False}
        outcome={'gpu_identity':dict(identity)}
        audit.validate_gpu_identity(meta,outcome,identity)
        outcome['gpu_identity']['driver']='changed'
        with self.assertRaisesRegex(ValueError,'GPU name/UUID/driver mismatch'):
            audit.validate_gpu_identity(meta,outcome,identity)
        outcome['gpu_identity']=dict(identity);meta['cuda_matmul_allow_tf32']=True
        with self.assertRaisesRegex(ValueError,'FP32 policy mismatch'):
            audit.validate_gpu_identity(meta,outcome,identity)

    def test_metrics_preserve_negative_r2_and_error_direction(self):
        m=audit.metrics([1.,2.,3.],[3.,4.,5.])
        self.assertAlmostEqual(m['r2'],-5.)
        self.assertEqual(m['mae_ms_per_image'],2.)
        self.assertEqual(m['rmse_ms_per_image'],2.)
        self.assertEqual(m['mean_signed_error_ms_per_image'],2.)

    def fixture(self):
        rows=[]
        for model in range(6):
            for batch in (8,16,32,64):
                for repeat in (1,2,3):
                    rows.append({'model':str(model),'batch_size':batch,'repeat_index':repeat,
                        'run_id':f'{model}-{batch}-{repeat}','checkpoint_sha256':str(model),
                        'forward_ms_per_image':float(repeat),'pipeline_ms_per_image':float(repeat+1),
                        'device_energy_j_per_image':0.5})
        return rows

    def test_three_repeats_form_24_equal_weight_condition_means(self):
        grouped=audit.group_runs(self.fixture())
        self.assertEqual(len(grouped),24)
        self.assertTrue(all(g['forward_ms_per_image']==2. and g['pipeline_ms_per_image']==3. for g in grouped))
        self.assertTrue(all(g['forward_ms_per_image_sample_sd']==1. for g in grouped))

    def test_no_missing_or_duplicate_repeat_can_be_excluded(self):
        rows=self.fixture()
        with self.assertRaisesRegex(ValueError,'three unique repeats'):audit.group_runs(rows[:-1])
        rows[-1]['repeat_index']=2
        with self.assertRaisesRegex(ValueError,'three unique repeats'):audit.group_runs(rows)

    def test_forecast_identity_join_and_duplicates_fail_closed(self):
        conditions=audit.group_runs(self.fixture())
        f={'model':'0','batch_size':8,'target':'forward_ms_per_image','variant':'hybrid',
           'checkpoint_sha256':'wrong','predicted_ms_per_image':2.,'prediction_id':'fixture',
           'is_primary':True,'range_violations':[]}
        with self.assertRaisesRegex(ValueError,'checkpoint mismatch'):audit.score(conditions,[f])
        with self.assertRaisesRegex(ValueError,'Duplicate forecast'):audit.score(conditions,[f,f])

    def test_nonfinite_and_incomplete_metric_pairs_rejected(self):
        for actual,predicted in [([1.],[float('nan')]),([1.],[]),([0.],[1.])]:
            with self.assertRaises(ValueError):audit.metrics(actual,predicted)


if __name__=='__main__':unittest.main()
