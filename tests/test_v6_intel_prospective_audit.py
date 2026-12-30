"""Score/denominator/complete-cohort guards using synthetic fixtures only."""
import unittest

import audit_v6_intel_prospective_v1 as audit


class ProspectiveAuditTests(unittest.TestCase):
    def test_metrics_preserve_negative_r2_and_error_direction(self):
        m=audit.metrics([1.,2.,3.],[3.,4.,5.])
        self.assertAlmostEqual(m['r2'],-5.)
        self.assertEqual(m['mae_ms_per_image'],2.)
        self.assertEqual(m['rmse_ms_per_image'],2.)
        self.assertEqual(m['mean_signed_error_ms_per_image'],2.)

    def fixture(self):
        rows=[]
        for model in range(6):
            for batch in (1,2,4):
                for repeat in (1,2,3):
                    rows.append({'model':str(model),'batch_size':batch,'repeat_index':repeat,
                        'run_id':f'{model}-{batch}-{repeat}','checkpoint_sha256':str(model),
                        'forward_ms_per_image':float(repeat),'pipeline_ms_per_image':float(repeat+1),
                        'package_energy_j_per_image':0.5})
        return rows

    def test_three_repeats_form_18_equal_weight_condition_means(self):
        grouped=audit.group_runs(self.fixture())
        self.assertEqual(len(grouped),18)
        self.assertTrue(all(g['forward_ms_per_image']==2. and g['pipeline_ms_per_image']==3. for g in grouped))
        self.assertTrue(all(g['forward_ms_per_image_sample_sd']==1. for g in grouped))

    def test_no_missing_or_duplicate_repeat_can_be_excluded(self):
        rows=self.fixture()
        with self.assertRaisesRegex(ValueError,'three unique repeats'):audit.group_runs(rows[:-1])
        rows[-1]['repeat_index']=2
        with self.assertRaisesRegex(ValueError,'three unique repeats'):audit.group_runs(rows)

    def test_forecast_identity_join_and_duplicates_fail_closed(self):
        conditions=audit.group_runs(self.fixture())
        f={'model':'0','batch_size':1,'target':'forward_ms_per_image','variant':'hybrid',
           'checkpoint_sha256':'wrong','predicted_ms_per_image':2.,'prediction_id':'fixture',
           'is_primary':True,'range_violations':[]}
        with self.assertRaisesRegex(ValueError,'checkpoint mismatch'):audit.score(conditions,[f])
        with self.assertRaisesRegex(ValueError,'Duplicate forecast'):audit.score(conditions,[f,f])

    def test_nonfinite_and_incomplete_metric_pairs_rejected(self):
        for actual,predicted in [([1.],[float('nan')]),([1.],[]),([0.],[1.])]:
            with self.assertRaises(ValueError):audit.metrics(actual,predicted)


if __name__=='__main__':unittest.main()
