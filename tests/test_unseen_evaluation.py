"""Fixture-only scoring of fixed prospective predictions."""
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('unseen_evaluation',Path(__file__).resolve().parents[1]/'scripts/analyze_unseen_pi_validation.py')
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def runs():
    return [{'model':m,'batch_size':b,'round':r,'run_id':f'{m}-{b}-{r}',
             'measured_images':300,'wall_clock_measured_duration_s':float(r),
             'mean_latency_ms':float(r),'estimated_energy_per_image_j':float(r)}
            for m in a.FAMILIES for b in (1,2,4) for r in (1,2,3)]


def predictions(conditions):
    return [{'condition_id':c['condition_id'],'model':c['model'],'family':c['family'],
             'batch_size':c['batch_size'],'target':t,'predicted':c[t]['mean'], 'actual':None}
            for c in conditions for t in a.TARGETS]


class UnseenEvaluationTests(unittest.TestCase):
    def test_equal_run_means_and_sample_sd(self):
        conditions=a.derive_conditions(runs())
        self.assertEqual(len(conditions),9)
        energy=conditions[0]['estimated_energy_per_image_j']
        self.assertEqual(energy['mean'],2)
        self.assertEqual(energy['sample_sd'],1)
        self.assertEqual(energy['cv_percent'],50)
        self.assertAlmostEqual(conditions[0]['pipeline_ms_per_image']['mean'],1000*2/300)

    def test_missing_or_duplicate_repeat_fails(self):
        data=runs()
        with self.assertRaises(ValueError):a.derive_conditions(data[:-1])
        data[-1]=data[0]
        with self.assertRaises(ValueError):a.derive_conditions(data)

    def test_changed_denominator_fails(self):
        data=runs();data[0]['measured_images']=299
        with self.assertRaises(ValueError):a.derive_conditions(data)

    def test_join_does_not_mutate_sealed_predictions(self):
        c=a.derive_conditions(runs());p=predictions(c)
        rows=a.join_predictions(c,p)
        self.assertEqual(len(rows),18)
        self.assertTrue(all(x['actual'] is None for x in p))
        self.assertTrue(all(x['residual_predicted_minus_actual']==0 for x in rows))

    def test_nonpositive_prediction_is_retained(self):
        c=a.derive_conditions(runs());p=predictions(c);p[0]['predicted']=-1
        rows=a.join_predictions(c,p)
        self.assertEqual(rows[0]['predicted'],-1)
        self.assertEqual(rows[0]['signed_percentage_error'],-150)

    def test_incomplete_predictions_fail(self):
        c=a.derive_conditions(runs());p=predictions(c)
        with self.assertRaises(ValueError):a.join_predictions(c,p[:-1])
        p[-1]=p[0]
        with self.assertRaises(ValueError):a.join_predictions(c,p)

    def test_constant_target_r2_unavailable_and_exact_errors(self):
        c=a.derive_conditions(runs());rows=a.join_predictions(c,predictions(c))
        e=a.evaluation(rows)
        for t in a.TARGETS:
            self.assertEqual(e[t]['pooled']['mae'],0)
            self.assertIsNone(e[t]['pooled']['r2'])
            self.assertEqual(len(e[t]['per_family']),3)
            self.assertEqual(e[t]['equal_family_mae'],0)
