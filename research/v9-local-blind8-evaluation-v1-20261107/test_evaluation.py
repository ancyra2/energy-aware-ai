"""Synthetic metric/join/repeat/batch-policy fixtures;no device or fits."""
from copy import deepcopy
import unittest
import evaluate as e

def fixture():
    rows=[];names=e.read(e.PLAN)['holdout_models']
    for ds,ref in e.SETS.items():
        for model in names:
            for b in ref['batches']:
                rows.append(dict(dataset=ds,model=model,batch_size=b,images=ref['images'],run_ids=[f'{ds}-{model}-{b}-{i}' for i in (1,2,3)],
                    repeat_values=[1.,2.,3.],actual=2.,sample_sd=1.,cv_percent=50.,forecast_actual_is_null=True,primary_route='v8::fixture',primary_prediction=2.1,predictions={'V8_joint':2.1}))
    return rows,names

class EvaluationFixtures(unittest.TestCase):
    def test_known_metric_values_negative_and_undefined_R2(self):
        rows=[dict(model=str(i),family_group=str(i),actual=float(i),predicted=float(i)+.5) for i in (1,2,3)]
        m=e.metrics(rows);self.assertEqual(m['r2'],.625);self.assertEqual(m['mae'],.5);self.assertEqual(m['rmse'],.5);self.assertAlmostEqual(m['mape_percent'],100*(.5+.25+1/6)/3)
        for r in rows:r['predicted']=10.
        self.assertEqual(e.metrics(rows)['r2'],-96.)
        self.assertIsNone(e.metrics(rows[:1])['r2'])
    def test_no_nonfinite_zero_or_missing_labels(self):
        for value in [0,None,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):e.metrics([dict(model='x',family_group='x',actual=value,predicted=1.)])
    def test_complete80_means_and_240_unique_repeats(self):
        rows,names=fixture();e.validate_join(rows,names)
        with self.assertRaises(ValueError):e.validate_join(rows[:-1],names)
        for key,value in [('images',12000),('actual',2.5),('cv_percent',0),('forecast_actual_is_null',False)]:
            bad=deepcopy(rows);bad[0][key]=value
            with self.assertRaises(ValueError):e.validate_join(bad,names)
    def test_duplicate_repeats_and_protocol_reuse_rejected(self):
        rows,names=fixture();bad=deepcopy(rows);bad[0]['run_ids'][1]=bad[0]['run_ids'][0]
        with self.assertRaises(ValueError):e.validate_join(bad,names)
        bad=deepcopy(rows);bad[-1]['run_ids']=bad[0]['run_ids']
        with self.assertRaises(ValueError):e.validate_join(bad,names)
    def test_batch_forecast_choice_ignores_test_actual_and_prefers_largest_tie(self):
        rows=[dict(batch_size=1,predicted=1.,actual=5.),dict(batch_size=2,predicted=1.+1e-14,actual=.1),dict(batch_size=4,predicted=2.,actual=10.)]
        self.assertEqual(e.selected_batch(rows),2)
        for r in rows:r['actual']=1000/r['batch_size']
        self.assertEqual(e.selected_batch(rows),2)
    def test_training_only_policy_is_architecture_normalized(self):
        rr=[dict(model=m,batch_size=b,targets={'energy_j_per_image':{'mean':x}}) for m,vs in [('a',[1.,2.,3.]),('b',[10.,1.,2.])] for b,x in zip((1,2,4),vs)]
        self.assertEqual(e.training_policy(rr,[1,2,4]),2)
        for r in rr:r['targets']['energy_j_per_image']['mean']=1.
        self.assertEqual(e.training_policy(rr,[1,2,4]),4)
    def test_architecture_and_family_balancing_explicit(self):
        rows=[dict(model='many',family_group='f1',actual=1.,predicted=2.)]*8+[dict(model='one',family_group='f2',actual=1.,predicted=11.)]
        m=e.metrics(rows);self.assertEqual(m['architecture_balanced_mae'],5.5);self.assertEqual(m['equal_family_mae'],5.5);self.assertEqual(m['mae'],2.)
    def test_no_fitting_frameworks(self):
        import sys
        self.assertFalse({'torch','torchvision','timm','pynvml'}&set(sys.modules))
if __name__=='__main__':unittest.main()
