"""Synthetic target/real static-metadata fixtures; no device or actual-cost fit."""
from copy import deepcopy
import io,math,sys,unittest
import core as c
import data,study,verify

def fixture(dataset=c.DATASETS[0]):
    batches=(1,2,4);features=c.read(c.FEATURE/'development-model-batch.json');p=c.read(c.PLAN);rows=[]
    for f in features:
        b=f['batch_size']
        if b not in batches:continue
        name=f['model'];value=.1+f['v6_features']['total_macs_per_image']/1e9+1/b;tm=10*value
        rows.append(dict(condition_id=f'{dataset}::{name}:batch={b}',model=name,family_group=p['family_groups'][name],dataset_id=dataset,role='development32',batch_size=b,
            checkpoint_sha256=f['checkpoint_sha256'],repeat_run_ids=[f'{dataset}-{name}-{b}-{i}' for i in [1,2,3]],features=f['v6_features'],v6_features=f['v6_features'],new_features=f['new_features'],
            targets={c.ENERGY:dict(mean=value,values=[value]*3,sample_sd=0.,sample_cv_percent=0.),c.TIME:dict(mean=tm,values=[tm]*3,sample_sd=0.,sample_cv_percent=0.),c.QUOTIENT:dict(mean=value/(tm/1000))}))
    return sorted(rows,key=lambda r:r['condition_id'])

class GuardTests(unittest.TestCase):
    def test_missing_duplicate_repeats_and_summary_rejected(self):
        rows=fixture()
        for change in ('missing','duplicate','sd','cv'):
            bad=deepcopy(rows)
            if change=='missing':bad[0]['repeat_run_ids'].pop()
            elif change=='duplicate':bad[0]['repeat_run_ids'][1]=bad[0]['repeat_run_ids'][0]
            elif change=='sd':bad[0]['targets'][c.ENERGY]['sample_sd']=None
            else:bad[0]['targets'][c.ENERGY]['sample_cv_percent']=100.
            with self.assertRaises(ValueError):data.validate_rows(bad,c.DATASETS[0])
    def test_full_protocol_grids_and_wrong_batch_rejected(self):
        for ds in c.DATASETS:data.validate_rows(fixture(ds),ds)
        rows=fixture();rows[0]['batch_size']=8
        with self.assertRaises(ValueError):data.validate_rows(rows,c.DATASETS[0])
    def test_holdout_or_protocol_pooling_rejected(self):
        rows=fixture()[:4];y=[1.]*4;c.train_guard(rows,y)
        for key,value in [('model',c.read(c.PLAN)['holdout_models'][0]),('role','holdout_static_only'),('dataset_id','g_long')]:
            r=deepcopy(rows);r[0][key]=value
            with self.assertRaises(ValueError):c.train_guard(r,y)
    def test_all_batches_stay_on_one_side_of_family(self):
        rows=fixture();folds=list(c.folds(rows));self.assertEqual(len(folds),18)
        for _,tr,te in folds:c.split_guard(tr,te)
        tr,te=folds[0][1:];bad=deepcopy(te);bad[0]['repeat_run_ids'][0]=tr[0]['repeat_run_ids'][0]
        with self.assertRaises(ValueError):c.split_guard(tr,bad)
    def test_architecture_balanced_selection_not_repeat_weighted(self):
        rows=[dict(model='many',actual=1,predicted=2)]*8+[dict(model='one',actual=1,predicted=11)]
        self.assertEqual(c.architecture_mae(rows),5.5)
    def test_exact_ties_follow_frozen_candidate_order(self):
        cs=c.candidates();self.assertEqual(c.choose({x['id']:1 for x in cs},cs),cs[0])
    def test_candidate_budget_and_scope_unchanged(self):
        cs=c.candidates();r,b,t=c.references();self.assertEqual(len(cs)+2*len(r)+len(b)+1,23)
        self.assertEqual(len(cs),12);self.assertEqual(len(c.v8.groups(cs)['V8_joint']),10)
        self.assertEqual(23*(1+18+math.comb(18,2)),3956)
        self.assertFalse(any('interpolation' in k or 'division' in k for x in cs for k in c.feature_columns(x)))

class NumericalTests(unittest.TestCase):
    def test_reused_code_object_and_fit_cache(self):
        e=study.Engine(io.StringIO());rows=fixture();candidate=c.candidates()[2]
        s=e.obtain(rows,'v8',candidate);self.assertIsNotNone(s);self.assertIs(s,e.obtain(rows[::-1],'v8',candidate));self.assertEqual(len(e.cache),1)
        self.assertIs(c.fit_v8.__code__,c.v8.fit.__code__)
    def test_ridge_independent_replay_and_coefficients(self):
        rows=fixture();e=study.Engine(io.StringIO());s=e.obtain(rows,'v8',c.candidates()[2]);self.assertFalse(e.failures)
        verify.audit_state(s,rows,{});verify.close(verify.replay(s,rows),c.v8.predict(s,rows))
    def test_nonnegative_kkt_and_scope(self):
        rows=fixture();e=study.Engine(io.StringIO());s=e.obtain(rows,'v8',next(x for x in c.candidates() if x['kind']=='B' and x['alpha']==1));self.assertFalse(e.failures)
        self.assertTrue(all(x>=0 for x in s['beta']));verify.audit_state(s,rows,{})
    def test_physics_rate_and_product_components_same_context(self):
        rows=fixture();e=study.Engine(io.StringIO());time=e.obtain(rows,'time',c.references()[2]);q=e.obtain(rows,'quotient',c.references()[0][0])
        self.assertFalse(e.failures);self.assertEqual(time['training_condition_ids'],q['training_condition_ids'])
        verify.audit_state(time,rows,{});verify.audit_state(q,rows,{})
        verify.close(verify.replay(time,rows),c.timing.predict(time,rows)['values'])
    def test_hybrid_uses_exact_new_context_base(self):
        rows=fixture();e=study.Engine(io.StringIO());candidate=next(x for x in c.candidates() if x['kind']=='C');s=e.obtain(rows,'v8',candidate);self.assertFalse(e.failures)
        base=s['base'];index={(rows[0]['dataset_id'],'base',candidate['base_id'],tuple(base['training_condition_ids'])):base}
        verify.audit_state(s,rows,index);self.assertEqual(len(e.cache),2)
    def test_test_labels_do_not_enter_prediction(self):
        rows=fixture();_,tr,te=next(c.folds(rows));e=study.Engine(io.StringIO());s=e.obtain(tr,'v8',c.candidates()[2]);before=c.v8.predict(s,te)
        altered=deepcopy(te)
        for r in altered:r['targets'][c.ENERGY]['mean']=1e20;r['targets'][c.TIME]['mean']=1e-20
        verify.close(before,c.v8.predict(s,altered))
    def test_metric_values_independently_match(self):
        pp=[dict(model=str(i),family_group=str(i%2),actual=float(i+1),predicted=float(i+1)+.25) for i in range(6)]
        a=study.scalar_metrics(pp);b=verify.independent_scores(pp)
        for key,value in b.items():verify.close(a[key],value)
        self.assertAlmostEqual(a['mae'],.25)
    def test_no_framework(self):self.assertFalse({'torch','torchvision','timm','pynvml'}&set(sys.modules))
if __name__=='__main__':unittest.main()
