"""Small synthetic invariants only; no checkpoint loading or device work."""
import math,unittest
from copy import deepcopy
from energy_benchmark.benchmark import v6_reproduction as v

def solve(a,b):
    # Closed-form elimination for fixtures, independent of the real replay's solver.
    m=[list(row)+[value] for row,value in zip(a,b)]
    for i in range(len(b)):
        x=m[i][i];m[i]=[v/x for v in m[i]]
        for j in range(len(b)):
            if j!=i:
                x=m[j][i];m[j]=[u-x*w for u,w in zip(m[j],m[i])]
    return [r[-1] for r in m]

class ReproductionTests(unittest.TestCase):
    def rows(self):
        rows=[]
        for n in range(3):
            for b in [1,2,4]:
                y=math.exp(n+.1*b)
                r=dict(condition_id=f'm{n}:batch={b}',model=f'm{n}',family_group=f'g{n}',batch_size=b,
                    run_ids=[f'm{n}-{b}-{i}' for i in range(3)],y=y,y_repeat_values=[y,y,y])
                r.update({k:float(n+1) for k in set(v.CORE+v.REFERENCE)});r.update(batch_is_2=int(b==2),batch_is_4=int(b==4));rows.append(r)
        return rows
    def test_family_and_repeat_integrity(self):
        rows=self.rows();v.validate_rows(rows,['y'])
        for key,value in [('family_group','other'),('batch_size',8),('batch_is_4',1),('y',1.)]:
            changed=deepcopy(rows);changed[0][key]=value
            with self.assertRaises(ValueError):v.validate_rows(changed,['y'])
        changed=deepcopy(rows);changed[1]['run_ids']=changed[0]['run_ids']
        with self.assertRaisesRegex(ValueError,'Run reused'):v.validate_rows(changed,['y'])
    def test_nested_split_and_fold_scaler(self):
        rows=self.rows()
        for group,train,test in v.folds(rows):
            self.assertFalse({r['model'] for r in train}&{r['model'] for r in test})
            fitted=v.fit(train,['ln_macs'],'y',1.,solve)
            old=fitted['means'][:];test[0]['ln_macs']=99999
            self.assertEqual(v.fit(train,['ln_macs'],'y',1.,solve)['means'],old)
        fitted=v.fit([dict(condition_id='a',x=5.,y=2.),dict(condition_id='b',x=5.,y=2.)],['x'],'y',1.,solve)
        self.assertEqual(fitted['scales'],[1.]);self.assertAlmostEqual(v.predict(fitted,dict(x=8.)),2.)
    def test_metrics_and_constant_target(self):
        rows=[dict(actual=1.,predicted=1.,family_group='a'),dict(actual=2.,predicted=3.,family_group='a'),dict(actual=4.,predicted=2.,family_group='b')]
        s=v.scores(rows);self.assertAlmostEqual(s['mae'],1.);self.assertEqual(s['mape_percent'],100/3)
        self.assertEqual(s['median_ape_percent'],50.);self.assertEqual(s['p90_ape_percent'],50.)
        self.assertEqual(s['equal_family_mae'],1.25);self.assertEqual(s['worst_family_mae'],2.)
        self.assertIsNone(v.scores([dict(actual=2.,predicted=3.,family_group='a')])['r2'])
    def test_replay_is_deterministic_and_positive(self):
        a=v.replay(self.rows(),['y'],solve);b=v.replay(self.rows(),['y'],solve)
        self.assertEqual(a,b);self.assertEqual(len(a['predictions']),27)
        self.assertTrue(all(p['predicted']>0 for p in a['predictions']))
        for fold in a['outer']:
            for f in fold['selected_fits'].values():
                self.assertTrue(all(not c.startswith(fold['held_out_family'].replace('g','m')+':') for c in f['training_condition_ids']))

if __name__=='__main__':unittest.main()
