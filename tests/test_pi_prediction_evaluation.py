"""Tiny numerical fixtures for the frozen offline regression protocol."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
with patch.object(sys, 'path', [str(SCRIPTS), *sys.path]):
    spec = importlib.util.spec_from_file_location('evaluate_pi_prediction', SCRIPTS / 'evaluate_pi_prediction.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)


def fixture():
    return [{'condition_id': f'{model}:b{batch}', 'model': model, 'family': family,
             'parameter_count': (i+1)*1000, 'batch_size': batch,
             m.TARGETS[0]: (i+1)/batch, m.TARGETS[1]: (i+1)*10/batch}
            for i, (model, family) in enumerate(m.FAMILIES.items()) for batch in (1, 2, 4)]


class EvaluationTests(unittest.TestCase):
    def test_orthogonal_closed_form_ridge(self):
        x = [[math.exp(a), math.exp(b)] for a,b in [(-1,-1),(-1,1),(1,-1),(1,1)]]
        y = [math.exp(2+3*math.log(a)+4*math.log(b)) for a,b in x]
        fit = m.fit_ridge(x,y)
        self.assertAlmostEqual(fit['log_target_intercept'],2)
        self.assertAlmostEqual(fit['coefficients'][0],12/5)
        self.assertAlmostEqual(fit['coefficients'][1],16/5)
        self.assertAlmostEqual(m.predict_ridge(fit,[1,1]),math.exp(2))

    def test_constant_features_and_target(self):
        fit = m.fit_ridge([[3,4]]*3,[7]*3)
        self.assertEqual(fit['coefficients'],[0,0])
        self.assertAlmostEqual(m.predict_ridge(fit,[1000,1000]),7)

    def test_collinear_features_satisfy_normal_equations(self):
        x = [[v,v] for v in (1,2,4,8)]
        fit = m.fit_ridge(x,[1,4,16,64])
        self.assertAlmostEqual(fit['coefficients'][0],fit['coefficients'][1])
        z = [(math.log(row[0])-fit['log_feature_means'][0])/fit['log_feature_scales'][0] for row in x]
        rhs = sum(a*(math.log(y)-fit['log_target_intercept']) for a,y in zip(z,[1,4,16,64]))
        self.assertAlmostEqual(9*fit['coefficients'][0],rhs)

    def test_reject_invalid_values(self):
        for value in (0,-1,float('nan'),float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                m.fit_ridge([[1,2],[2,3]],[1,value])

    def test_held_out_values_do_not_change_training_fit(self):
        rows=fixture()
        _,fits,_=m.evaluate(rows,m.folds(rows))
        for r in rows:
            if r['family']=='resnet':
                r['parameter_count'] *= 10000
                r[m.TARGETS[0]] *= 1000
        _,changed,_=m.evaluate(rows,m.folds(rows))
        self.assertEqual([f for f in fits if f['held_out_family']=='resnet'],
                         [f for f in changed if f['held_out_family']=='resnet'])

    def test_complete_predictions_and_training_median(self):
        rows=fixture()
        predictions,fits,metrics=m.evaluate(rows,m.folds(rows))
        self.assertEqual(len(predictions),96)
        self.assertEqual(len(fits),10)
        self.assertEqual(len(metrics),24)
        for target in m.TARGETS:
            for method in ('training_median','log_ridge_alpha1'):
                p=[r for r in predictions if r['target']==target and r['method']==method]
                self.assertEqual(len({r['condition_id'] for r in p}),24)
        fit=fits[0]
        expected=m.statistics.median(r[m.TARGETS[0]] for r in rows if r['family']!='resnet')
        self.assertEqual(fit['training_target_median'],expected)

    def test_metrics_and_undefined_r2(self):
        result=m.scores([{'actual':1,'predicted':2},{'actual':3,'predicted':1}])
        self.assertEqual(result['mae'],1.5)
        self.assertAlmostEqual(result['rmse'],math.sqrt(2.5))
        self.assertEqual(result['r2'],-1.5)
        result=m.scores([{'actual':2,'predicted':2}]*3)
        self.assertIsNone(result['r2'])
        self.assertEqual(result['r2_unavailable_reason'],'Constant target')

    def test_fold_leakage_rejected(self):
        rows=fixture();folds=m.folds(rows)
        folds[0]['train_condition_ids'].append(folds[0]['test_condition_ids'][0])
        with self.assertRaisesRegex(ValueError,'Fold'):
            m.evaluate(rows,folds)

    def test_duplicate_condition_rejected(self):
        rows=fixture();rows[-1]=rows[0]
        with self.assertRaisesRegex(ValueError,'unique'):
            m.evaluate(rows,m.folds(rows))

    def test_export_integrity_reproduction_and_overwrite(self):
        import csv
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); dataset=root/'dataset'; dataset.mkdir()
            spec=root/'spec.md'; spec.write_text('frozen fixture specification')
            rows=fixture()
            with (dataset/'conditions.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            (dataset/'runs.csv').write_text('fixture provenance')
            manifest={'schema_version':'1.0','status':'audited_not_fitted',
                      'spec_sha256':m.digest(spec),'feature_columns':m.FEATURES,
                      'target_columns':list(m.TARGETS),'folds':m.folds(rows),
                      'output_hashes':{name:m.digest(dataset/name) for name in ('runs.csv','conditions.csv')}}
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            out=root/'out';out2=root/'out2'
            m.run(dataset,spec,out);m.run(dataset,spec,out2)
            for name in ('predictions.csv','evaluation.json'):
                self.assertEqual((out/name).read_bytes(),(out2/name).read_bytes())
            with self.assertRaisesRegex(ValueError,'exists'):
                m.run(dataset,spec,out)
            (dataset/'conditions.csv').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                m.run(dataset,spec,root/'out3')
            spec.write_text('changed protocol')
            with self.assertRaisesRegex(ValueError,'specification hash'):
                m.run(dataset,spec,root/'out3')

    def test_macro_mae_uses_equal_families(self):
        rows=fixture();_,_,metrics=m.evaluate(rows,m.folds(rows))
        for target in m.TARGETS:
            subset=[r for r in metrics if r['target']==target and r['method']=='log_ridge_alpha1']
            pooled=next(r for r in subset if r['scope']=='pooled')
            self.assertAlmostEqual(pooled['equal_family_mean_mae'],
                                   sum(r['mae'] for r in subset if r['scope']!='pooled')/5)


if __name__=='__main__':
    unittest.main()
