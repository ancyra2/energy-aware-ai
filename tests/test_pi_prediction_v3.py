"""Offline fixtures for nested family selection and saved-shape features."""
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
with patch.object(sys,'path',[str(SCRIPTS),*sys.path]):
    import evaluate_pi_prediction_v3 as m


def fixture():
    return [{'condition_id':f'{name}:b{batch}','model':name,'family':family,
        'parameter_count':(i+1)*1000,'batch_size':batch,
        'conv_linear_macs_per_image':(i+1)**2*10000,
        'activation_io_elements_per_image':(i+1)*200,
        m.v1.TARGETS[0]:(i+1)/batch,m.v1.TARGETS[1]:(i+1)*10/batch}
        for i,(name,family) in enumerate(m.v1.FAMILIES.items()) for batch in (1,2,4)]


class PredictionV3Tests(unittest.TestCase):
    def test_activation_sum_counts_invocations(self):
        record={'input_shape':[1,3,224,224],'layers':[
            {'type':'Conv2d','input_shape':[1,3,4,4],'output_shape':[1,2,2,2]},
            {'type':'Linear','input_shape':[1,8],'output_shape':[1,2]}]}
        self.assertEqual(m.activation_elements(record),66)
        record['layers'].append(record['layers'][0])
        self.assertEqual(m.activation_elements(record),122)

    def test_invalid_shapes(self):
        for shape in ([2,3],[],[1,0],[1,-1],[1,2.5]):
            with self.assertRaises(ValueError):
                m.activation_elements({'input_shape':[1,3,224,224], 'layers':[
                    {'type':'Linear','input_shape':shape,'output_shape':[1,2]}]})

    def test_original_ridge_analytic_solution(self):
        rows=[{'x':math.exp(x),'y':2+3*x} for x in (-0.5,0.5)]
        fit=m.fit(rows,['x'],'y','original',1)
        self.assertAlmostEqual(fit['intercept'],2)
        self.assertAlmostEqual(fit['coefficients'][0],1)
        self.assertAlmostEqual(m.predict(fit,{'x':1}),2)

    def test_nonpositive_original_predictions_preserved(self):
        rows=[{'x':math.exp(x),'y':2+3*x} for x in (-0.5,0.5)]
        fit=m.fit(rows,['x'],'y','original',1)
        self.assertLess(m.predict(fit,{'x':math.exp(-3)}),0)

    def test_log_baseline_equivalent(self):
        rows=fixture();target=m.v1.TARGETS[0]
        fit=m.fit(rows,m.FEATURES['parameters'],target,'log',1)
        old=m.v1.fit_ridge([[r[k] for k in m.v1.FEATURES] for r in rows],[r[target] for r in rows])
        for r in rows:
            self.assertAlmostEqual(m.predict(fit,r),m.v1.predict_ridge(old,[r[k] for k in m.v1.FEATURES]))

    def test_inner_groups_disjoint_and_equal_weighted(self):
        train=[r for r in fixture() if r['family']!='resnet']
        alpha,trials=m.tune(train,m.FEATURES['compute'],m.v1.TARGETS[0],'log')
        self.assertIn(alpha,m.ALPHAS)
        for trial in trials:
            self.assertEqual(len(trial['inner_folds']),4)
            self.assertAlmostEqual(trial['equal_family_mae'],sum(f['mae'] for f in trial['inner_folds'])/4)
            for fold in trial['inner_folds']:
                self.assertFalse(set(fold['train_condition_ids'])&set(fold['validation_condition_ids']))
                self.assertEqual(set(fold['train_condition_ids'])|set(fold['validation_condition_ids']),
                                 {r['condition_id'] for r in train})

    def test_inner_scalers_fit_only_training(self):
        rows=fixture();calls=[]
        original=m.fit
        def record(train,features,target,mode,alpha):
            f=original(train,features,target,mode,alpha)
            calls.append((train,f));return f
        with patch.object(m,'fit',side_effect=record):
            m.tune(rows,m.FEATURES['compute'],m.v1.TARGETS[0],'log')
        for train,f in calls:
            self.assertEqual(len({r['family'] for r in train}),4)
            expected=sum(math.log(r['conv_linear_macs_per_image']) for r in train)/len(train)
            self.assertAlmostEqual(f['means'][0],expected)

    def test_tie_prefers_stronger_penalty(self):
        rows=fixture()
        for r in rows:r[m.v1.TARGETS[0]]=1
        alpha,_=m.tune(rows,m.FEATURES['compute'],m.v1.TARGETS[0],'original')
        self.assertEqual(alpha,100)

    def test_outer_values_cannot_change_training_or_selection(self):
        rows=fixture();_,before,_=m.evaluate(rows,m.v1.folds(rows))
        for r in rows:
            if r['family']=='resnet':
                r['parameter_count']*=100
                r['conv_linear_macs_per_image']*=100
                r[m.v1.TARGETS[0]]*=100
        _,after,_=m.evaluate(rows,m.v1.folds(rows))
        for first,second in zip(before,after):
            if first['held_out_family']=='resnet':
                for key in ('inner_selection','fit','training_scores'):
                    self.assertEqual(first[key],second[key])

    def test_prediction_completeness_and_scores(self):
        rows=fixture();p,f,s=m.evaluate(rows,m.v1.folds(rows))
        self.assertEqual((len(p),len(f),len(s)),(384,60,144))
        self.assertEqual(len({r['method'] for r in p}),8)
        for row in s:
            if row['scope']=='pooled':
                families=[r['mae'] for r in s if r['target']==row['target'] and r['method']==row['method'] and r['scope']=='family']
                self.assertAlmostEqual(row['equal_family_mean_mae'],sum(families)/5)

    def test_export_integrity_and_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);dataset=root/'dataset';dataset.mkdir()
            spec=root/'v3.md';spec.write_text('v3 fixture')
            s1=root/'v1.md';s1.write_text('v1 fixture')
            s2=root/'v2.md';s2.write_text('v2 fixture')
            rows=fixture()
            with (dataset/'conditions.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            with (dataset/'runs.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['model','checkpoint_sha256']);writer.writeheader()
                writer.writerows({'model':name,'checkpoint_sha256':name} for name in m.v1.FAMILIES)
            manifest={'schema_version':'1.0','status':'audited_not_fitted','spec_sha256':m.digest(s1),
                'folds':m.v1.folds(rows),'output_hashes':{n:m.digest(dataset/n) for n in ('runs.csv','conditions.csv')}}
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            features={'spec_sha256':m.digest(s2),'dataset_manifest_sha256':m.digest(dataset/'manifest.json'),
                'execution_device':'meta','numeric_inference_performed':False,
                'models':[{**r,'checkpoint_sha256':r['model'],'input_shape':[1,3,224,224],
                    'layers':[{'type':'Linear','input_shape':[1,8],'output_shape':[1,2]}]}
                    for r in rows if r['batch_size']==1]}
            path=root/'features.json';path.write_text(json.dumps(features))
            previous=root/'prior.json';previous.write_text(json.dumps({'features_sha256':m.digest(path)}))
            args=(dataset,path,previous,spec,s1,s2)
            a=m.run(*args,root/'out');b=m.run(*args,root/'again')
            self.assertEqual(a,b)
            with self.assertRaisesRegex(ValueError,'exists'):m.run(*args,root/'out')
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Feature hash'):m.run(*args,root/'bad')


if __name__=='__main__':unittest.main()
