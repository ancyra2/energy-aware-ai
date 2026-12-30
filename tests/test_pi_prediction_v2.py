"""Tiny meta-only counting and grouped-regression fixtures."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
with patch.object(sys, 'path', [str(SCRIPTS), *sys.path]):
    import evaluate_pi_prediction_v2 as m
    import extract_pi_static_features as e


def fixture():
    return [{'condition_id': f'{name}:b{batch}', 'model': name, 'family': family,
             'parameter_count': (i+1)*1000, 'batch_size': batch,
             'conv_linear_macs_per_image': (i+1)**2*10000,
             'depthwise_conv_mac_fraction': i/10,
             m.v1.TARGETS[0]: (i+1)/batch, m.v1.TARGETS[1]: (i+1)*10/batch}
            for i,(name,family) in enumerate(m.v1.FAMILIES.items()) for batch in (1,2,4)]


class StaticFeaturesTests(unittest.TestCase):
    def test_grouped_depthwise_linear_counts(self):
        import torch
        with torch.device('meta'):
            model = torch.nn.Sequential(torch.nn.Conv2d(4,8,3,groups=2),
                torch.nn.Conv2d(8,16,3,groups=8), torch.nn.Flatten(), torch.nn.Linear(16,3))
        result = e.count_meta(model,(1,4,5,5))
        # 8*3*3*(4/2)*3*3 + 16*1*1*1*3*3 + 3*16
        self.assertEqual(result['conv_linear_macs_per_image'],1296+144+48)
        self.assertAlmostEqual(result['depthwise_conv_mac_fraction'],144/1440)
        self.assertFalse(result['layers'][0]['depthwise'])
        self.assertTrue(result['layers'][1]['depthwise'])
        self.assertEqual(result['output_shape'],[1,3])

    def test_dense_ratio_zero(self):
        import torch
        with torch.device('meta'):
            model = torch.nn.Conv2d(3,2,1)
        self.assertEqual(e.count_meta(model,(1,3,2,2))['depthwise_conv_mac_fraction'],0)

    def test_cpu_model_rejected_before_forward(self):
        import torch
        model = torch.nn.Conv2d(3,2,1)
        with patch.object(model,'forward',side_effect=AssertionError('must not execute')):
            with self.assertRaisesRegex(ValueError,'entirely on meta'):
                e.count_meta(model,(1,3,2,2))

    def test_unsupported_meta_fails_and_hooks_removed(self):
        import torch
        with torch.device('meta'):
            model = torch.nn.Conv2d(3,2,1)
        with patch.object(model,'forward',side_effect=NotImplementedError('meta unsupported')):
            with self.assertRaises(NotImplementedError):
                e.count_meta(model,(1,3,2,2))
        self.assertEqual(len(model._forward_hooks),0)

    def test_checkpoint_validation(self):
        import torch
        with torch.device('meta'):
            model = torch.nn.Linear(3,2)
        state = model.state_dict()
        e.validate_state(model,state)
        with self.assertRaisesRegex(ValueError,'keys'):
            e.validate_state(model,{})
        state['weight'] = torch.empty((3,2),device='meta')
        with self.assertRaisesRegex(ValueError,'shape'):
            e.validate_state(model,state)


class PredictionV2Tests(unittest.TestCase):
    def test_solver_known_solution(self):
        x = m.solve_spd([[4,1,0],[1,3,1],[0,1,2]],[6,10,8])
        for got,want in zip(x,[1,2,3]):
            self.assertAlmostEqual(got,want)

    def test_baseline_matches_v1(self):
        rows=fixture()
        fit=m.fit(rows,m.VARIANTS['baseline'],m.v1.TARGETS[0])
        old=m.v1.fit_ridge([[r[k] for k in m.v1.FEATURES] for r in rows],
                            [r[m.v1.TARGETS[0]] for r in rows])
        for r in rows:
            self.assertAlmostEqual(m.predict(fit,r),m.v1.predict_ridge(old,[r[k] for k in m.v1.FEATURES]))

    def test_constant_and_zero_ratio(self):
        rows=fixture()
        for r in rows:
            r['depthwise_conv_mac_fraction']=0
        fit=m.fit(rows,m.VARIANTS['plus_depthwise'],m.v1.TARGETS[0])
        self.assertEqual(fit['coefficients'][-1],0)
        self.assertEqual(fit['transformed_feature_scales'][-1],1)

    def test_invalid_ratio(self):
        for v in (-1,1.1,float('nan'),float('inf')):
            row=fixture()[0];row['depthwise_conv_mac_fraction']=v
            with self.assertRaises(ValueError):
                m.transform(row,m.VARIANTS['plus_depthwise'])

    def test_complete_grouped_evaluation(self):
        rows=fixture(); p,f,s=m.evaluate(rows,m.v1.folds(rows))
        self.assertEqual((len(p),len(f),len(s)),(192,30,48))
        for fit in f:
            self.assertFalse(set(fit['train_condition_ids']) & set(fit['test_condition_ids']))
        old,_,_=m.v1.evaluate(rows,m.v1.folds(rows))
        expected={(r['condition_id'],r['target']):r['predicted'] for r in old if r['method']=='log_ridge_alpha1'}
        for r in p:
            if r['method']=='baseline':
                self.assertAlmostEqual(r['predicted'],expected[r['condition_id'],r['target']])

    def test_no_held_out_leakage(self):
        rows=fixture(); _,before,_=m.evaluate(rows,m.v1.folds(rows))
        for r in rows:
            if r['family']=='resnet':
                r['conv_linear_macs_per_image']*=100
                r['depthwise_conv_mac_fraction']=0.9
                r[m.v1.TARGETS[0]]*=100
        _,after,_=m.evaluate(rows,m.v1.folds(rows))
        self.assertEqual([f for f in before if f['held_out_family']=='resnet'],
                         [f for f in after if f['held_out_family']=='resnet'])

    def test_export_hashes_reproduction_and_rejection(self):
        import csv
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);dataset=root/'dataset';dataset.mkdir()
            spec=root/'v2.md';spec.write_text('v2 fixture')
            oldspec=root/'v1.md';oldspec.write_text('v1 fixture')
            rows=fixture()
            with (dataset/'conditions.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)
            with (dataset/'runs.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['model','checkpoint_sha256'])
                writer.writeheader()
                writer.writerows({'model':name,'checkpoint_sha256':name} for name in m.v1.FAMILIES)
            manifest={'spec_sha256':m.digest(oldspec),'folds':m.v1.folds(rows),
                      'output_hashes':{n:m.digest(dataset/n) for n in ('runs.csv','conditions.csv')}}
            (dataset/'manifest.json').write_text(json.dumps(manifest))
            features={'spec_sha256':m.digest(spec),'dataset_manifest_sha256':m.digest(dataset/'manifest.json'),
                      'execution_device':'meta','numeric_inference_performed':False,
                      'models':[{**r,'checkpoint_sha256':r['model']} for r in rows if r['batch_size']==1]}
            path=root/'features.json';path.write_text(json.dumps(features))
            a=m.run(dataset,path,spec,oldspec,root/'out')
            b=m.run(dataset,path,spec,oldspec,root/'again')
            self.assertEqual(a,b)
            with self.assertRaisesRegex(ValueError,'exists'):
                m.run(dataset,path,spec,oldspec,root/'out')
            features['models'][0]['checkpoint_sha256']='wrong'
            path.write_text(json.dumps(features))
            with self.assertRaisesRegex(ValueError,'checkpoint'):
                m.run(dataset,path,spec,oldspec,root/'bad')
            spec.write_text('changed')
            with self.assertRaisesRegex(ValueError,'specification'):
                m.run(dataset,path,spec,oldspec,root/'bad')

    def test_fold_tampering_rejected(self):
        rows=fixture();folds=m.v1.folds(rows)
        folds[0]['train_condition_ids'].append(folds[0]['test_condition_ids'][0])
        with self.assertRaisesRegex(ValueError,'Fold'):
            m.evaluate(rows,folds)


if __name__=='__main__':
    unittest.main()
