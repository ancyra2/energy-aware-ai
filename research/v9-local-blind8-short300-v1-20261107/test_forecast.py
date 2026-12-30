"""Grid/actual-label guards and saved-DEV replay; no holdout descriptor read."""
from copy import deepcopy
from pathlib import Path
import importlib.util,unittest
import numpy as np
spec=importlib.util.spec_from_file_location('local_forecast_fixtures',Path(__file__).with_name('forecast.py'))
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)

def grid():
    return [dict(dataset=ds,model=m,batch_size=b,predicted_j_per_image=1.,actual_j_per_image=None)
            for ds,w in f.WORK.items() for m in f.read(f.MODEL_PLAN)['holdout_models'] for b in w['batch_sizes']]

class ForecastTests(unittest.TestCase):
    def test_short300_saved_state_replay_without_refit(self):
        directory=f.model_directory('g_short');protocol=next(p for p in f.read(directory/'final-models.json')['protocols'] if p['dataset_id']==f.SHORT)
        train=f.read(f.ROOT/'artifacts/registrations'/directory.name/'rows.json')
        self.assertEqual(protocol['selected']['V8_joint'],'v8::C_sum')
        actual,_=f.route(protocol,protocol['selected']['V8_joint'],train[:2],train)
        independent,_=f.route(protocol,protocol['selected']['V8_joint'],train[:2],train,True)
        np.testing.assert_allclose(actual,independent,rtol=2e-8,atol=2e-10)
    def test_descriptor_adapter_preserves_both_original_feature_aliases(self):
        source=f.read(f.STATIC/'development-model-batch.json')[0]
        row=f.prediction_row(source,'intel')
        self.assertEqual(row['features'],source['v6_features']);self.assertEqual(row['v6_features'],source['v6_features'])
        for candidate in f.mathcore.candidates():
            x=f.mathcore.v8.design([row],candidate)
            self.assertTrue(np.isfinite(x).all())
    def test_complete80_grid_and_target_protocols(self):
        rows=grid();f.validate_grid(rows)
        self.assertEqual([sum(r['dataset']==ds for r in rows) for ds in f.WORK],[24,24,32])
        self.assertEqual(f.WORK['g_short']['measured_images'],300);self.assertEqual(f.WORK['g_short']['repeats'],3)
        self.assertEqual(f.WORK['intel']['repeats'],3);self.assertEqual(f.WORK['g_long']['repeats'],3)
    def test_missing_duplicate_wrong_batch_actual_and_bad_forecast_rejected(self):
        rows=grid()
        with self.assertRaises(ValueError):f.validate_grid(rows[:-1])
        for key,value in [('model',rows[1]['model']),('batch_size',8),('actual_j_per_image',1.),('predicted_j_per_image',0),('predicted_j_per_image',float('nan'))]:
            rr=deepcopy(rows)
            if key=='model':rr[0]=deepcopy(rr[1])
            else:rr[0][key]=value
            with self.assertRaises(ValueError):f.validate_grid(rr)
    def test_primary_route_is_saved_inner_selection(self):
        protocol=next(p for p in f.read(f.model_directory('intel')/'final-models.json')['protocols'] if p['dataset_id']=='intel')
        self.assertEqual(f.methods(protocol)['V8_joint'],protocol['selected']['V8_joint'])
        self.assertEqual(len(f.methods(protocol)),32)
    def test_saved_development_coefficient_and_product_replay(self):
        directory=f.model_directory('intel');protocol=next(p for p in f.read(directory/'final-models.json')['protocols'] if p['dataset_id']=='intel')
        train=[r for r in f.read(f.ROOT/'artifacts/registrations'/directory.name/'rows.json') if r['dataset_id']=='intel']
        for key in [protocol['selected']['V8_joint'],'product::ridge_1','median','median_product']:
            actual,_=f.route(protocol,key,train[:2],train);independent,_=f.route(protocol,key,train[:2],train,True)
            np.testing.assert_allclose(actual,independent,rtol=2e-8,atol=2e-10)
    def test_mismatched_product_components_rejected(self):
        directory=f.model_directory('intel');p=deepcopy(next(p for p in f.read(directory/'final-models.json')['protocols'] if p['dataset_id']=='intel'))
        train=[r for r in f.read(f.ROOT/'artifacts/registrations'/directory.name/'rows.json') if r['dataset_id']=='intel']
        next(s for s in p['states'] if s['fit_role']=='time')['training_condition_ids']=[]
        with self.assertRaises(ValueError):f.route(p,'product::ridge_1',train[:1],train)

if __name__=='__main__':unittest.main()
