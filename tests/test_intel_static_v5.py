"""Synthetic saved-record fixtures; no Intel outcome fitting or hardware."""
import copy
from datetime import UTC, datetime
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from energy_benchmark.benchmark import intel_static_v5 as model
from energy_benchmark.benchmark import static_prediction_v5 as pi

ROOT=Path(__file__).resolve().parents[1]
with patch.object(sys,'path',[str(ROOT/'scripts'),*sys.path]):
    import evaluate_intel_v5 as driver


class IntelV5Tests(unittest.TestCase):
    def setUp(self):
        spec=importlib.util.spec_from_file_location('intel_v5_synthetic_template',ROOT/'tests/test_pi_prediction_v5.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        data,config=module.fixture()
        self.templates=pi.build_rows(data,config)
        self.checkpoints={r['model']:{'sha256':r['checkpoint_sha256']} for r in self.templates}
        self.runs=[]
        for i,row in enumerate(self.templates):
            for round_index in (1,2,3):
                self.runs.append({'run_id':f'intel-{i}-{round_index}','model':row['model'],
                    'batch_size':row['batch_size'],'round':round_index,
                    model.TARGETS[0]:.03*(i//3+1)**.7*(1+.02*round_index)/row['batch_size']**.2,
                    model.TARGETS[1]:3*(i//3+1)**.6*(1+.01*round_index)/row['batch_size']**.1})
        self.rows=model.build_rows(self.templates,self.runs,self.checkpoints)

    def test_intel_targets_are_separate_and_all_repeats_remain(self):
        self.assertEqual(len(self.rows),60)
        self.assertEqual(sum(len(r['intel_run_ids']) for r in self.rows),180)
        self.assertTrue(all('conditional_estimated_energy_j_per_image' not in r for r in self.rows))
        self.assertEqual(pi.TARGETS[0],'conditional_estimated_energy_j_per_image')
        self.assertEqual(model.TARGETS[0],'package_counter_j_per_image')
        self.assertEqual(self.templates,pi.build_rows(*self._fixture_data()))

    def _fixture_data(self):
        spec=importlib.util.spec_from_file_location('intel_v5_original_fixture',ROOT/'tests/test_pi_prediction_v5.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.fixture()

    def test_missing_repeat_duplicate_id_bad_checkpoint_or_target_rejected(self):
        for mode in ('missing','duplicate','checkpoint','target'):
            runs,checkpoints=copy.deepcopy(self.runs),copy.deepcopy(self.checkpoints)
            if mode=='missing': runs.pop()
            elif mode=='duplicate': runs[1]['run_id']=runs[0]['run_id']
            elif mode=='checkpoint': checkpoints[self.rows[0]['model']]['sha256']='changed'
            else: runs[0][model.TARGETS[0]]=0
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                model.build_rows(self.templates,runs,checkpoints)

    def test_groups_are_identical_and_alexnet_vgg_held_together(self):
        self.assertEqual(model.historical.split_manifest(self.rows),pi.historical.split_manifest(self.templates))
        fold=next(r for r in model.historical.split_manifest(self.rows) if r['held_out_family']=='plain_conv_large_classifier')
        self.assertEqual({r['model'] for r in self.rows if r['condition_id'] in fold['held_out_condition_ids']},{'alexnet','vgg11_bn'})

    def test_math_matches_preserved_pi_implementation_on_identical_fixture_values(self):
        for method in model.RIDGE_METHODS:
            for target in model.TARGETS:
                # Only synthetic labels are copied into a Pi-supported fixture key.
                reference=[{**r,'pipeline_ms_per_image':r[target]} for r in self.rows[:18]]
                a=model.fit(self.rows[:18],method,target,10.)
                b=pi.fit(reference,method,'pipeline_ms_per_image',10.)
                for key in ('means','scales','coefficients'):
                    for x,y in zip(a[key],b[key],strict=True):
                        self.assertAlmostEqual(x,y,places=12)
                self.assertAlmostEqual(a['intercept'],b['intercept'],places=12)

    def test_fit_rejects_unregistered_method_target_alpha(self):
        for method,target,alpha in (('new_model',model.TARGETS[0],10.),
                                    ('v5_compute_weights','conditional_estimated_energy_j_per_image',10.),
                                    ('v5_compute_weights',model.TARGETS[0],1000.)):
            with self.assertRaises(ValueError): model.fit(self.rows,method,target,alpha)

    def test_scalers_use_training_only_and_inputs_exclude_telemetry(self):
        train=self.rows[:12]
        fitted=model.fit(train,'v5_compute_weights',model.TARGETS[0],1.)
        original=copy.deepcopy(fitted)
        changed=copy.deepcopy(self.rows[-1])
        changed.update(temperature=999,power=1e9,pipeline_ms_per_image=1e12)
        model.historical.predict(fitted,changed)
        self.assertEqual(fitted,original)
        self.assertEqual(fitted['features'],list(pi.CORE))
        self.assertEqual(set(fitted['diagnostics']['training_condition_ids']),{r['condition_id'] for r in train})

    def test_full_synthetic_evaluation_independent_solver_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)
            driver.save(path/'implementation_registration.json',{
                'created_at_utc':datetime.now(UTC).isoformat(),'folds':model.historical.split_manifest(self.rows)})
            evaluation=model.evaluate(self.rows)
            final=model.final_fit(self.rows)
            driver.save(path/'evaluation.json',{'completed_at_utc':datetime.now(UTC).isoformat(),**evaluation})
            driver.save(path/'final_model.json',final)
            verification=driver.verify(path,self.rows)
            self.assertEqual(verification['independent_fit_checks'],1060)
            self.assertEqual(len(evaluation['predictions']),360)
            self.assertEqual(len(evaluation['metrics']),192)
            self.assertTrue(all(p['target'] in model.TARGETS for p in evaluation['predictions']))
            # Every held-out prediction comes from a fit excluding the full family.
            for record in evaluation['fits']:
                for fit in record['selected_fits'].values():
                    self.assertNotIn(record['held_out_family'],fit['diagnostics']['training_group_names'])
            altered=json.loads((path/'evaluation.json').read_text())
            altered['predictions'][0]['predicted']+=1
            (path/'evaluation.json').write_text(json.dumps(altered))
            with self.assertRaises(ValueError): driver.verify(path,self.rows)
