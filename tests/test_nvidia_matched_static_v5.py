"""Synthetic long-window labels only; no GPU outcomes fit or hardware executed."""
from copy import deepcopy
from datetime import UTC,datetime
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml
from energy_benchmark.benchmark import nvidia_matched_static_v5 as model
from energy_benchmark.benchmark import static_prediction_v5 as pi
from energy_benchmark.benchmark import intel_static_v5 as intel

ROOT=Path(__file__).resolve().parents[1]
with patch.object(sys,'path',[str(ROOT/'scripts'),*sys.path]):
    import evaluate_nvidia_matched_v5 as driver


class GpuV5Tests(unittest.TestCase):
    def setUp(self):
        spec=importlib.util.spec_from_file_location('gpu_long_static_synthetic',ROOT/'tests/test_pi_prediction_v5.py')
        fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
        self.templates=pi.build_rows(*fixture.fixture())
        self.checkpoints={r['model']:dict(sha256=r['checkpoint_sha256']) for r in self.templates}
        self.runs=[]
        for i,r in enumerate(self.templates):
            for repeat in [1,2,3]:
                energy=.02*(i//3+1)**.6*(1+.02*repeat)/r['batch_size']**.3
                ms=2*(i//3+1)**.5*(1+.01*repeat)/r['batch_size']**.2
                self.runs.append(dict(run_id=f'fixture-gpu-{i}-{repeat}',model=r['model'],batch_size=r['batch_size'],round=repeat,
                    processed_images=300,unique_images=100,panel_cycles=3,domain='nvml_device_energy',
                    source='nvidia_nvml_total_energy_consumption',energy_j=energy*300,pipeline_s=ms*.3,
                    gpu_device_counter_j_per_image=energy,pipeline_ms_per_image=ms))
        self.rows=model.build_rows(self.templates,self.runs,self.checkpoints)

    def test_gpu_target_and_long_scope_do_not_change_pi_intel_names_or_templates(self):
        self.assertEqual(len(self.rows),60);self.assertEqual(sum(len(r['gpu_run_ids']) for r in self.rows),180)
        self.assertEqual(model.TARGETS[0],'gpu_device_counter_j_per_image')
        self.assertEqual(pi.TARGETS[0],'conditional_estimated_energy_j_per_image')
        self.assertEqual(intel.TARGETS[0],'package_counter_j_per_image')
        for r in self.rows:
            self.assertEqual(r['processed_images_per_run'],300)
            self.assertNotIn(pi.TARGETS[0],r);self.assertNotIn(intel.TARGETS[0],r)
        self.assertNotIn('gpu_run_ids',self.templates[0])

    def test_count_domain_denominator_checkpoint_and_repeat_tampering_fail(self):
        for mode in ['count','domain','denominator','checkpoint','repeat','duplicate']:
            runs=deepcopy(self.runs);checkpoints=deepcopy(self.checkpoints)
            if mode=='count':runs[0]['processed_images']=12000
            elif mode=='domain':runs[0]['domain']='package-0'
            elif mode=='denominator':runs[0]['gpu_device_counter_j_per_image']*=2
            elif mode=='checkpoint':checkpoints[self.rows[0]['model']]['sha256']='changed'
            elif mode=='repeat':runs.pop()
            else:runs[1]['run_id']=runs[0]['run_id']
            with self.subTest(mode=mode),self.assertRaises(ValueError):model.build_rows(self.templates,runs,checkpoints)

    def test_folds_and_synthetic_fit_math_match_preserved_methods(self):
        self.assertEqual(model.historical.split_manifest(self.rows),pi.historical.split_manifest(self.templates))
        for method in model.RIDGE_METHODS:
            for target in model.TARGETS:
                sample=self.rows[:18]
                reference=[dict(r,pipeline_ms_per_image=r[target]) for r in sample]
                a=model.fit(sample,method,target,10.)
                b=pi.fit(reference,method,'pipeline_ms_per_image',10.)
                for key in ['means','scales','coefficients']:
                    for x,y in zip(a[key],b[key],strict=True):self.assertAlmostEqual(x,y,places=12)
                self.assertAlmostEqual(a['intercept'],b['intercept'],places=12)
                self.assertEqual(set(a['diagnostics']['training_condition_ids']),{r['condition_id'] for r in sample})

    def test_config_rejects_matched_count_feature_search_and_hardware_work(self):
        config=yaml.safe_load((ROOT/'configs/nvidia_matched_v5.yaml').read_text());driver.validate_config(config)
        for key,value in [('processed_images_per_run',12000),('hardware_execution_enabled',True),('alpha_grid',[.1,1,10,100,1000])]:
            changed=deepcopy(config);changed[key]=value
            with self.assertRaises(ValueError):driver.validate_config(changed)
        for target in ['package_counter_j_per_image','conditional_estimated_energy_j_per_image']:
            with self.assertRaises(ValueError):model.fit(self.rows,'v5_compute_weights',target,10.)

    def test_train_only_scaling_and_telemetry_never_enters_features(self):
        fit=model.fit(self.rows[:18],'v5_compute_weights',model.TARGETS[0],1.)
        before=deepcopy(fit);held=deepcopy(self.rows[-1]);held.update(power=1e12,temperature=999,pipeline_ms_per_image=1e12)
        model.historical.predict(fit,held)
        self.assertEqual(fit,before);self.assertEqual(fit['features'],list(pi.CORE))
        fold=next(f for f in model.historical.split_manifest(self.rows) if f['held_out_family']=='plain_conv_large_classifier')
        self.assertEqual({r['model'] for r in self.rows if r['condition_id'] in fold['held_out_condition_ids']},{'alexnet','vgg11_bn'})

    def test_full_synthetic_nested_evaluation_and_independent_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            driver.save(p/'implementation_registration.json',dict(created_at_utc=datetime.now(UTC).isoformat(),folds=model.historical.split_manifest(self.rows)))
            evaluated=model.evaluate(self.rows);final=model.final_fit(self.rows)
            driver.save(p/'evaluation.json',dict(completed_at_utc=datetime.now(UTC).isoformat(),**evaluated))
            driver.save(p/'final_model.json',final)
            verified=driver.verify(p,self.rows)
            self.assertEqual(verified['independent_fit_checks'],1060)
            self.assertEqual(verified['prediction_checks'],360);self.assertEqual(verified['metric_checks'],192)
            changed=json.loads((p/'evaluation.json').read_text());changed['predictions'][0]['predicted']+=1
            (p/'evaluation.json').write_text(json.dumps(changed))
            with self.assertRaises(ValueError):driver.verify(p,self.rows)


if __name__=='__main__':unittest.main()
