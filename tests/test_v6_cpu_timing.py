import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import evaluate_v6_cpu_timing as cpu


class CpuTimingTests(unittest.TestCase):
    def test_identical_method_matrix(self):
        cfg=cpu.config();old=cpu.parent.config()
        for name in ('candidates','v5_presets','feature_sets','physics_rate_grid','selection','ties'):
            self.assertEqual(cfg[name],old[name])
        self.assertEqual(cfg['datasets'],('intel','pi'));self.assertEqual(cfg['fit_budget']['total_unique'],4*32*37)
        self.assertEqual(cfg['fit_budget']['primary_logical']+cfg['fit_budget']['v5_logical'],4*32*73)

    def test_saved_data_adapter_scope_and_identity(self):
        rows=cpu.load_rows();self.assertEqual(len(rows),120)
        self.assertEqual({r['dataset_id'] for r in rows},{'intel','pi'})
        self.assertEqual({r['batch_size'] for r in rows},{1,2,4})
        for r in rows:
            self.assertEqual(len(r['repeat_run_ids']),3)
            self.assertEqual(r['processed_images_per_repeat'],[300]*3)
            self.assertEqual(r['features']['batch_is_2'],int(r['batch_size']==2))
            self.assertEqual(r['features']['batch_is_4'],int(r['batch_size']==4))
            self.assertGreater(r['targets']['forward_ms_per_image']['mean'],0)

    def test_saved_nested_manifests_keep_architectures_together(self):
        rows={r['condition_id']:r for r in cpu.load_rows()};manifests=cpu.read(cpu.parent.STAGE/'folds.json')['primary_datasets']
        for ds in cpu.DATASETS:
            for outer in manifests[ds]:
                self.assertEqual(len(outer['inner']),7)
                for train,test in [(outer['training_condition_ids'],outer['held_out_condition_ids'])]+[(i['training_condition_ids'],i['validation_condition_ids']) for i in outer['inner']]:
                    self.assertTrue({rows[k]['model'] for k in train}.isdisjoint(rows[k]['model'] for k in test))
                    self.assertEqual({rows[k]['dataset_id'] for k in train+test},{ds})

    def test_verifier_has_only_declared_changes(self):
        old=(ROOT/'scripts/verify_v6_gpu_timing.py').read_text()
        expected=old.replace("OUT=ROOT/'artifacts/analysis/v6-gpu-timing-v1-20261103'","OUT=ROOT/'artifacts/analysis/v6-cpu-timing-v1-20261103'").replace('assert nstates==6808','assert nstates==4736')
        self.assertEqual((ROOT/'scripts/verify_v6_cpu_timing.py').read_text(),expected)

    def test_checkpoint_mismatch_is_rejected(self):
        original=cpu.read
        def bad(p):
            d=original(p)
            if p.name=='batch_features.json':
                for r in d['rows']:r['checkpoint_sha256']='wrong'
            return d
        with patch.object(cpu,'read',side_effect=bad):
            with self.assertRaisesRegex(ValueError,'Checkpoint mismatch'):cpu.load_rows()


if __name__=='__main__':unittest.main()
