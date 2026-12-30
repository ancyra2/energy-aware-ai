"""Small old-data fits and prospective prediction fixtures; no torch/forward calls."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
with patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'scripts'),*sys.path]):
    import prepare_unseen_predictions as m


def old_rows():
    return [{'condition_id':f'{name}:b{b}','model':name,'family':family,'batch_size':b,
        'conv_linear_macs_per_image':(i+1)**2*100,'activation_io_elements_per_image':(i+1)*20,
        'estimated_energy_per_image_j':(i+1)/b,'pipeline_ms_per_image':(i+1)*10/b}
        for i,(name,family) in enumerate(m.v3.v1.FAMILIES.items()) for b in (1,2,4)]


def locked_fixture():
    return {'targets':{target:{'fit':{'features':m.FEATURES,'target_mode':'original','alpha':10.,
     'intercept':-1.,'coefficients':[0.,0.,0.],'means':[0.,0.,0.],'scales':[1.,1.,1.]}}
     for target in m.v3.v1.TARGETS},
     'feature_ranges':{k:[1,100] for k in m.FEATURES}}


def new_records():
    return [{'model':name,'checkpoint_sha256':str(i),'conv_linear_macs_per_image':200,
             'activation_io_elements_per_image':10} for i,name in enumerate(m.NAMES)]


class UnseenTests(unittest.TestCase):
    def test_only_original_models_train(self):
        rows=old_rows();rows[0]['model']='densenet121'
        with self.assertRaises(ValueError):m.fit_original_rows(rows)

    def test_duplicate_condition_rejected(self):
        rows=old_rows();rows[1]=deepcopy(rows[0])
        with self.assertRaises(ValueError):m.fit_original_rows(rows)

    def test_selection_has_five_disjoint_old_families(self):
        result=m.fit_original_rows(old_rows())
        for entry in result.values():
            self.assertIn(entry['fit']['alpha'],m.v3.ALPHAS)
            for trial in entry['selection_trials']:
                self.assertEqual(len(trial['inner_folds']),5)
                for fold in trial['inner_folds']:
                    self.assertFalse(set(fold['train_condition_ids'])&set(fold['validation_condition_ids']))
                    self.assertEqual(len(fold['train_condition_ids'])+len(fold['validation_condition_ids']),24)

    def test_final_fit_reproducible(self):
        self.assertEqual(m.fit_original_rows(old_rows()),m.fit_original_rows(old_rows()))

    def test_eighteen_unclipped_predictions_with_unknown_actuals(self):
        rows=m.predict_rows(locked_fixture(),new_records())
        self.assertEqual(len(rows),18)
        self.assertTrue(all(r['predicted']==-1 and r['nonpositive_prediction'] and r['actual'] is None for r in rows))
        self.assertTrue(all('conv_linear_macs_per_image' in r['outside_training_range'] for r in rows))

    def test_accuracy_not_predictor(self):
        records=new_records();a=m.predict_rows(locked_fixture(),records)
        for r in records:r['colab_test_accuracy']=.01;r['actual_energy']=1e6
        self.assertEqual(a,m.predict_rows(locked_fixture(),records))

    def test_lock_hash_checked_before_checkpoint_read(self):
        with tempfile.TemporaryDirectory() as d:
            lock=Path(d)/'lock.json';lock.write_text('{}')
            with self.assertRaisesRegex(ValueError,'lock hash'):
                m.predict(lock,'wrong',Path(d)/'missing-audit',Path(d)/'output')

    def test_changed_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source';p.write_text('original');hashes={str(p):m.digest(p)}
            m.verify_hashes(hashes);p.write_text('changed')
            with self.assertRaises(ValueError):m.verify_hashes(hashes)
