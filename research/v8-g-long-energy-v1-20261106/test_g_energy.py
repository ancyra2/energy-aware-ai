import copy
import math
import unittest
import models
from common import *

old_tests = load_module('previous_v8_numeric_fixtures', ROOT/'research/v8-energy-v1-20261106/test_energy.py')

def fixtures():
    rows = old_tests.fixtures()
    for r in rows:
        r['dataset_id'] = DATASET
        r['batch_size'] *= 8
        r['v6_features'].update(batch_size=r['batch_size'], ln_batch=math.log(r['batch_size']), inverse_batch=1/r['batch_size'])
    return rows

class GEnergyTests(unittest.TestCase):
    def test_g_only_guards(self):
        rr = fixtures()
        train_guard(rr, np.ones(8))
        for key, value in [('dataset_id', 'gpu_large'), ('dataset_id', 'gpu_short'), ('batch_size', 4), ('role', 'known_transfer6')]:
            bad = copy.deepcopy(rr)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                models.fit(bad, np.ones(8), models.matrix()[0])

    def test_all_A_B_numeric_at_large_batches(self):
        rr = fixtures()
        y = np.arange(1., 9.)
        for c in models.matrix():
            if c['kind'] == 'C':
                continue
            s = models.fit(rr, y, c)
            p = models.predict(s, rr)
            self.assertTrue(np.isfinite(p).all())
            if c['kind'] == 'A':
                x = models.design(rr, c)
                z = (x-s['mean'])/s['scale']
                b = np.linalg.lstsq(np.vstack((z, math.sqrt(c['alpha'])*np.eye(z.shape[1]))), np.r_[np.log(y)-np.log(y).mean(), np.zeros(z.shape[1])], rcond=None)[0]
                np.testing.assert_allclose(s['beta'], b, atol=1e-10)
            else:
                self.assertTrue((np.array(s['beta']) >= 0).all())

    def test_C_matches_base_when_residual_zero(self):
        rr = fixtures()
        c = models.matrix()[-1]
        base = dict(candidate=dict(id=c['base_id'], method='physics_proxy'), training_condition_ids=[r['condition_id'] for r in rr], columns=['ln_total_macs', 'ln_amortized_proxy_bytes', 'inverse_batch'],
            raw_min=[-100, -100, 0], raw_max=[100, 100, 1], physics=dict(shape='sum', inverse_overhead=True, medians=[100, 100], rate=1., coefficients=[1., .1, .1]))
        p = timing.predict(base, rr)['values']
        s = models.fit(rr, p, c, base)
        np.testing.assert_allclose(models.predict(s, rr), p, atol=1e-12)
        self.assertEqual(c['base_id'], 'physics_proxy_4')

    def test_real_join_and_split_contract(self):
        tr, te = historical_rows(), transfer_features()
        self.assertEqual(len(tr), 80)
        self.assertEqual(len(te), 24)
        self.assertTrue(all('targets' not in r for r in te))
        split_guard(tr, te)
        for _, a, b in timing.folds(tr):
            split_guard(a, b)
            self.assertTrue(all(len([r for r in b if r['model'] == name]) == 4 for name in {r['model'] for r in b}))
        with self.assertRaises(ValueError):
            train_guard([te[0]], [1.])

    def test_same_matrix_as_prior_and_no_promotion(self):
        cs = models.matrix()
        self.assertEqual(len(cs), 12)
        self.assertEqual(len(models.groups(cs)['V8_joint']), 10)
        self.assertEqual({c['base_id'] for c in cs if c['kind'] == 'C'}, {'physics_proxy_2', 'physics_proxy_4'})

if __name__ == '__main__':
    unittest.main()
