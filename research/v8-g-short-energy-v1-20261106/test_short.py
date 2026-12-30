import copy
import unittest
import models
import study
from common import *

old_tests = load_module('prior_v8_math_fixtures_for_short', ROOT/'research/v8-energy-v1-20261106/test_energy.py')

def fixtures():
    rows = old_tests.fixtures()
    for r in rows:
        r['dataset_id'] = DATASET
    return rows

class ShortTests(unittest.TestCase):
    def test_protocol_and_cohort_guards(self):
        rows = fixtures()
        train_guard(rows, np.ones(8))
        for key, value in [('dataset_id', 'gpu_short'), ('dataset_id', 'gpu_g_large'), ('batch_size', 8), ('role', 'known_transfer6')]:
            rr = copy.deepcopy(rows)
            rr[0][key] = value
            with self.assertRaises(ValueError):
                models.fit(rr, np.ones(8), models.matrix()[0])

    def test_A_B_independent_arithmetic(self):
        rows, y = fixtures(), np.arange(1., 9.)
        for c in models.matrix():
            if c['kind'] == 'C':
                continue
            s = models.fit(rows, y, c)
            self.assertTrue(np.isfinite(models.predict(s, rows)).all())
            if c['kind'] == 'A':
                raw = models.design(rows, c)
                z = (raw-s['mean'])/s['scale']
                b = np.linalg.lstsq(np.vstack((z, math.sqrt(c['alpha'])*np.eye(z.shape[1]))), np.r_[np.log(y)-np.log(y).mean(), np.zeros(z.shape[1])], rcond=None)[0]
                np.testing.assert_allclose(s['beta'], b, atol=1e-10)
            else:
                self.assertTrue((np.array(s['beta']) >= 0).all())

    def test_C_reuses_exact_context(self):
        rows = fixtures()
        c = models.matrix()[-1]
        base = dict(candidate=dict(id=c['base_id'], method='physics_proxy'), training_condition_ids=[r['condition_id'] for r in rows], columns=['ln_total_macs', 'ln_amortized_proxy_bytes', 'inverse_batch'],
            raw_min=[-100, -100, 0], raw_max=[100, 100, 1], physics=dict(shape='sum', inverse_overhead=True, medians=[100, 100], rate=1., coefficients=[1., .1, .1]))
        y = timing.predict(base, rows)['values']
        s = models.fit(rows, y, c, base)
        np.testing.assert_allclose(models.predict(s, rows), y, atol=1e-12)
        base['training_condition_ids'].pop()
        with self.assertRaises(ValueError):
            models.fit(rows, y, c, base)

    def test_real_features_and_train_means(self):
        rows, test = joined('historical20'), features_for('additional6_retrospective')
        self.assertEqual(len(rows), 60)
        self.assertEqual(len(test), 18)
        self.assertTrue(all('targets' not in r for r in test))
        split_guard(rows, test)
        for _, tr, te in timing.folds(rows):
            split_guard(tr, te)
            self.assertTrue(all(len([r for r in te if r['model'] == n]) == 3 for n in {r['model'] for r in te}))
        self.assertEqual(len({i for r in rows for i in r['repeat_run_ids']}), 180)

    def test_fixed_budgets_and_timing_route(self):
        self.assertEqual(len(study.reference_matrix()), 28)
        self.assertEqual(len(timing.reference_matrix()), 4)
        self.assertEqual(len(models.matrix()), 12)
        self.assertEqual(TIME_ROUTE, 'physics_proxy_4')
        self.assertEqual((32+1+28+12)*37, 2701)

if __name__ == '__main__':
    unittest.main()
