import copy
import json
import math
import unittest
import numpy as np
import models
from common import train_guard, split_guard, feature_math, timing

def fixtures():
    result = []
    for i in range(8):
        b = (1, 2, 4)[i % 3]
        f = dict(total_macs_per_image=100.+i*30, fp32_weight_storage_bytes=40.+i*8,
                 depthwise_mac_fraction=.1, pointwise_mac_fraction=.4, linear_mac_fraction=.1,
                 eligible_tensor_calls=10+i, standard_conv_macs_per_image=60.+i*18,
                 pointwise_conv_macs_per_image=40.+i*12, other_grouped_conv_macs_per_image=0.,
                 depthwise_conv_macs_per_image=10.+i*3, linear_macs_per_image=10.+i*3,
                 other_tensor_visits_per_image=20.+i, logical_activation_visits_per_image=40.+i*4)
        f.update(ln_total_macs=math.log(f['total_macs_per_image']), ln_weight_bytes=math.log(f['fp32_weight_storage_bytes']),
                 ln_logical_visits=math.log(f['logical_activation_visits_per_image']), ln1p_eligible_calls=math.log1p(f['eligible_tensor_calls']),
                 ln_amortized_proxy_bytes=math.log(f['fp32_weight_storage_bytes']/b+4*f['logical_activation_visits_per_image']),
                 ln_batch=math.log(b), inverse_batch=1/b)
        n = dict(conv_kernel_area_mac_weighted=3.+i, conv_output_channels_mac_weighted=10.+i,
                 conv_output_spatial_area_mac_weighted=16., large_kernel_depthwise_mac_fraction=.1,
                 tensor_path_call_depth=10+i, extra_tensor_consumer_edges=i, residual_like_add_count=2,
                 abstract_out_of_place_live_bytes_batch1=400.+i*4)
        result.append(dict(model=str(i), family_group=str(i), condition_id=str(i), repeat_run_ids=[f'{i}-{k}' for k in range(3)],
                           role='development20', cohort='historical20', dataset_id='gpu_short', energy_fit_eligible=True,
                           batch_size=b, v6_features=f, features=f, new_features=n))
    return result

class EnergyTests(unittest.TestCase):
    def test_ridge_against_augmented_lstsq_and_roundtrip(self):
        rows = fixtures()
        y = np.arange(1., 9.)
        for candidate in [c for c in models.matrix() if c['kind'] == 'A']:
            state = models.fit(rows, y, candidate)
            raw = models.design(rows, candidate)
            z = (raw-state['mean'])/state['scale']
            beta = np.linalg.lstsq(np.vstack((z, np.sqrt(candidate['alpha'])*np.eye(z.shape[1]))),
                                   np.r_[np.log(y)-np.log(y).mean(), np.zeros(z.shape[1])], rcond=None)[0]
            np.testing.assert_allclose(beta, state['beta'], atol=1e-11)
            np.testing.assert_allclose(models.predict(state, rows), np.exp(np.log(y).mean()+z@beta), rtol=1e-10)
            self.assertEqual(models.predict(state, rows), models.predict(json.loads(json.dumps(state)), rows))

    def test_nonnegative_known_solution_and_kkt(self):
        rows = fixtures()
        for candidate in [c for c in models.matrix() if c['kind'] == 'B']:
            state = models.fit(rows, np.full(8, 2.), candidate)
            np.testing.assert_allclose(models.predict(state, rows), 2., atol=1e-10)
            self.assertTrue((np.array(state['beta']) >= 0).all())
        x = np.array([[1., 0], [1, 1], [1, 2]])
        _, beta, _ = timing.nnls_faces(x, np.array([3., 2, 1]))
        np.testing.assert_allclose(beta, [2., 0], atol=1e-12)

    def test_frozen_base_identity_and_no_mutation(self):
        rows = fixtures()
        y = np.arange(1., 9.)
        c = models.matrix()[-1]
        base = dict(candidate=dict(id=c['base_id'], method='physics_proxy'), training_condition_ids=[r['condition_id'] for r in rows],
                    columns=['ln_total_macs', 'ln_amortized_proxy_bytes', 'inverse_batch'],
                    raw_min=[-100, -100, 0], raw_max=[100, 100, 1],
                    physics=dict(shape='sum', inverse_overhead=True, medians=[100, 100], rate=1., coefficients=[1., .1, .1]))
        truth = timing.predict(base, rows)['values']
        before = copy.deepcopy(base)
        state = models.fit(rows, truth, c, base)
        np.testing.assert_allclose(state['beta'], 0., atol=1e-12)
        np.testing.assert_allclose(models.predict(state, rows), truth, rtol=1e-12)
        self.assertEqual(base, before)
        bad = copy.deepcopy(base)
        bad['training_condition_ids'].pop()
        with self.assertRaises(ValueError):
            models.fit(rows, y, c, bad)

    def test_guards(self):
        rows = fixtures()
        for key, value in [('role', 'known_transfer6'), ('dataset_id', 'gpu_large'), ('energy_fit_eligible', False), ('batch_size', 8)]:
            bad = copy.deepcopy(rows)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                models.fit(bad, np.ones(8), models.matrix()[0])
        with self.assertRaises(ValueError):
            models.fit(rows, np.zeros(8), models.matrix()[0])
        with self.assertRaises(ValueError):
            split_guard(rows[:2], rows[1:])
        split_guard(rows[:4], rows[4:])

    def test_scaler_and_ood_training_only(self):
        rows = fixtures()
        c = models.matrix()[4]
        state = models.fit(rows[:6], np.arange(1., 7.), c)
        frozen = copy.deepcopy(state)
        test = copy.deepcopy(rows[6:])
        test[0]['v6_features']['total_macs_per_image'] = 1e20
        models.predict(state, test)
        self.assertEqual(state, frozen)
        ref = feature_math.ood_reference([[0., 1], [1, 1], [2, 1]], ['seen'])
        self.assertEqual(ref['threshold'], 1/np.std([0., 1, 2]))
        warning = feature_math.ood_check(ref, [3., 2], ['new'])
        self.assertEqual(warning['out_of_range_columns'], [0, 1])
        self.assertEqual(warning['unseen_operator_configurations'], ['new'])

    def test_selection_matrix_small_fixed(self):
        cs = models.matrix()
        self.assertEqual(len(cs), 12)
        self.assertEqual(len(models.groups(cs)['V8_joint']), 10)
        self.assertFalse(any(c['group'] == 'F0' for c in models.groups(cs)['V8_joint']))

if __name__ == '__main__':
    unittest.main()
