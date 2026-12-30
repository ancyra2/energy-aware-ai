"""Tiny numerical fixtures for the separate comparison, no model/device runs."""
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from energy_benchmark.benchmark import method_comparison as m
from test_pi_prediction_v5 import fixture as old_fixture

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import compare_pi_prediction_methods as driver
    import verify_pi_method_comparison as independent


def fixture():
    dataset, old_config = old_fixture()
    for i, row in enumerate(dataset['models']): row['activation_io_elements_per_image'] = 100 * (i + 1)
    config = yaml.safe_load((ROOT / 'configs/pi_method_comparison_v1.yaml').read_text())
    rows = m.build_rows(dataset, old_config, config)
    return rows, dataset, old_config, config


class MethodComparisonTests(unittest.TestCase):
    def setUp(self): self.rows, self.dataset, self.old_config, self.config = fixture()

    def test_same_information_raw_units(self):
        row = self.rows[0]; source = self.dataset['models'][0]
        self.assertEqual(row['conv_gmacs'], source['conv_macs'] / 1e9)
        self.assertEqual(row['parameter_storage_mib'], 4 * source['parameter_count'] / 2 ** 20)
        self.assertEqual(row['io_million_elements'], source['activation_io_elements_per_image'] / 1e6)

    def test_saved_io_reconciliation(self):
        self.dataset['models'][0]['activation_io_elements_per_image'] += 1
        with self.assertRaisesRegex(ValueError, 'IO reconciliation'): m.build_rows(self.dataset, self.old_config, self.config)

    def test_no_grid_expansion(self):
        self.config['methods']['rbf_log'].append({'alpha': 100., 'gamma': .01})
        with self.assertRaisesRegex(ValueError, 'expansion'): m.validate_config(self.config)

    def test_reporting_stays_disabled(self):
        self.config['thesis_editing_enabled'] = True
        with self.assertRaisesRegex(ValueError, 'without thesis'): m.validate_config(self.config)

    def test_quadratic_has_24_unique_terms(self):
        result = m.representation(self.rows[0], 'quadratic_log')
        self.assertEqual(len(result), 24)
        self.assertNotIn('batch_is_2^2', result)
        self.assertNotIn('batch_is_2*batch_is_4', result)
        key = m.CORE[0] + '*' + m.CORE[4]
        self.assertEqual(result[key], self.rows[0][m.CORE[0]] * self.rows[0][m.CORE[4]])

    def test_all_methods_against_independent_equations(self):
        rows = {r['condition_id']: r for r in self.rows}
        for name, grid in m.GRIDS.items():
            with self.subTest(method=name):
                fitted = m.fit(self.rows, name, m.TARGETS[0], grid[0])
                independent.check_fit(fitted, rows)
                for row in self.rows[::8]:
                    self.assertAlmostEqual(m.predict(fitted, row), independent.predict(fitted, row), places=9)
                json.dumps(fitted, allow_nan=False)

    def test_log_ridge_matches_frozen_math(self):
        ours = m.fit(self.rows, 'ridge_log', m.TARGETS[0], {'alpha': 1.})
        previous = m.v5.fit(self.rows, 'v5_compute_weights', m.TARGETS[0], 1.)
        for row in self.rows:
            self.assertAlmostEqual(m.predict(ours, row), m.v5.historical.predict(previous, row), places=10)

    def test_population_scaler_only_training_rows(self):
        train = self.rows[:9]
        fitted = m.fit(train, 'ridge_original', m.TARGETS[0], {'alpha': 1.})
        for j, key in enumerate(m.CORE):
            self.assertEqual(fitted['means'][j], statistics.mean(r[key] for r in train))
            self.assertEqual(fitted['scales'][j], statistics.pstdev(r[key] for r in train) or 1.)

    def test_ols_recovers_affine_function_and_retains_negative(self):
        rows = copy.deepcopy(self.rows[:9])
        for i, row in enumerate(rows):
            for key in m.CORE: row[key] = 0.
            row[m.CORE[0]] = float(i)
            row[m.TARGETS[0]] = 2. + 3. * i
        fitted = m.fit(rows, 'ols_original', m.TARGETS[0], {})
        self.assertAlmostEqual(fitted['intercept'], statistics.mean(r[m.TARGETS[0]] for r in rows))
        query = copy.deepcopy(rows[0]); query[m.CORE[0]] = -2.
        self.assertAlmostEqual(m.predict(fitted, query), -4.)

    def test_constant_log_target_kernel(self):
        rows = copy.deepcopy(self.rows)
        for row in rows: row[m.TARGETS[0]] = 2.
        fitted = m.fit(rows, 'rbf_log', m.TARGETS[0], m.GRIDS['rbf_log'][0])
        self.assertTrue(all(abs(c) < 1e-12 for c in fitted['dual_coefficients']))
        self.assertAlmostEqual(m.predict(fitted, self.rows[-1]), 2.)

    def test_centered_kernel_has_zero_means(self):
        fitted = m.fit(self.rows[:12], 'rbf_log', m.TARGETS[0], m.GRIDS['rbf_log'][0])
        z = np.asarray(fitted['training_z']); matrix = m.kernel(z, z, fitted['params']['gamma'])
        centered = matrix - fitted['kernel_column_means'] - np.asarray(fitted['kernel_column_means'])[:, None] + fitted['kernel_grand_mean']
        self.assertLess(float(np.max(np.abs(centered.mean(axis=0)))), 1e-14)

    def test_knn_geometric_mean_and_deterministic_ties(self):
        rows = copy.deepcopy(self.rows[:9])
        for i, row in enumerate(rows):
            for key in m.CORE: row[key] = 0.
            row[m.TARGETS[0]] = float(i + 1)
        fitted = m.fit(list(reversed(rows)), 'knn_log', m.TARGETS[0], {'k': 3})
        expected = math.exp(statistics.mean(math.log(r[m.TARGETS[0]]) for r in sorted(rows, key=lambda r:r['condition_id'])[:3]))
        self.assertAlmostEqual(m.predict(fitted, rows[0]), expected)

    def test_huber_downweights_without_dropping(self):
        rows = copy.deepcopy(self.rows)
        rows[0][m.TARGETS[0]] *= 100000.
        fitted = m.fit(rows, 'huber_log', m.TARGETS[0], {'alpha': 1.})
        self.assertEqual(len(fitted['huber_final_weights']), len(rows))
        self.assertTrue(any(0 < w < 1 for w in fitted['huber_final_weights']))
        self.assertTrue(fitted['huber_converged'])
        self.assertLessEqual(fitted['huber_relative_coefficient_change'], 1e-9)

    def test_invalid_labels_and_parameters(self):
        with self.assertRaisesRegex(ValueError, 'Unregistered'): m.fit(self.rows, 'rbf_log', m.TARGETS[0], {'alpha': 999, 'gamma': 1})
        self.rows[0][m.TARGETS[0]] = 0.
        with self.assertRaisesRegex(ValueError, 'positive'): m.fit(self.rows, 'ridge_log', m.TARGETS[0], {'alpha': 1.})

    def test_fixed_tie_rule(self):
        trials = [{'method': 'ridge_log', 'params': {'alpha': alpha}, 'equal_group_mae': 1.} for alpha in (.1, 1., 10., 100.)]
        self.assertEqual(m.select(trials)['params']['alpha'], 100.)
        trials.append({'method': 'training_median', 'params': {}, 'equal_group_mae': 1.})
        self.assertEqual(m.select(trials)['method'], 'training_median')

    def test_fit_archive_lossless_and_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fits.gz'; archive = driver.FitArchive(path)
            reference = archive.append({'fit': {'test': [1., 2.]}}); archive.close()
            with gzip.open(path, 'rb') as stream: line = stream.readline().rstrip(b'\n')
            self.assertEqual(hashlib.sha256(line).hexdigest(), reference['payload_sha256'])
            self.assertEqual(json.loads(line)['fit_id'], reference['fit_id'])
            with self.assertRaises(FileExistsError): driver.FitArchive(path)

    def test_nested_fixture_counts_and_outer_disjointness(self):
        # One tiny mathematical fixture architecture from each group; no CNN.
        first = {}
        for row in self.rows: first.setdefault(row['family_group'], row['model'])
        rows = [r for r in self.rows if r['model'] == first[r['family_group']]]
        counter = 0
        def audit(record):
            nonlocal counter
            counter += 1
            train = record['fit']['diagnostics']['training_condition_ids']
            held = record['outer_held_group']
            self.assertFalse(any(r['family_group'] == held and r['condition_id'] in train for r in rows))
            if record['stage'] == 'inner':
                self.assertFalse(any(r['family_group'] == record['inner_held_group'] and r['condition_id'] in train for r in rows))
            return {'fit_id': str(counter), 'payload_sha256': 'fixture'}
        result = m.evaluate(rows, audit)
        self.assertEqual(counter, 3504)
        self.assertEqual(len(result['predictions']), 24 * 2 * 10)
        for record in result['selections']:
            expected = m.select(record['trials'])
            self.assertEqual(record['joint_selection']['method'], expected['method'])
            for trial in record['trials']:
                self.assertEqual(trial['equal_group_mae'], statistics.mean(f['mae'] for f in trial['inner_folds']))

    def test_existing_outputs_rejected_before_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); path=root/'docs/analysis/result'; path.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'Existing outputs'): driver.run(root,path,root/'artifacts/analysis/fit.gz')

    def test_import_does_not_initialize_torch(self):
        result = subprocess.run([sys.executable,'-c',
            'import sys; from energy_benchmark.benchmark import method_comparison; assert "torch" not in sys.modules'], capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__ == '__main__': unittest.main()
