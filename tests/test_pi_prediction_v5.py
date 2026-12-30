"""Small saved-data/math fixtures: no torch, checkpoint, image or sensor."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from energy_benchmark.benchmark import static_prediction_v5 as m

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import evaluate_pi_prediction_v5 as driver
    import verify_pi_prediction_v5 as independent


def fixture():
    config = yaml.safe_load((ROOT / 'configs/pi_prediction_v5.yaml').read_text())
    names = [name for values in config['groups'].values() for name in values]
    models, conditions, runs = [], [], []
    for i, name in enumerate(names):
        conv, linear = 1000 * (i + 1), 0 if name == 'squeezenet1_1' else 10 * (i + 1)
        models.append({'model': name, 'checkpoint_sha256': str(i), 'conv_macs': conv,
                       'linear_macs': linear, 'conv_linear_macs_per_image': conv + linear,
                       'parameter_count': 100 * (i + 1), 'fp32_parameter_storage_bytes': 400 * (i + 1)})
        for batch in (1, 2, 4):
            cid = f'{name}:batch={batch}'
            row = {'condition_id': cid, 'model': name, 'batch_size': batch, 'checkpoint_sha256': str(i),
                   'status': 'verified', 'family_group': 'historical', 'v4_role': 'development',
                   'repeat_count': 3, 'run_ids': [f'{cid}:r={r}' for r in (1, 2, 3)],
                   'ln_macs': math.log(conv + linear), 'ln_conv_linear_io': math.log(100 * (i + 1)),
                   'batch_is_2': int(batch == 2), 'batch_is_4': int(batch == 4),
                   'depthwise_mac_fraction': i / 25, 'other_grouped_mac_fraction': 0.0,
                   'ln1p_other_tensor_visits': math.log1p(i)}
            for target, scale in zip(m.TARGETS, (.3, 30.)):
                center = scale * (i + 1) ** .5 * {1: 1, 2: .9, 4: 1.1}[batch]
                values = [center * .95, center, center * 1.05]
                row.update({target: statistics.mean(values), target + '_repeat_values': values,
                            target + '_sample_sd': statistics.stdev(values),
                            target + '_cv_percent': 100 * statistics.stdev(values) / statistics.mean(values)})
            conditions.append(row)
            for j, rid in enumerate(row['run_ids']):
                runs.append({'run_id': rid, 'condition_id': cid, **{t: row[t + '_repeat_values'][j] for t in m.TARGETS}})
    dataset = {'schema_version': '1.0', 'source_kind': 'model_estimate', 'local_physical_validation': False,
               'refitting_performed': False, 'models': models, 'conditions': conditions, 'runs': runs,
               'diagnostic_bridge_runs': [{'run_id': 'bridge-only'}]}
    return dataset, config


class StaticV5Tests(unittest.TestCase):
    def setUp(self):
        self.dataset, self.config = fixture()
        self.rows = m.build_rows(self.dataset, self.config)

    def test_saved_rows_are_not_mutated(self):
        self.assertEqual(self.dataset, fixture()[0])
        self.assertEqual(len(self.rows), 60)
        self.assertTrue(all(r['family_group_v4'] == 'historical' for r in self.rows))

    def test_zero_linear_and_storage_transform(self):
        row = next(r for r in self.rows if r['model'] == 'squeezenet1_1')
        self.assertEqual(row['ln1p_linear_macs'], 0)
        model = next(r for r in self.dataset['models'] if r['model'] == row['model'])
        self.assertAlmostEqual(row['ln_fp32_parameter_storage_bytes'], math.log(model['parameter_count']) + math.log(4))

    def test_mac_reconciliation_rejects_bad_counts(self):
        self.dataset['models'][0]['linear_macs'] += 1
        with self.assertRaisesRegex(ValueError, 'reconciliation'): m.build_rows(self.dataset, self.config)

    def test_storage_rejects_traffic_guess(self):
        self.dataset['models'][0]['fp32_parameter_storage_bytes'] += 1
        with self.assertRaisesRegex(ValueError, 'four bytes'): m.build_rows(self.dataset, self.config)

    def test_bridge_overlap_rejected(self):
        self.dataset['diagnostic_bridge_runs'][0]['run_id'] = self.dataset['runs'][0]['run_id']
        with self.assertRaisesRegex(ValueError, 'bridge'): m.build_rows(self.dataset, self.config)

    def test_repeat_label_tampering_rejected(self):
        self.dataset['runs'][0][m.TARGETS[0]] += .1
        with self.assertRaisesRegex(ValueError, 'run labels'): m.build_rows(self.dataset, self.config)

    def test_missing_condition_rejected(self):
        self.dataset['conditions'].pop()
        with self.assertRaisesRegex(ValueError, 'coverage'): m.build_rows(self.dataset, self.config)

    def test_grid_expansion_rejected(self):
        self.config['evaluation']['alpha_grid'].append(1000.)
        with self.assertRaisesRegex(ValueError, 'evaluation'): m.build_rows(self.dataset, self.config)

    def test_duplicate_group_model_rejected(self):
        self.config['groups']['inception'].append('resnet18')
        with self.assertRaisesRegex(ValueError, 'unique'): m.build_rows(self.dataset, self.config)

    def test_plain_conv_models_held_together(self):
        fold = next(f for f in m.historical.split_manifest(self.rows) if f['held_out_family'] == 'plain_conv_large_classifier')
        self.assertEqual({r['model'] for r in self.rows if r['condition_id'] in fold['held_out_condition_ids']}, {'alexnet', 'vgg11_bn'})

    def test_core_fit_matches_independent_cholesky(self):
        for alpha in m.ALPHAS:
            fitted = m.fit(self.rows, 'v5_compute_weights', m.TARGETS[0], alpha)
            self.assertLess(independent.verify_fit(fitted, {r['condition_id']: r for r in self.rows}), 1e-10)

    def test_common_reference_exactly_reuses_v4_math(self):
        actual = m.fit(self.rows, 'common_data_v4_reference', m.TARGETS[0], 1.)
        expected = m.historical.fit(self.rows, 'positive_operation_proxy', m.TARGETS[0], 1.)
        for key in expected: self.assertEqual(actual[key], expected[key])

    def test_constant_columns_and_intercept(self):
        rows = copy.deepcopy(self.rows[:3])
        for r in rows: r[m.TARGETS[0]] = 2.
        fitted = m.fit(rows, 'v5_compute_weights', m.TARGETS[0], 1.)
        self.assertEqual(fitted['scales'][0], 1.)
        self.assertIn(m.CORE[0], fitted['diagnostics']['constant_columns'])
        self.assertAlmostEqual(fitted['intercept'], math.log(2))
        self.assertTrue(all(abs(c) < 1e-12 for c in fitted['coefficients']))

    def test_fit_only_training_scaler(self):
        fitted = m.fit(self.rows[:3], 'v5_compute_weights', m.TARGETS[0], 1.)
        self.assertEqual(fitted['means'][0], self.rows[0][m.CORE[0]])
        self.assertNotEqual(fitted['means'][0], statistics.mean(r[m.CORE[0]] for r in self.rows))

    def test_exact_alpha_tie_larger_alpha(self):
        trials = [{'method': 'v5_compute_weights', 'alpha': a, 'equal_family_mae': 1.} for a in m.ALPHAS]
        self.assertEqual(m.select(trials)['alpha'], 100.)

    def test_nonpositive_target_rejected(self):
        self.rows[0][m.TARGETS[0]] = 0
        with self.assertRaisesRegex(ValueError, 'Invalid fit'): m.fit(self.rows, 'v5_compute_weights', m.TARGETS[0], 1.)

    def test_invalid_method_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unregistered'): m.fit(self.rows, 'posthoc_candidate', m.TARGETS[0], 1.)

    def test_negative_and_constant_r2_preserved(self):
        self.assertLess(m.historical.scores([{'actual': 1., 'predicted': 10.}, {'actual': 2., 'predicted': 10.}])['r2'], 0)
        self.assertIsNone(m.historical.scores([{'actual': 1., 'predicted': 2.}])['r2'])

    def test_full_fixture_evaluation_coverage_and_leakage(self):
        evaluated = m.evaluate(self.rows)
        self.assertEqual(len(evaluated['predictions']), 360)
        self.assertEqual(len(evaluated['metrics']), 192)
        self.assertEqual(len(evaluated['batch_selection']), 120)
        for record in evaluated['fits']:
            outer_test = set(record['held_out_condition_ids'])
            for trials in record['inner_trials'].values():
                for trial in trials:
                    maes = []
                    for fold in trial['inner_folds']:
                        train, test = set(fold['training_condition_ids']), set(fold['held_out_condition_ids'])
                        self.assertFalse(train & test | train & outer_test | test & outer_test)
                        maes.append(fold['mae'])
                    self.assertEqual(trial['equal_family_mae'], statistics.mean(maes))
        json.dumps(evaluated, allow_nan=False)

    def test_outer_held_labels_do_not_affect_selection(self):
        group = 'plain_conv_large_classifier'
        train = [r for r in self.rows if r['family_group'] != group]
        before = m.select(m.tune(train, 'v5_compute_weights', m.TARGETS[0]))
        for row in self.rows:
            if row['family_group'] == group: row[m.TARGETS[0]] *= 1000
        after = m.select(m.tune([r for r in self.rows if r['family_group'] != group], 'v5_compute_weights', m.TARGETS[0]))
        self.assertEqual(before, after)

    def test_batch_ties_only_tied_minima(self):
        predictions = []
        for target in m.TARGETS:
            for method in m.METHODS:
                for batch in (1, 2, 4):
                    predictions.append({'model': 'm', 'target': target, 'method': method,
                                        'batch_size': batch, 'actual': {1: 3, 2: 1, 4: 2}[batch], 'predicted': 1.})
        for row in m.batch_selection(predictions):
            self.assertEqual(row['predicted_minimum_batches'], [1, 2, 4])
            self.assertEqual(row['observed_minimum_batches'], [2]); self.assertFalse(row['match'])

    def test_existing_output_refused_before_loading_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); output = root / 'docs/analysis/result'; output.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'Output exists'): driver.run(root, output)

    def test_import_does_not_initialize_torch(self):
        completed = subprocess.run([sys.executable, '-c',
            'import sys; from energy_benchmark.benchmark import static_prediction_v5; '
            'assert "torch" not in sys.modules; assert "torchvision" not in sys.modules'], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == '__main__':
    unittest.main()
