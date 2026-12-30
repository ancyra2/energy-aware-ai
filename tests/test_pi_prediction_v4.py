"""Tiny numeric fixtures for registered V4; no model, image, sensor or observer."""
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

from energy_benchmark.benchmark import static_prediction_v4 as m
from energy_benchmark.benchmark.saved_results import describe

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import evaluate_pi_prediction_v4 as driver


def fixture(count=6):
    rows = []
    for i in range(count):
        for j, batch in enumerate((1, 2, 4)):
            row = {'condition_id': f'm{i}:batch={batch}', 'model': f'm{i}', 'family_group': f'g{i % 6}',
                'batch_size': batch, 'prediction_role': 'development', 'checkpoint_sha256': f'{i + 1:064x}',
                'repeat_count': 3, 'run_ids': [f'{i * 9 + j * 3 + r:032x}' for r in (1, 2, 3)],
                'source_campaign_context_only': 'original8', 'ln_macs': float(i), 'ln_conv_linear_io': float(i) / 2,
                'ln_batch': math.log(batch), 'batch_is_2': int(batch == 2), 'batch_is_4': int(batch == 4),
                'depthwise_mac_fraction': i / (count + 1), 'other_grouped_mac_fraction': 0.,
                'ln1p_other_tensor_visits': math.log1p(i + 1)}
            for target, scale in zip(m.TARGETS, (.2, 20.)):
                center = scale * math.exp(.05 * i) * {1: 1, 2: .85, 4: 1.1}[batch]
                values = describe([center * .9, center, center * 1.1])
                row.update({target: values['mean'], target + '_sample_sd': values['sample_stddev'],
                    target + '_cv_percent': values['cv_percent'], target + '_repeat_values': values['values']})
            rows.append(row)
    return rows


def static_fixture(rows):
    names = list(dict.fromkeys(k for _, features in m.CANDIDATES.values() for k in features))
    features = [{k: row[k] for k in ('condition_id', 'model', 'family_group', 'batch_size', 'prediction_role', 'checkpoint_sha256', *names)}
        for row in rows]
    for row in features: row['status'] = 'verified'
    models = [{'model': name, 'parameter_count': 1000, 'conv_linear_macs_per_image': 10000,
        'activation_io_elements_per_image': 1000} for name in ('alexnet', 'vgg11_bn', 'googlenet')]
    for i, name in enumerate(('alexnet', 'vgg11_bn', 'googlenet')):
        for batch in (1, 2, 4):
            row = copy.deepcopy(features[0]); row.update(condition_id=f'{name}:batch={batch}', model=name,
                family_group=f'prospective-{i}', batch_size=batch, prediction_role='prospective_test',
                ln_batch=math.log(batch), batch_is_2=int(batch == 2), batch_is_4=int(batch == 4))
            features.append(row)
    return {'feature_names': names, 'features': features, 'models': models}


def old_fixture():
    fit = {'features': ['conv_linear_macs_per_image', 'activation_io_elements_per_image', 'batch_size'],
        'target_mode': 'original', 'means': [0., 0., 0.], 'scales': [1., 1., 1.],
        'intercept': -1., 'coefficients': [0., 0., 0.]}
    return {'status': 'locked', 'method': 'compute_tensor_original',
        'targets': {k: {'fit': fit} for k in ('estimated_energy_per_image_j', 'pipeline_ms_per_image')},
        'feature_ranges': {k: [1, 100000] for k in fit['features']}}


class V4MathTests(unittest.TestCase):
    def test_scaler_uses_population_sd_and_constant_scale_one(self):
        rows = fixture(); fitted = m.fit(rows, 'positive_operation_proxy', m.TARGETS[0], 1.)
        self.assertEqual(fitted['means'][0], statistics.mean(r['ln_macs'] for r in rows))
        self.assertEqual(fitted['scales'][0], statistics.pstdev(r['ln_macs'] for r in rows))
        self.assertIn('other_grouped_mac_fraction', fitted['diagnostics']['constant_columns'])
        self.assertEqual(fitted['scales'][5], 1.)
        self.assertEqual(fitted['coefficients'][5], 0.)

    def test_unpenalized_intercept_ridge_closed_form(self):
        rows = fixture()[:2]
        for r, x in zip(rows, (-.5, .5)):
            r.update(ln_macs=x, ln_conv_linear_io=0., ln_batch=0.)
            r[m.TARGETS[0]] = 2 + 3 * x
        fitted = m.fit(rows, 'expanded_v3_reference', m.TARGETS[0], 1.)
        self.assertAlmostEqual(fitted['intercept'], 2.)
        self.assertAlmostEqual(fitted['coefficients'][0], 1.)
        self.assertEqual(fitted['diagnostics']['standardized_design_rank_including_intercept'], 2)
        self.assertLess(m.predict(fitted, {**rows[0], 'ln_macs': -3.}), 0.)

    def test_expanded_reference_matches_existing_v3_formulation(self):
        rows = fixture(); old = [{**r, 'conv_linear_macs_per_image': math.exp(r['ln_macs']),
            'activation_io_elements_per_image': math.exp(r['ln_conv_linear_io'])} for r in rows]
        previous = driver.historical.fit(old, ['conv_linear_macs_per_image', 'activation_io_elements_per_image', 'batch_size'], m.TARGETS[0], 'original', 1.)
        fitted = m.fit(rows, 'expanded_v3_reference', m.TARGETS[0], 1.)
        for row, oldrow in zip(rows, old): self.assertAlmostEqual(m.predict(fitted, row), driver.historical.predict(previous, oldrow), places=13)

    def test_unregistered_alpha_candidate_and_invalid_targets_fail(self):
        for candidate, alpha in (('new-feature-model', 1.), ('positive_core', .01), ('positive_core', True)):
            with self.subTest(candidate=candidate, alpha=alpha), self.assertRaises(ValueError): m.fit(fixture(), candidate, m.TARGETS[0], alpha)
        for value in (0., -1., float('nan'), True):
            rows = fixture(); rows[0][m.TARGETS[0]] = value
            with self.subTest(value=value), self.assertRaises(ValueError): m.fit(rows, 'positive_core', m.TARGETS[0], 1.)

    def test_log_overflow_and_underflow_are_failures(self):
        fitted = m.fit(fixture(), 'positive_core', m.TARGETS[0], 1.)
        for intercept in (1e6, -1e6):
            changed = {**fitted, 'intercept': intercept}
            with self.subTest(intercept=intercept), self.assertRaises(ValueError): m.predict(changed, fixture()[0])

    def test_selection_exact_ties_prefer_fewer_features_then_larger_alpha(self):
        rows = fixture()
        for r in rows: r[m.TARGETS[0]] = 1.
        selected = m.select(m.tune(rows, m.TARGETS[0]), m.POSITIVE)
        self.assertEqual((selected['candidate'], selected['alpha']), ('positive_core', 100.))

    def test_inner_folds_disjoint_train_scalers_and_equal_family_weight(self):
        rows = fixture(); rows += [{**r, 'condition_id': r['condition_id'].replace('m0', 'copy'), 'model': 'copy'} for r in rows if r['model'] == 'm0']
        for trial in m.tune(rows, m.TARGETS[0]):
            self.assertAlmostEqual(trial['equal_family_mae'], statistics.mean(f['mae'] for f in trial['inner_folds']))
            for fold in trial['inner_folds']:
                self.assertFalse(set(fold['training_condition_ids']) & set(fold['held_out_condition_ids']))
                train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
                self.assertEqual(fold['fit']['means'][0], statistics.mean(r['ln_macs'] for r in train))
                self.assertNotIn(fold['held_out_family'], fold['fit']['diagnostics']['training_group_names'])

    def test_outer_labels_and_features_do_not_change_held_out_fit(self):
        rows = fixture(); before = m.evaluate(rows)
        for row in rows:
            if row['family_group'] == 'g0':
                row['ln_macs'] += 100
                for target in m.TARGETS: row[target] *= 100
        after = m.evaluate(rows)
        self.assertEqual([f for f in before['fits'] if f['held_out_family'] == 'g0'],
            [f for f in after['fits'] if f['held_out_family'] == 'g0'])

    def test_scores_retain_negative_r2_and_null_for_constant_target(self):
        value = m.scores([{'actual': 1., 'predicted': -1.}, {'actual': 2., 'predicted': -2.}])
        self.assertLess(value['r2'], 0)
        self.assertEqual(value['nonpositive_prediction_count'], 2)
        self.assertEqual(value['mape_percent'], 200.)
        self.assertIsNone(m.scores([{'actual': 1., 'predicted': 2.}])['r2'])

    def test_batch_ties_and_range_warnings_are_explicit(self):
        predictions = [{'target': t, 'method': method, 'model': 'fixture', 'batch_size': b, 'actual': {1: 2, 2: 1, 4: 3}[b], 'predicted': 1.}
            for t in m.TARGETS for method in m.METHODS for b in (1, 2, 4)]
        self.assertTrue(all(r['predicted_tie'] and r['predicted_minimum_batch'] == 1 and not r['match'] for r in m.batch_selection(predictions)))
        fitted = m.fit(fixture(), 'positive_core', m.TARGETS[0], 1.)
        self.assertIn('ln_macs', m.outside_ranges(fitted, {**fixture()[0], 'ln_macs': 1000}))


class V4DriverTests(unittest.TestCase):
    def test_strict_registered_development_rows(self):
        rows = fixture(17); static = static_fixture(rows)
        entries = [{'model': f'm{i}', 'family_group': f'g{i % 6}', 'role': 'development'} for i in range(17)]
        config = {'existing_models': entries[:11], 'new_models': entries[11:]}
        driver.validate_rows(rows, config, static)
        for field, value in (('prediction_role', 'prospective_test'), ('family_group', 'wrong'),
            ('checkpoint_sha256', 'wrong'), ('source_campaign_context_only', 'bridge'), (m.TARGETS[0], 100.)):
            changed = copy.deepcopy(rows); changed[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): driver.validate_rows(changed, config, static)

    def test_registered_fold_manifest_must_match(self):
        rows = fixture()
        outer = m.split_manifest(rows)
        plan = {'development_outer_folds': [{**f, 'inner_folds': m.split_manifest([r for r in rows if r['condition_id'] in f['training_condition_ids']])} for f in outer],
            'final_selection_folds': outer}
        driver.validate_folds(rows, plan)
        plan['development_outer_folds'][0]['inner_folds'][0]['held_out_condition_ids'].pop()
        with self.assertRaises(ValueError): driver.validate_folds(rows, plan)

    def test_prospective_features_never_change_final_fit_and_negative_old_forecasts_stay(self):
        rows = fixture(); final = m.final_fit(rows); before = copy.deepcopy(final); static = static_fixture(rows)
        for row in static['features']:
            if row['prediction_role'] == 'prospective_test': row['ln_macs'] += 100
        forecasts = driver.forecasts(final, static, old_fixture())
        self.assertEqual(final, before)
        self.assertEqual(len(forecasts), 72)
        self.assertTrue(all(r['actual'] is None for r in forecasts))
        self.assertTrue(all(r['predicted'] == -1. for r in forecasts if r['method'] == 'frozen_old_data_v3'))
        self.assertTrue(any(r['outside_training_range'] for r in forecasts if r['method'] == 'v4_joint_selection'))

    def test_prospective_cost_labels_and_missing_conditions_rejected(self):
        for change in ('label', 'missing', 'duplicate'):
            static = static_fixture(fixture())
            if change == 'label': static['features'][-1][m.TARGETS[0]] = 1.
            elif change == 'missing': static['features'].pop()
            else: static['features'][-1] = copy.deepcopy(static['features'][-2])
            with self.subTest(change=change), self.assertRaises(ValueError): driver.prospective_features(static)

    def test_end_to_end_seals_tiny_saved_rows_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root / 'docs/analysis/v4-fixture'; rows = fixture(17)
            old_path = root / driver.OLD_LOCK; old_path.parent.mkdir(parents=True); old_path.write_text(json.dumps(old_fixture()))
            static_path = root / driver.STATIC; static_path.parent.mkdir(parents=True); static_path.write_text(json.dumps(static_fixture(rows)))
            store = driver.saved.Sources(root, {})
            analysis = {'groups': {'fixture': [r['condition_id'] for r in rows]}, 'protected_v3_sources_verified': 0}
            with patch.object(driver, 'load_inputs', return_value=(rows, analysis, static_fixture(rows), store)):
                result = driver.run(output, root=root)
                with self.assertRaisesRegex(ValueError, 'Preserve existing'): driver.run(output, root=root)
            self.assertEqual(result['status'], 'locked_before_cost_tests')
            self.assertEqual(result['prospective_forecasts'], 72)
            evaluation = json.loads((output / 'evaluation.json').read_text())
            self.assertEqual(evaluation['prediction_count'], 510)
            seal = json.loads((output / 'seal.json').read_text())
            for path, checksum in seal['files'].items(): self.assertEqual(driver.digest(root / path), checksum)
            lock = json.loads((output / 'final_model.json').read_text())
            self.assertEqual(len(lock['training_run_ids']), 153)
            forecast = json.loads((output / 'prospective_predictions.json').read_text())
            self.assertEqual(forecast['final_model_sha256'], driver.digest(output / 'final_model.json'))
            self.assertFalse(forecast['actual_cost_labels_loaded'])

    def test_cli_invalid_option_and_output_path_fail_before_loading(self):
        with self.assertRaises(SystemExit) as error: driver.main(['--alpha', '.01'])
        self.assertEqual(error.exception.code, 2)
        with tempfile.TemporaryDirectory() as temporary, patch.object(driver, 'load_inputs') as loader:
            with self.assertRaises(ValueError): driver.run(Path(temporary) / 'outside')
            loader.assert_not_called()

    def test_import_does_not_initialize_neural_frameworks(self):
        code = "import sys; sys.path.insert(0,'scripts'); import evaluate_pi_prediction_v4; assert 'torch' not in sys.modules and 'torchvision' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
