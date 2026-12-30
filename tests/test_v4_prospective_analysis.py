"""Saved-record and prospective score fixtures only, no hardware or fitting."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import subprocess
import statistics
import sys
import tempfile
import unittest
from unittest.mock import patch

from energy_benchmark.benchmark.frozen_validation import compare, metrics, scores, batch_selection, TARGETS, METHODS
from energy_benchmark.benchmark.saved_results import condition_means

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import analyze_pi_v4_prospective as audit
from test_pi_v4_prospective import fixture_plan, fixture_record, prediction_fixture
from test_pi_v4_bridge_analysis import environment_fixture
from test_v4_development_analysis import runs_fixture


def comparison_fixture():
    forecasts = prediction_fixture()[2]['predictions']
    runs = runs_fixture(audit.stage.MODELS)
    conditions = condition_means(runs, audit.stage.MODELS)
    return conditions, forecasts


class FrozenScoreTests(unittest.TestCase):
    def test_all_72_original_forecasts_preserved_and_negative_references_scored(self):
        conditions, forecast = comparison_fixture(); before = copy.deepcopy(forecast)
        compared = compare(conditions, forecast)
        self.assertEqual(forecast, before)
        self.assertEqual(len(compared), 72)
        self.assertTrue(all(r['predicted'] == -1 for r in compared if r['method'] == 'expanded_v3_reference'))
        self.assertEqual(compared[0]['repeat_values'], conditions[0][TARGETS[0]]['values'])
        self.assertAlmostEqual(compared[0]['residual_predicted_minus_actual'], .8)

    def test_forecast_join_rejects_actual_identity_duplicates_and_nan(self):
        for change in ('actual', 'checkpoint', 'duplicate', 'missing', 'nan', 'bool', 'family'):
            conditions, forecast = comparison_fixture()
            if change == 'actual': forecast[0]['actual'] = 1.
            elif change == 'checkpoint': forecast[0]['checkpoint_sha256'] = 'wrong'
            elif change == 'duplicate': forecast[1] = copy.deepcopy(forecast[0])
            elif change == 'missing': forecast.pop()
            elif change == 'nan': forecast[0]['predicted'] = float('nan')
            elif change == 'bool': forecast[0]['predicted'] = True
            else: forecast[0]['family_group'] = 'different'
            with self.subTest(change=change), self.assertRaises(ValueError): compare(conditions, forecast)

    def test_score_formulas_and_negative_r2(self):
        value = scores([{'actual': 1., 'predicted': -1.}, {'actual': 2., 'predicted': -2.}])
        self.assertEqual(value['mae'], 3.)
        self.assertAlmostEqual(value['rmse'], 10 ** .5)
        self.assertEqual(value['mape_percent'], 200.)
        self.assertEqual(value['r2'], -39.)
        self.assertEqual(value['mean_signed_error'], -3.)
        self.assertEqual(value['nonpositive_prediction_count'], 2)

    def test_zero_variance_r2_unavailable_without_dropping_rows(self):
        value = scores([{'actual': 1., 'predicted': 2.}, {'actual': 1., 'predicted': 3.}])
        self.assertIsNone(value['r2']); self.assertEqual(value['r2_unavailable_reason'], 'Constant target')
        self.assertEqual(value['n'], 2)

    def test_invalid_score_values_fail(self):
        for actual, predicted in ((0., 1.), (True, 1.), (1., float('inf')), (1., True)):
            with self.subTest(actual=actual, predicted=predicted), self.assertRaises(ValueError): scores([{'actual': actual, 'predicted': predicted}])

    def test_metrics_cover_each_method_target_family_model_batch(self):
        result = metrics(compare(*comparison_fixture()))
        self.assertEqual(len(result), 80)
        pooled = [r for r in result if r['scope'] == 'pooled']
        self.assertEqual(len(pooled), 8)
        for row in pooled:
            family = [r['mae'] for r in result if r['scope'] == 'family' and r['target'] == row['target'] and r['method'] == row['method']]
            self.assertEqual(row['equal_family_mae'], statistics.mean(family))
            self.assertEqual(row['n'], 9)

    def test_descriptive_minimum_batch_ties_explicit_and_no_clipping(self):
        rows = compare(*comparison_fixture()); result = batch_selection(rows)
        self.assertEqual(len(result), 24)
        self.assertTrue(all(r['predicted_exact_tie'] and r['predicted_minimum_batch'] == 1 for r in result))
        self.assertTrue(all(r['observed_exact_tie'] for r in result))


class SavedProspectiveAuditTests(unittest.TestCase):
    def test_exact_complete_campaign_and_reduced_or_mutated_campaign_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); plan = fixture_plan(root); record = fixture_record(root, plan)
            summary = {'schema_version': '1.0', 'result_type': 'nominal_energy_campaign', 'status': 'completed', 'reason': None,
                'completed_run_count': 27, 'aborted_run_count': 0, 'unavailable_estimate_count': 0, 'not_run_count': 0,
                'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time', 'timing_uncertainty_s': None,
                'local_physical_validation': False, 'config': plan['config'], 'schedule': plan['schedule'],
                'attempts': [{**r, 'status': 'completed'} for r in plan['schedule']]}
            audit.validate_campaign(summary, plan, record)
            for change in ('missing', 'order', 'unavailable', 'boolean', 'physical'):
                changed = copy.deepcopy(summary)
                if change == 'missing': changed['attempts'].pop()
                elif change == 'order': changed['attempts'].reverse()
                elif change == 'unavailable': changed['unavailable_estimate_count'] = 1
                elif change == 'boolean': changed['not_run_count'] = False
                else: changed['local_physical_validation'] = True
                with self.subTest(change=change), self.assertRaises(ValueError): audit.validate_campaign(changed, plan, record)

    def test_claim_and_receipt_bind_only_one_exact_campaign(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root)); stage = audit.stage
            checksum = stage.claim_launch(root, record); claim = stage.bridge.read_json(root / stage.CLAIM)
            summary = {'status': 'completed', 'reason': None, 'completed_run_count': 27, 'aborted_run_count': 0, 'unavailable_estimate_count': 0, 'not_run_count': 0}
            path = root / 'result/summary.json'
            receipt = {**summary, 'summary_file': str(path), 'csv_file': str(path.with_suffix('.csv')),
                'launch_claim_sha256': checksum, 'registration_sha256': claim['registration_sha256']}
            audit.validate_claim(claim, receipt, summary, path, record, claim['registration_sha256'], checksum)
            for change in ('claim', 'summary', 'ack'):
                invalid, invalid_claim = copy.deepcopy(receipt), copy.deepcopy(claim)
                if change == 'claim': invalid['launch_claim_sha256'] = 'wrong'
                elif change == 'summary': invalid['summary_file'] = '/other/summary.json'
                else: invalid_claim['applications_closed_operator_acknowledgement'] = False
                with self.subTest(change=change), self.assertRaises(ValueError): audit.validate_claim(invalid_claim, invalid, summary, path, record, claim['registration_sha256'], checksum)

    def test_sidecar_requires_saved_environment_and_prediction_before_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root))
            value = {'schema_version': '1.0', 'result_type': 'v4_prospective_pre_worker_environment', 'status': 'verified_before_worker',
                'registration_sha256': 'registration-fixture', 'launch_claim_sha256': 'claim-fixture',
                'outside_measured_interval': True, 'applications_closed_operator_acknowledgement': True,
                'application_process_state_verified': False, 'reason': None,
                **{k: record[k] for k in ('prediction_seal_sha256', 'final_model_sha256', 'prospective_predictions_sha256', 'manual_context_sha256', 'owner_reported_hardware_context', 'observer_preflight')},
                'current_environment': record['environment'], 'environment_comparison': audit.compare_environments(record['environment'], record['environment'])}
            audit.validate_sidecar(value, record, 'registration-fixture', 'claim-fixture')
            for field, changed in (('outside_measured_interval', False), ('prospective_predictions_sha256', 'wrong'), ('application_process_state_verified', True)):
                invalid = {**value, field: changed}
                with self.subTest(field=field), self.assertRaises(ValueError): audit.validate_sidecar(invalid, record, 'registration-fixture', 'claim-fixture')
            invalid = copy.deepcopy(value); invalid['current_environment']['signature']['system']['kernel'] = 'changed'
            with self.assertRaises(ValueError): audit.validate_sidecar(invalid, record, 'registration-fixture', 'claim-fixture')

    def test_output_reproducibility_and_existing_bytes_preserved(self):
        conditions, forecast = comparison_fixture(); compared = compare(conditions, forecast)
        value = {'source_hashes': {}, 'runs': [{'fixture': [None]}], 'compared_predictions': compared,
            'metrics': metrics(compared), 'batch_selection': batch_selection(compared)}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root / 'docs/analysis/test'
            with patch.object(audit, 'report_text', return_value='Fixture\n'):
                audit.write_outputs(value, output, root=root)
                before = {p.name: p.read_bytes() for p in output.iterdir()}
                audit.write_outputs(value, output, root=root)
                self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})
                (output / 'comparisons.csv').write_text('preserve')
                with self.assertRaisesRegex(ValueError, 'Existing evaluation differs'): audit.write_outputs(value, output, root=root)
                self.assertEqual((output / 'comparisons.csv').read_text(), 'preserve')

    def test_outputs_cannot_overwrite_raw_or_input_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for output, hashes in ((root / 'artifacts/results', {}), (root / 'docs/analysis/source', {'docs/analysis/source/source.json': 'a' * 64})):
                with self.subTest(output=output), self.assertRaises(ValueError): audit.write_outputs({'source_hashes': hashes}, output, root=root)

    def test_import_avoids_frameworks_and_prediction_fitters(self):
        code = "import sys;sys.path.insert(0,'scripts');import analyze_pi_v4_prospective;assert not {'torch','torchvision','numpy','evaluate_pi_prediction_v4'} & set(sys.modules)"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
