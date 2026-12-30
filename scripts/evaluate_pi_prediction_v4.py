"""Evaluate the registered development procedure and seal pre-cost forecasts.

No acquisition, checkpoint load, CNN inference, telemetry, feature search or
prospective label reads. Existing raw records and frozen V3 are never edited.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform

import numpy as np
import yaml

from energy_benchmark.benchmark import static_prediction_v4 as model
from energy_benchmark.benchmark.saved_results import describe
import analyze_pi_v4_development as saved
import prepare_pi_v4_design as design
import evaluate_pi_prediction_v3 as historical

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('docs/analysis/pi5-v4-development-20261014')
STATIC = Path('docs/analysis/pi5-v4-static-features-20261013/audit.json')
OLD_LOCK = Path('docs/analysis/pi5-final-predictor-lock-20261012/lock.json')
OUTPUT = Path('docs/analysis/pi5-prediction-v4-20261014')
require, same = model.require, saved.same


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_rows(rows: list[dict], config: dict, static: dict) -> None:
    development = config['existing_models'] + [r for r in config['new_models'] if r['role'] == 'development']
    groups = {r['model']: r['family_group'] for r in development}
    expected = {(name, batch) for name in groups for batch in (1, 2, 4)}
    require(len(rows) == 51 and len({r['condition_id'] for r in rows}) == 51 and
        {(r['model'], r['batch_size']) for r in rows} == expected, 'Expected exactly 51 registered development rows')
    features = {r['condition_id']: r for r in static['features'] if r['prediction_role'] == 'development'}
    run_ids = []
    for row in rows:
        require(row['prediction_role'] == 'development' and row['family_group'] == groups[row['model']] and
            type(row['batch_size']) is int and row['condition_id'] == f"{row['model']}:batch={row['batch_size']}", 'Development group/role identity changed')
        feature = features[row['condition_id']]
        same(row['checkpoint_sha256'], feature['checkpoint_sha256'], 'fixed feature checkpoint')
        same({k: row[k] for k in static['feature_names']}, {k: feature[k] for k in static['feature_names']}, 'registered static values')
        require(row['repeat_count'] == 3 and len(row['run_ids']) == 3, 'Missing retained repeats')
        require(row['source_campaign_context_only'] in ('original8', 'prior_v3_validation3', 'new_v4_development6'), 'Bridge/test labels prohibited')
        run_ids.extend(row['run_ids'])
        for target in model.TARGETS:
            summary = describe(row[target + '_repeat_values'])
            same([row[target], row[target + '_sample_sd'], row[target + '_cv_percent']],
                [summary['mean'], summary['sample_stddev'], summary['cv_percent']], 'unchanged target means/variation')
    require(len(set(run_ids)) == 153, 'Duplicate development run IDs')


def validate_folds(rows: list[dict], plan: dict) -> None:
    actual = model.split_manifest(rows)
    expected = [{k: f[k] for k in ('held_out_family', 'training_condition_ids', 'held_out_condition_ids')}
        for f in plan['development_outer_folds']]
    same(actual, expected, 'registered outer folds')
    for fold, registered in zip(actual, plan['development_outer_folds'], strict=True):
        train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
        same(model.split_manifest(train), [{k: f[k] for k in ('held_out_family', 'training_condition_ids', 'held_out_condition_ids')}
            for f in registered['inner_folds']], 'registered nested folds')
    same(actual, [{k: f[k] for k in ('held_out_family', 'training_condition_ids', 'held_out_condition_ids')}
        for f in plan['final_selection_folds']], 'registered final selection folds')


def load_inputs(root: Path) -> tuple[list[dict], dict, dict, saved.Sources]:
    root = root.resolve()
    initial = json.loads((root / DATA / 'analysis.json').read_text())
    store = saved.Sources(root, initial['source_hashes'])
    saved.stage.bridge.verify_hashes(root, store.hashes)
    proof = store.read(root / DATA / 'verification.json')
    require(proof['status'] == 'verified', 'Development audit is not verified')
    for name, sha in proof['output_hashes'].items(): store.read(root / name, expected=sha, decode=False)
    analysis = store.read(root / DATA / 'analysis.json')
    require(analysis['status'] == 'verified_development_dataset_ready' and analysis['fitting_performed'] is False
        and analysis['prospective_cost_labels_loaded'] is False and analysis['local_physical_validation'] is False, 'Invalid saved development boundary')
    config = yaml.safe_load((root / design.CONFIG).read_text())
    design.validate_design(config)
    same(config['evaluation']['candidates'], [{'name': name, 'target_scale': mode, 'features': list(features)}
        for name, (mode, features) in model.CANDIDATES.items()], 'implementation candidate ceiling')
    same(config['evaluation']['alpha_grid'], list(model.ALPHAS), 'implementation alpha grid')
    static = store.read(root / STATIC)
    rows = analysis['development_rows']
    validate_rows(rows, config, static)
    plan = store.read(root / design.OUTPUT)
    validate_folds(rows, plan)
    for file in ('scripts/evaluate_pi_prediction_v4.py', 'scripts/plot_pi_prediction_v4.py',
        'src/energy_benchmark/benchmark/static_prediction_v4.py', 'tests/test_pi_prediction_v4.py'):
        store.read(root / file, decode=False)
    return rows, analysis, static, store


def prospective_features(static: dict) -> list[dict]:
    rows = [r for r in static['features'] if r['prediction_role'] == 'prospective_test']
    expected = {(name, batch) for name in ('alexnet', 'vgg11_bn', 'googlenet') for batch in (1, 2, 4)}
    require(len(rows) == 9 and len({r['condition_id'] for r in rows}) == 9 and
        {(r['model'], r['batch_size']) for r in rows} == expected, 'Invalid prospective static coverage')
    require(all(r['status'] == 'verified' and all(model.finite(r[k]) for k in static['feature_names']) for r in rows), 'Invalid prospective descriptors')
    require(all(not any(k in r for k in model.TARGETS) for r in rows), 'Prospective cost labels are forbidden')
    return rows


def forecasts(final: dict, static: dict, old: dict) -> list[dict]:
    require(old['status'] == 'locked' and old['method'] == 'compute_tensor_original', 'Frozen V3 lock invalid')
    records = {r['model']: r for r in static['models']}
    result = []
    for row in prospective_features(static):
        raw = {**records[row['model']], 'batch_size': row['batch_size']}
        for target in model.TARGETS:
            trained = final['targets'][target]
            old_target = 'estimated_energy_per_image_j' if target == model.TARGETS[0] else target
            old_fit = old['targets'][old_target]['fit']
            old_ranges = {k: {'value': raw[k], 'training_range': bounds} for k, bounds in old['feature_ranges'].items()
                if not bounds[0] <= raw[k] <= bounds[1]}
            predictions = [
                ('v4_joint_selection', model.predict(trained['fit'], row), model.outside_ranges(trained['fit'], row)),
                ('expanded_v3_reference', model.predict(trained['expanded_v3_reference'], row), model.outside_ranges(trained['expanded_v3_reference'], row)),
                ('training_median', trained['training_target_median'], {}),
                ('frozen_old_data_v3', historical.predict(old_fit, raw), old_ranges)]
            for method, predicted, outside in predictions:
                require(model.finite(predicted), 'Nonfinite prospective forecast')
                result.append({'condition_id': row['condition_id'], 'model': row['model'], 'family_group': row['family_group'],
                    'batch_size': row['batch_size'], 'checkpoint_sha256': row['checkpoint_sha256'], 'target': target, 'method': method,
                    'predicted': predicted, 'actual': None, 'nonpositive_prediction': predicted <= 0,
                    'unit': 'conditional software-estimated J/image' if target == model.TARGETS[0] else 'pipeline wall ms/image',
                    'outside_training_range': outside})
    return result


def write_json(path: Path, value: dict) -> None:
    with path.open('x') as stream: stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)


def report_text(evaluation: dict, final: dict, forecast: dict) -> str:
    text = ('# Registered V4 development evaluation and prospective forecast lock\n\n'
        'Seventeen fixed architectures, 51 condition means from 153 retained runs; six conservative family groups. '
        'Nested selection holds out complete families; all batches of each architecture remain together. '
        'Inner MAE weights families equally in original target units. Only alpha 0.1/1/10/100 and the registered candidates are used. '
        'Exact ties select fewer features, then larger alpha. No feature search, prospective cost labels, CNN execution or system changes.\n\n'
        'Energy is conditional PowerJoular nominal-write-time software-estimated J/image, without local physical validation. '
        'Time is measured pipeline wall ms/image, not forward latency. Both are evaluated separately.\n\n'
        '## Family-held-out development results\n\n'
        '| Target | Method | MAE | RMSE | MAPE (%) | Pooled R² | Equal-family MAE | Nonpositive forecasts |\n'
        '|---|---|---:|---:|---:|---:|---:|---:|\n')
    for row in evaluation['metrics']:
        if row['scope'] == 'pooled':
            r2 = 'unavailable' if row['r2'] is None else f"{row['r2']:.4f}"
            text += f"| {row['target']} | {row['method']} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['mape_percent']:.2f} | {r2} | {row['equal_family_mae']:.4f} | {row['nonpositive_prediction_count']} |\n"
    text += ('\nThe joint-selection row evaluates the registered selection procedure; individual candidate rows are descriptive comparisons, '
        'not a post-hoc outer-score winner. The expanded V3 reference uses the same 51 means and six groups as V4; it is not frozen V3. '
        'Historical V3 scores used different data/groups and are not a controlled improvement comparison. '
        'R² is secondary and negative scores are preserved. No clipping, log smearing or bias correction is applied.\n\n'
        '## Per-family joint selection\n\n| Target | Held-out group | Candidate | Alpha | MAE | R² |\n|---|---|---|---:|---:|---:|\n')
    for fit in evaluation['fits']:
        group, target = fit['held_out_family'], fit['target']
        score = next(r for r in evaluation['metrics'] if r['scope'] == 'family' and r['group'] == group
            and r['target'] == target and r['method'] == 'v4_joint_selection')
        choice = fit['joint_selection']
        text += f"| {target} | {group} | {choice['candidate']} | {choice['alpha']} | {score['mae']:.4f} | {score['r2']} |\n"
    inner_fits = [f['fit'] for outer in evaluation['fits'] for trial in outer['inner_trials'] for f in trial['inner_folds']]
    smallest = min(inner_fits, key=lambda f: f['diagnostics']['training_architecture_count'])['diagnostics']
    constant_grouped = sum('other_grouped_mac_fraction' in f['diagnostics']['constant_columns'] for f in inner_fits)
    text += (f"\nThe smallest nested training pool has {smallest['training_architecture_count']} architectures / "
        f"{smallest['training_condition_count']} rows / {smallest['training_group_count']} groups. "
        f"Other-grouped MAC fraction is constant in {constant_grouped} inner fits. Every fit saves training IDs, scaler, "
        'constant columns, SVD design rank/tolerance, ranges and validation extrapolations. With residual excluded, zero grouped-fraction '
        'coverage cannot learn the cost of unseen grouped convolutions. Coefficients are not causal or stable operation-energy assignments.\n\n'
        '## Descriptive batch selection\n\n')
    for target in model.TARGETS:
        rows = [r for r in evaluation['batch_selection'] if r['target'] == target and r['method'] == 'v4_joint_selection']
        text += f"- {target}: joint-selection predicted minimum matches the observed mean minimum in {sum(r['match'] for r in rows)}/{len(rows)} architectures.\n"
    text += ('\nExact ties use the smallest batch, explicitly flagged. These are descriptive comparisons across batch 1/2/4; repeat variation '
        'can overlap. No application-constrained optimality or architecture-specific batch interaction is claimed.\n\n'
        '## Final fit and untouched cost-test forecasts\n\n')
    for target, fitted in final['targets'].items():
        choice = fitted['joint_selection']
        text += f"- {target}: {choice['candidate']}, alpha={choice['alpha']}; final six-group selection MAE={choice['equal_family_mae']:.4f}.\n"
    text += ('\nFinal fits use all 51 development means after selection by six-group MAE; these fits are not additional held-out scores. '
        'The final per-target scaler, intercept, coefficients, training IDs/run IDs, source/code hashes and full selection trials are sealed. '
        'Nine AlexNet/VGG11-BN/GoogLeNet conditions have predictions for V4, the expanded V3 reference, training median and the unchanged old-data-only V3. '
        'All actual values remain null; prospective values never set training scales/ranges or selection.\n\n')
    for method in ('v4_joint_selection', 'expanded_v3_reference', 'training_median', 'frozen_old_data_v3'):
        rows = [r for r in forecast['predictions'] if r['method'] == method]
        text += f"- {method}: {len(rows)} target forecasts; {sum(bool(r['outside_training_range']) for r in rows)} with range warnings; {sum(r['nonpositive_prediction'] for r in rows)} nonpositive.\n"
    text += ('\nPredictions are not observations. AlexNet/VGG classifier storage and feature-range extrapolation remain stress conditions; '
        'a failed later run must be retained rather than replaced with a favorable model. Prospective collection still requires its separate '
        'registered operator-run 27-run stage. Evaluate once without refitting after labels arrive.\n\n'
        '## Qualification and reproducibility\n\n'
        'Mixed campaigns/date/kernel/family confounding and the earlier bridge drift remain. No bridge training rows, old-label replacement, '
        'correction, first-round exclusion, new operation experiment, architecture exclusion or same-window telemetry feature is introduced. '
        'The earlier V3 validation architectures are known V4 development examples. Fifty-one batch conditions are not 51 independent architectures. '
        'Positive exp forecasts do not imply unbiased arithmetic means. Boundary frequency/utilization are not interval averages. '
        'Physical calibration and total source timing uncertainty remain unknown; prediction accuracy against estimator labels does not validate physical energy. '
        'Frozen V3, original plots/negative findings and Word v10 are unchanged.\n\n'
        'Reproduce into a new directory (existing locks cannot be overwritten):\n\n'
        '```bash\n.venv/bin/python scripts/evaluate_pi_prediction_v4.py --output docs/analysis/pi5-prediction-v4-reproduction\n```\n'
        'The optional figure command is documented in scripts/README.md; it does not refit.\n')
    return text


def run(output: Path, *, root: Path = ROOT) -> dict:
    root, output = root.resolve(), output.resolve()
    require(not output.exists(), 'Preserve existing V4 outputs; choose a fresh directory')
    require(any(output.is_relative_to(root / p) for p in ('docs/analysis', 'artifacts/analysis')), 'Unsafe prediction output path')
    rows, analysis, static, store = load_inputs(root)
    require(not any((root / path).is_relative_to(output) for path in store.hashes), 'Output cannot contain registered inputs')
    output.mkdir(parents=True)
    registration = {'schema_version': '1.0', 'result_type': 'v4_fit_implementation_registration',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'registered_before_this_fit',
        'source_hashes': dict(sorted(store.hashes.items())), 'alpha_grid': list(model.ALPHAS),
        'candidates': {k: {'target_scale': v[0], 'features': list(v[1])} for k, v in model.CANDIDATES.items()},
        'groups': analysis['groups'], 'python_version': platform.python_version(), 'numpy_version': np.__version__,
        'selection_rule': 'original-unit equal-family inner MAE; exact ties fewer features then larger alpha',
        'fitting_performed': False, 'prospective_cost_labels_loaded': False,
        'qualification': 'Implements the already registered design; development costs are known, not a blind preregistration.'}
    write_json(output / 'implementation_registration.json', registration)
    evaluated = model.evaluate(rows)
    evaluation = {'schema_version': '4.0', 'result_type': 'pi_static_prediction_evaluation', 'status': 'completed',
        'architecture_count': 17, 'condition_count': 51, 'outer_fold_count': 6, 'prediction_count': len(evaluated['predictions']),
        'source_kind': 'model_estimate', 'local_physical_validation': False, 'timing_mode': 'nominal_write_time',
        'implementation_registration_sha256': digest(output / 'implementation_registration.json'),
        **{k: v for k, v in evaluated.items() if k != 'predictions'}}
    write_csv(output / 'out_of_fold_predictions.csv', evaluated['predictions'])
    write_csv(output / 'metrics.csv', evaluated['metrics'])
    write_csv(output / 'batch_selection.csv', evaluated['batch_selection'])
    evaluation['output_hashes'] = {name: digest(output / name) for name in ('out_of_fold_predictions.csv', 'metrics.csv', 'batch_selection.csv')}
    write_json(output / 'evaluation.json', evaluation)
    trained = model.final_fit(rows)
    final = {'schema_version': '4.0', 'result_type': 'pi_v4_final_static_predictor', 'status': 'locked',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'evaluation_sha256': digest(output / 'evaluation.json'),
        'source_hashes': dict(sorted(store.hashes.items())), 'training_run_ids': [i for r in rows for i in r['run_ids']],
        'local_physical_validation': False, 'prospective_cost_labels_loaded': False,
        'log_backtransform': 'exp only, no clipping or smearing correction', **trained}
    write_json(output / 'final_model.json', final)  # Lock model before producing prospective forecasts.
    final_hash = digest(output / 'final_model.json')
    old = store.read(root / OLD_LOCK)
    predictions = forecasts(final, static, old)
    require(digest(output / 'final_model.json') == final_hash, 'Final model changed during forecasts')
    forecast = {'schema_version': '4.0', 'result_type': 'prospective_v4_architecture_predictions',
        'status': 'sealed_before_prospective_cost_collection', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'final_model_sha256': final_hash, 'frozen_v3_lock_sha256': digest(root / OLD_LOCK),
        'static_audit_sha256': digest(root / STATIC), 'source_hashes': dict(sorted(store.hashes.items())),
        'predictions': predictions, 'actual_cost_labels_loaded': False, 'numeric_cnn_inference_performed': False,
        'local_physical_validation': False, 'cost_collection_enabled': False}
    write_csv(output / 'prospective_predictions.csv', predictions)
    forecast['predictions_csv_sha256'] = digest(output / 'prospective_predictions.csv')
    write_json(output / 'prospective_predictions.json', forecast)
    with (output / 'REPORT.md').open('x') as stream: stream.write(report_text(evaluation, final, forecast))
    saved.stage.bridge.verify_hashes(root, store.hashes)
    seal = {'schema_version': '4.0', 'result_type': 'pi_v4_prediction_seal', 'status': 'locked_before_cost_tests',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'source_hashes': dict(sorted(store.hashes.items())),
        'files': {str(p.relative_to(root)): digest(p) for p in sorted(output.iterdir())},
        'protected_v3_sources_verified': analysis['protected_v3_sources_verified'],
        'local_physical_validation': False, 'prospective_cost_collection_performed': False}
    write_json(output / 'seal.json', seal)
    return {'status': seal['status'], 'output': str(output), 'selected': {
        t: {k: final['targets'][t]['joint_selection'][k] for k in ('candidate', 'alpha')} for t in model.TARGETS},
        'pooled_metrics': [r for r in evaluation['metrics'] if r['scope'] == 'pooled'], 'prospective_forecasts': len(predictions)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args(argv)
    try:
        value = run(args.output)
    except (OSError, ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        parser.exit(1, f'V4 modelling stopped: {error}\n')
    print(json.dumps(value, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
