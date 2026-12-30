"""Audit saved development costs and freeze 51 labelled static rows; no fitting.

No models, image decoding, live sensors/observers, new acquisition, correction,
scalers, regressions or prospective cost labels. Sealed earlier sources remain.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Callable

import yaml

from energy_benchmark.benchmark.energy_campaign import aggregate
from energy_benchmark.benchmark.environment import assert_environment_unchanged, compare_environments
from energy_benchmark.benchmark.saved_results import condition_means, inference_statistics, TARGETS
from energy_benchmark.measurement.estimation import EstimationPolicy
from energy_benchmark.measurement.powerjoular_adapter import adapt_estimate, TimingQualification

import analyze_pi_v4_bridge as shared
import run_pi_v4_development as stage

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = Path('artifacts/results/v4-development-cost-v1/20261014T091659634154_energy_campaign_1204a8c6866d4082baa2d1a5c687b852/summary.json')
OUTPUT = Path('docs/analysis/pi5-v4-development-20261014')
ORIGINAL = Path('artifacts/results/20261005T102251487029_energy_campaign_120245bc621b4ec9967678aa1114ffd9/summary.json')
UNSEEN = Path('docs/analysis/pi5-unseen-validation-20261012/evaluation.json')
same, require = shared.same, stage.bridge.require


class Sources:
    def __init__(self, root: Path, pinned: dict[str, str]):
        self.root, self.hashes = root.resolve(), dict(pinned)

    def read(self, value: Path | str, *, expected: str | None = None, inside: Path | None = None, decode: bool = True):
        path = Path(value).resolve(strict=True)
        require(path.is_relative_to(self.root) and (inside is None or path.is_relative_to(inside.resolve())),
                'Unsafe saved source path: ' + str(path))
        data = path.read_bytes()
        checksum = hashlib.sha256(data).hexdigest()
        key = str(path.relative_to(self.root))
        require(expected is None or checksum == expected, 'Raw artifact changed: ' + key)
        require(key not in self.hashes or self.hashes[key] == checksum, 'Pinned source changed: ' + key)
        self.hashes[key] = checksum
        def invalid(token):
            raise ValueError('Nonfinite saved JSON: ' + token)
        return json.loads(data, parse_constant=invalid) if decode else checksum


def validate_campaign(summary: dict, plan: dict, registration: dict) -> None:
    same(plan, registration['campaign_plan'], 'registered 54-run plan')
    same(summary['config'], plan['config'], 'development config')
    same(summary['schedule'], plan['schedule'], 'development sequence')
    same({k: summary[k] for k in ('schema_version', 'result_type', 'status', 'completed_run_count',
        'aborted_run_count', 'unavailable_estimate_count', 'not_run_count', 'reason', 'source_kind',
        'timing_mode', 'timing_uncertainty_s', 'local_physical_validation')}, {
        'schema_version': '1.0', 'result_type': 'nominal_energy_campaign', 'status': 'completed',
        'completed_run_count': 54, 'aborted_run_count': 0, 'unavailable_estimate_count': 0, 'not_run_count': 0,
        'reason': None, 'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time',
        'timing_uncertainty_s': None, 'local_physical_validation': False}, 'complete conditional campaign')
    require(len(summary['attempts']) == 54, 'Missing development attempts')
    for row, expected in zip(summary['attempts'], plan['schedule'], strict=True):
        same({key: row[key] for key in expected}, expected, 'attempt order')
        require(row['status'] == 'completed', 'Incomplete development attempt')


def validate_sidecar(value: dict, registration: dict, registration_hash: str) -> None:
    same({k: value[k] for k in ('schema_version', 'result_type', 'status', 'registration_sha256',
        'acquisition_decision_sha256', 'outside_measured_interval', 'applications_closed_operator_acknowledgement',
        'application_process_state_verified', 'manual_context_sha256', 'reason')}, {
        'schema_version': '1.0', 'result_type': 'v4_development_pre_worker_environment',
        'status': 'verified_before_worker', 'registration_sha256': registration_hash,
        'acquisition_decision_sha256': registration['acquisition_decision_sha256'], 'outside_measured_interval': True,
        'applications_closed_operator_acknowledgement': True, 'application_process_state_verified': False,
        'manual_context_sha256': registration['manual_context_sha256'], 'reason': None}, 'pre-worker provenance')
    assert_environment_unchanged(registration['environment'], value['current_environment'])
    same(value['environment_comparison'], compare_environments(registration['environment'], value['current_environment']), 'recorded signature comparison')
    same(value['owner_reported_hardware_context'], registration['owner_reported_hardware_context'], 'owner-reported context')
    same(value['observer_preflight'], registration['observer_preflight'], 'read-only preflight')


def validate_inference(value: dict, entry: dict, static: dict, environment: dict,
                       binding: dict, panel: list[str], window: dict, label: str) -> None:
    meta, data = value['runtime_metadata'], value['dataset']
    batch = entry['batch_size']
    same({k: meta[k] for k in ('model_name', 'checkpoint_sha256', 'parameter_count', 'device', 'device_name',
        'dtype', 'autocast', 'torch_num_threads')}, {'model_name': entry['model'],
        'checkpoint_sha256': static['checkpoint_sha256'], 'parameter_count': static['parameter_count'],
        'device': 'cpu', 'device_name': 'cpu', 'dtype': 'float32', 'autocast': False, 'torch_num_threads': 4}, 'model/runtime identity')
    same({k: meta['system'][k] for k in environment['system']}, environment['system'], 'recorded system')
    same({k: meta[k] for k in ('torch_version', 'torchvision_version', 'pillow_version')}, {
        'torch_version': environment['dependencies']['torch'], 'torchvision_version': environment['dependencies']['torchvision'],
        'pillow_version': environment['dependencies']['Pillow']}, 'recorded dependencies')
    same(meta['config'], {'batch_size': batch, 'warmup': 40 // batch, 'iterations': 300 // batch,
        'threads': 4, 'device': 'cpu', 'environment_label': label}, 'actual warm-up/workload')
    same(meta['input_shape_requested'], [batch, 3, 224, 224], 'actual input shape')
    same(value['preprocessing'], {'resize': [224, 224], 'interpolation': 'bilinear', 'antialias': True, 'crop': None,
        'mean': [.485, .456, .406], 'std': [.229, .224, .225], 'input': 'PIL RGB -> float32 CHW / 255'}, 'preprocessing')
    same({k: data[k] for k in ('manifest_sha256', 'assignment_sha256', 'split_sha256')},
         {k: binding[k] for k in ('manifest_sha256', 'assignment_sha256', 'split_sha256')}, 'bound split')
    same(data['panel_sample_ids'], panel, 'saved panel')
    same({k: data[k] for k in ('test_images', 'panel_images', 'unique_measured_images', 'completed_panel_cycles')},
         {'test_images': 4050, 'panel_images': 100, 'unique_measured_images': 100, 'completed_panel_cycles': 3}, 'panel coverage')
    same([i for row in value['batches'] for i in row['sample_ids']], panel * 3, 'actual image order')
    same([row['iteration'] for row in value['batches']], list(range(1, 300 // batch + 1)), 'actual forward-call order')
    same(value['statistics'], inference_statistics(value['batches'], window, batch), 'reconstructed statistics')


def audit_campaign(summary_path: Path, root: Path, registered: dict, store: Sources, static: dict,
                   *, adapter: Callable = adapt_estimate) -> list[dict]:
    base = registered['campaign_plan']['base_plan']
    summary_path = summary_path.resolve(strict=True)
    require(summary_path.is_relative_to(Path(base['paths']['output_directory'])), 'Result is outside development root')
    summary, plan = store.read(summary_path), store.read(summary_path.parent / 'plan.json')
    validate_campaign(summary, plan, registered)
    store.read(summary_path.with_suffix('.csv'), decode=False)
    shared.validate_campaign_csv(summary_path.with_suffix('.csv'), summary['attempts'])
    registration_hash = store.read(root / stage.REGISTRATION, decode=False)
    binding, manifest = store.read(base['paths']['binding']), store.read(base['paths']['manifest'])
    same(store.read(base['paths']['manifest'], decode=False), binding['manifest_sha256'], 'manifest linkage')
    panel = [r['sample_id'] for r in sorted((r for r in manifest['samples'] if r['split'] == 'test'), key=lambda r: r['split_position'])[:100]]
    runs, paths = [], set()
    for entry, attempt in zip(plan['schedule'], summary['attempts'], strict=True):
        job_folder = summary_path.parent / f"attempt_{entry['sequence_index']:03d}"
        stage.validate_job(job_folder / 'job.json', registered)
        job = store.read(job_folder / 'job.json')
        sidecar = store.read(job_folder / 'development_environment.json')
        validate_sidecar(sidecar, registered, registration_hash)
        outcome = store.read(job_folder / 'outcome.json')
        same({k: attempt[k] for k in outcome}, outcome, 'worker outcome')
        detail_path = Path(attempt['summary_file']).resolve(strict=True)
        require(detail_path not in paths, 'Duplicate result path')
        paths.add(detail_path)
        detail = store.read(detail_path, inside=job_folder)
        folder = detail_path.parent
        same(store.read(folder / 'plan.json'), job['plan'], 'saved run plan')
        same(detail['config'], job['plan']['config'], 'run protocol')
        require(set(detail['files']) == set(detail['file_hashes']) ==
            {'inference_json', 'inference_csv', 'observer_json', 'estimate_json', 'estimate_csv'}, 'Raw file coverage differs')
        raw = {name: store.read(path, expected=detail['file_hashes'][name], inside=folder, decode=name.endswith('_json'))
               for name, path in detail['files'].items()}
        inference, estimate, observer = (raw[k] for k in ('inference_json', 'estimate_json', 'observer_json'))
        window = store.read(folder / 'window.json')
        for file in observer['raw_files'].values():
            store.read(file['path'], expected=file['sha256'], inside=folder, decode=False)
        for name in ('worker.stdout.log', 'worker.stderr.log'): store.read(job_folder / name, decode=False)
        require(all(r['run_id'] == attempt['run_id'] for r in (detail, inference, estimate, observer, window)), 'Run identities differ')
        require(all(r['status'] == 'completed' for r in (detail, inference, observer, window)), 'Raw run incomplete')
        for r in (detail, attempt):
            same({k: r[k] for k in ('source_kind', 'timing_mode', 'timing_uncertainty_s', 'local_physical_validation', 'estimation_status')},
                 {'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time', 'timing_uncertainty_s': None,
                  'local_physical_validation': False, 'estimation_status': 'estimated_under_assumptions'}, 'conditional estimate qualification')
        same(detail['metrics'], attempt['metrics'], 'summary energy values')
        same(estimate['metrics'], detail['metrics'], 'saved estimate values')
        same(detail['statistics'], attempt['statistics'], 'summary statistics')
        same(inference['statistics'], detail['statistics'], 'saved inference statistics')
        same(detail['preflight'], registered['observer_preflight'], 'worker preflight')
        require(observer['local_physical_validation'] is False and observer['calibration_scope'] == 'unknown', 'Observer physical boundary differs')
        validate_inference(inference, entry, static[entry['model']], registered['environment']['signature'], binding, panel, window, stage.PROTOCOL)
        thermal = shared.validate_thermal(detail, inference, entry['sequence_index'])
        same(thermal['boundary_governors'], [registered['environment']['signature']['cpu_governors']['cpu0']] * 4, 'observed governors')
        require(datetime.fromisoformat(sidecar['checked_at_utc']) < datetime.fromisoformat(inference['started_at_utc']), 'Worker check is not outside/before inference')
        c = detail['config']
        source = {'run_id': attempt['run_id'], 'status': 'completed', 'version': base['lock']['version'],
            'binary_sha256': base['lock']['binary_sha256'], 'raw_csv_sha256': observer['raw_files']['raw.csv']['sha256'],
            'model_id': base['lock']['model_id'], 'timezone': 'UTC'}
        same(estimate, adapter(Path(observer['raw_files']['raw.csv']['path']), run=window, observer=source,
            policy=EstimationPolicy(c['max_sample_gap_s'], c['allow_approximate_alignment'], c['timing_mode']),
            timing=TimingQualification(None, None), max_clock_disagreement_s=c['max_clock_disagreement_s']), 'raw CSV/window estimate reconstruction')
        stats, meta = inference['statistics'], inference['runtime_metadata']
        runs.append({**entry, 'run_id': attempt['run_id'], 'summary_file': str(detail_path),
            'source_campaign': 'new_v4_development6', 'source_summary': str(summary_path),
            'checkpoint_sha256': meta['checkpoint_sha256'], 'parameter_count': meta['parameter_count'],
            'measured_images': stats['measured_images'], 'wall_clock_measured_duration_s': stats['wall_clock_measured_duration_s'],
            'estimated_energy_per_image_j': estimate['metrics']['estimated_energy_per_image_j'],
            'kernel': meta['system']['kernel'], 'overhead_percentage': stats['overhead_percentage'], **thermal})
    same(summary['conditions'], aggregate(summary['attempts']), 'published repeat aggregates')
    condition_means(runs, stage.MODELS)  # strict completeness/identity/finite-value check
    return runs


def retained_runs(summary_path: Path, models: tuple[str, ...], label: str, store: Sources, static: dict) -> list[dict]:
    """Rejoin existing sealed labels; never replace historical means with bridge."""
    summary = store.read(summary_path)
    require(summary['status'] == 'completed' and len(summary['attempts']) == len(summary['schedule']) == 9 * len(models), 'Historical campaign incomplete')
    require(all(summary[k] == 0 for k in ('aborted_run_count', 'unavailable_estimate_count', 'not_run_count')), 'Historical failure/unavailable count')
    same(summary['completed_run_count'], 9 * len(models), 'historical completed count')
    runs = []
    for entry, attempt in zip(summary['schedule'], summary['attempts'], strict=True):
        same({k: attempt[k] for k in entry}, entry, 'historical schedule')
        require(entry['model'] in models and attempt['status'] == 'completed', 'Historical model/status differs')
        detail = store.read(attempt['summary_file'])
        inference = store.read(detail['files']['inference_json'], expected=detail['file_hashes']['inference_json'])
        estimate = store.read(detail['files']['estimate_json'], expected=detail['file_hashes']['estimate_json'])
        require(all(r['run_id'] == attempt['run_id'] for r in (detail, inference, estimate)), 'Historical run identity differs')
        require(detail['status'] == inference['status'] == 'completed' and estimate['status'] == 'estimated_under_assumptions', 'Historical source status differs')
        require(estimate['local_physical_validation'] is False and estimate['source_kind'] == 'model_estimate'
                and estimate['policy']['timing_mode'] == 'nominal_write_time', 'Historical estimate boundary differs')
        same(attempt['statistics'], detail['statistics'], 'retained statistics')
        same(inference['statistics'], detail['statistics'], 'historical raw statistics')
        same(attempt['metrics'], estimate['metrics'], 'retained energy')
        meta, stats, batch = inference['runtime_metadata'], inference['statistics'], entry['batch_size']
        same(meta['checkpoint_sha256'], static[entry['model']]['checkpoint_sha256'], 'retained fixed checkpoint')
        same(meta['parameter_count'], static[entry['model']]['parameter_count'], 'retained parameter count')
        require(meta['model_name'] == entry['model'] and meta['device'] == 'cpu' and meta['dtype'] == 'float32'
                and meta['autocast'] is False and meta['torch_num_threads'] == 4, 'Historical CPU protocol differs')
        same(meta['config'], {'batch_size': batch, 'warmup': 40 // batch, 'iterations': 300 // batch, 'threads': 4,
            'device': 'cpu', 'environment_label': summary['config']['environment_label']}, 'retained workload')
        same(stats['measured_images'], 300, 'retained denominator')
        runs.append({**entry, 'run_id': attempt['run_id'], 'summary_file': attempt['summary_file'],
            'source_campaign': label, 'source_summary': str(summary_path), 'checkpoint_sha256': meta['checkpoint_sha256'],
            'parameter_count': meta['parameter_count'], 'measured_images': stats['measured_images'],
            'wall_clock_measured_duration_s': stats['wall_clock_measured_duration_s'],
            'estimated_energy_per_image_j': estimate['metrics']['estimated_energy_per_image_j'], 'kernel': meta['system']['kernel']})
    condition_means(runs, models)
    return runs


def development_rows(runs: list[dict], features: list[dict], models: tuple[str, ...], feature_names: list[str]) -> list[dict]:
    conditions = condition_means(runs, models)
    development = [row for row in features if row['prediction_role'] == 'development']
    allowed = {row['condition_id']: row for row in development}
    require(len(development) == len(allowed) == 51 and set(allowed) == {r['condition_id'] for r in conditions}, 'Exactly 51 registered development feature/label rows are required')
    result = []
    for row in conditions:
        feature = allowed[row['condition_id']]
        require(feature['status'] == 'verified' and feature['checkpoint_sha256'] == row['checkpoint_sha256']
                and feature['model'] == row['model'] and type(feature['batch_size']) is int and feature['batch_size'] == row['batch_size'],
                'Feature/target identity differs')
        require(all(type(feature[name]) in (int, float) and math.isfinite(feature[name]) for name in feature_names), 'Missing/nonfinite registered feature')
        group = [r for r in runs if r['run_id'] in row['run_ids']]
        require(len({r['source_campaign'] for r in group}) == len({r['source_summary'] for r in group}) ==
                len({r['kernel'] for r in group}) == len({r['parameter_count'] for r in group}) == 1, 'Condition mixes campaigns/metadata')
        require(all(r['source_campaign'] in ('original8', 'prior_v3_validation3', 'new_v4_development6') for r in group), 'Bridge/test data cannot enter development')
        target = {'condition_id': row['condition_id'], 'model': row['model'], 'family_group': feature['family_group'],
            'prediction_role': 'development', 'batch_size': row['batch_size'], 'checkpoint_sha256': row['checkpoint_sha256'],
            'parameter_count_context_only': group[0]['parameter_count'], 'source_campaign_context_only': group[0]['source_campaign'],
            'source_summary': group[0]['source_summary'], 'kernel_context_only': group[0]['kernel'],
            'repeat_count': 3, 'run_ids': row['run_ids'], **{name: feature[name] for name in feature_names}}
        for name in TARGETS:
            target.update({name: row[name]['mean'], name + '_sample_sd': row[name]['sample_stddev'],
                name + '_cv_percent': row[name]['cv_percent'], name + '_repeat_values': row[name]['values']})
        result.append(target)
    return result


def bounds(values: list[float | None]) -> dict:
    require(all(v is None or type(v) in (int, float) and math.isfinite(v) for v in values), 'Malformed optional boundary observation')
    present = [v for v in values if v is not None]
    return {'min': min(present) if present else None, 'max': max(present) if present else None,
            'available_count': len(present), 'unavailable_count': len(values) - len(present)}


def analyze(summary_path: Path, *, root: Path = ROOT, checker: Callable = stage.check) -> dict:
    root = root.resolve()
    registered = checker(root, check_environment=False)
    store = Sources(root, registered['input_hashes'])
    proof = store.read(root / stage.OUTPUT / 'verification.json')
    same(store.read(root / stage.REGISTRATION, decode=False), proof['registration_sha256'], 'pre-execution registration seal')
    same(store.read(root / stage.DECISION, decode=False), registered['acquisition_decision_sha256'], 'acknowledged drift decision')
    static_audit = store.read(root / stage.bridge.STATIC_AUDIT)
    static = {row['model']: row for row in static_audit['models']}
    new_runs = audit_campaign(summary_path, root, registered, store, static)
    new_conditions = condition_means(new_runs, stage.MODELS)
    design = yaml.safe_load((root / stage.bridge.DESIGN).read_text())
    old_models = tuple(row['model'] for row in design['existing_models'])
    original_models, prior_models = old_models[:8], old_models[8:]
    original = retained_runs(root / ORIGINAL, original_models, 'original8', store, static)
    prior_analysis = store.read(root / UNSEEN)
    stage.bridge.verify_hashes(root, prior_analysis['source_hashes'])
    prior = retained_runs(Path(prior_analysis['source_summary']), prior_models, 'prior_v3_validation3', store, static)
    dataset = development_rows(original + prior + new_runs, static_audit['features'], old_models + stage.MODELS, static_audit['feature_names'])
    for path in (Path(__file__), root / 'src/energy_benchmark/benchmark/saved_results.py', root / 'tests/test_v4_development_analysis.py'):
        store.read(path, decode=False)
    stage.bridge.verify_hashes(root, store.hashes)
    return {'schema_version': '1.0', 'result_type': 'pi_v4_development_cost_analysis', 'status': 'verified_development_dataset_ready',
        'source_summary': str(summary_path.resolve()), 'registration_sha256': proof['registration_sha256'],
        'acquisition_decision': registered['acquisition_decision'], 'environment': registered['environment'],
        'counts': {'new_runs': 54, 'new_architectures': 6, 'new_condition_means': 18, 'historical_runs': 99,
            'development_runs': 153, 'development_architectures': 17, 'development_condition_means': 51},
        'new_runs': new_runs, 'new_conditions': new_conditions, 'development_rows': dataset,
        'feature_columns': static_audit['feature_names'], 'target_columns': list(TARGETS),
        'groups': {family: [r['condition_id'] for r in dataset if r['family_group'] == family]
                   for family in dict.fromkeys(r['family_group'] for r in dataset)},
        'boundary_temperature_c': {phase: bounds([r[f'temperature_{phase}_c'] for r in new_runs])
                                   for phase in shared.PHASES},
        'total_measured_wall_s': sum(r['wall_clock_measured_duration_s'] for r in new_runs),
        'total_actual_cooldown_s': sum(r['actual_cooldown_duration_s'] for r in new_runs),
        'source_hashes': dict(sorted(store.hashes.items())), 'protected_v3_sources_verified': len(registered['protected_v3_source_hashes']),
        'local_physical_validation': False, 'fitting_performed': False, 'new_collection_performed': False,
        'correction_performed': False, 'repeat_exclusion_performed': False, 'bridge_training_rows': False,
        'prospective_cost_labels_loaded': False, 'prospective_execution_enabled': False,
        'qualification': 'Exploratory mixed-campaign static development data. Date/kernel/family partly confounded; bridge differences retained. Conditional estimator labels, not physical energy ground truth.'}


def report_text(value: dict) -> str:
    text = ('# Completed V4 development acquisition and labelled dataset\n\n'
        'All 54 registered fresh-process runs passed saved-record auditing: exact schedule/jobs/checkpoint roles, panel order, CPU FP32/four-thread '
        'runtime, stable environment/decision sidecars, thermal admissions, raw file hashes and actual denominators. Forward/pipeline statistics '
        'were reconstructed from recorded batch timings; nominal estimates were reconstructed from retained raw CSV and clock windows using '
        'the existing adapter. No CNN, observer/sensor collection, new training or predictor fitting occurred during analysis.\n\n'
        '**Development data is ready: 17 architectures, 51 condition means from 153 retained architecture runs.** '
        'Twenty-seven bridge controls are excluded; three prospective cost-test architectures/9 conditions remain excluded. '
        'Repeats and batch rows are not independent architecture examples.\n\n'
        '| New model | Batch | Conditional estimated J/image mean | Energy sample SD | Energy CV (%) | Pipeline ms/image mean | Time sample SD | Time CV (%) |\n'
        '|---|---:|---:|---:|---:|---:|---:|---:|\n')
    for r in value['new_conditions']:
        e, t = (r[name] for name in TARGETS)
        text += f"| {r['model']} | {r['batch_size']} | {e['mean']:.6f} | {e['sample_stddev']:.6f} | {e['cv_percent']:.2f} | {t['mean']:.3f} | {t['sample_stddev']:.3f} | {t['cv_percent']:.2f} |\n"
    text += ('\nMeans weight all three repeats equally. Pipeline ms/image is calculated per run as `1000 * measured_wall_seconds / 300` before '
        'averaging; it is not inverse mean throughput or forward batch latency divided by batch. Sample SD/CV describe repeat variation, not confidence intervals. '
        'All values/run IDs remain in JSON/CSV, including the first round.\n\n## Variability and batch context\n\n')
    for name in TARGETS:
        maximum = max(value['new_conditions'], key=lambda r: r[name]['cv_percent'])
        text += f"- Largest new repeat CV for {name}: {maximum['condition_id']}, {maximum[name]['cv_percent']:.2f}%, raw values {maximum[name]['values']}.\n"
    text += '\n'
    for model in stage.MODELS:
        rows = [r for r in value['new_conditions'] if r['model'] == model]
        winners = [min(rows, key=lambda r: r[name]['mean'])['batch_size'] for name in TARGETS]
        text += f"- {model}: lowest observed conditional-energy mean at batch {winners[0]}; lowest observed pipeline-time mean at batch {winners[1]}.\n"
    text += ('\nThese are descriptive minima among three tested batches, not statistical dominance, a predicted optimal batch or an application-constrained best model. '
        'Small mean differences may coexist with substantial SD/CV. No warm-up extension, first-repeat deletion, correction, model exclusion or automatic rerun is made. '
        'Boundary temperature/frequency/utilization cannot identify a DVFS/cache/scheduling mechanism.\n\n## Admission and recorded environment\n\n')
    for phase, b in value['boundary_temperature_c'].items():
        text += f"- {phase}: {b['min']}–{b['max']} C; {b['available_count']} available / {b['unavailable_count']} unavailable.\n"
    text += (f"\nAll 54 before-warm-up gates passed <=58 C, including after settling. The threshold is an admission rule, not a temperature limit throughout inference. "
        f"Measured intervals total {value['total_measured_wall_s']/60:.2f} min; passive cooldown totals {value['total_actual_cooldown_s']/60:.2f} min. "
        'These separate totals exclude other lifecycle work and are not total campaign wall duration. Stable signatures match the registration/bridge. '
        'Case/cooler and application closure are owner statements; ambient/fan policy and throttling remain unknown.\n\n## Frozen development table and next step\n\n'
        '`development.csv` links exactly the registered eight static columns to both targets, all repeat values/SD/CV, checkpoint identities, '
        'conservative family groups and source/kernel context. `ln_batch` is reference-only; the positive candidate uses its prescribed subset. '
        'Context fields, accuracy, telemetry and same-window cost values are not additional input features. No scaler, alpha, coefficients or training ranges were fitted.\n\n'
        'The historical 72+27 architecture runs are preserved and joined with 54 new runs without correcting old means. The registered acquisition decision retains '
        'the earlier ResNet18-b4/ConvNeXt-b2 drift flags and mixed-campaign/date/kernel/family confounding. Source/campaign metadata must remain context, '
        'not a fitted campaign dummy. The earlier three V3 validation architectures are known development data for V4, not untouched V4 tests.\n\n'
        'Next implement the already registered six-group nested development evaluation with its bounded candidate/alpha grid, then final V4/forecast sealing. '
        'Do not change features/groups to chase R². AlexNet/VGG11-BN/GoogLeNet costs remain gated until those seals. Frozen V3 and Word v10 are unchanged. '
        'Labels remain conditional software estimates without local physical validation.\n\n'
        'Reproduce without collection/fitting:\n\n```bash\n.venv/bin/python scripts/analyze_pi_v4_development.py\n```\n')
    return text


def write_outputs(value: dict, output: Path, *, root: Path = ROOT) -> None:
    output, root = output.resolve(), root.resolve()
    require(any(output.is_relative_to(root / name) for name in ('docs/analysis', 'artifacts/analysis')) and
            not any((root / name).resolve().is_relative_to(output) for name in value['source_hashes']), 'Unsafe analysis output location')
    payloads = {'REPORT.md': report_text(value), 'analysis.json': json.dumps(value, indent=2, allow_nan=False) + '\n'}
    flat_conditions = []
    for row in value['new_conditions']:
        flat = {key: item for key, item in row.items() if key not in TARGETS}
        for name in TARGETS:
            flat.update({name: row[name]['mean'], name + '_sample_sd': row[name]['sample_stddev'],
                name + '_cv_percent': row[name]['cv_percent'], name + '_repeat_values': row[name]['values']})
        flat_conditions.append(flat)
    for name, rows in (('runs.csv', value['new_runs']), ('conditions.csv', flat_conditions), ('development.csv', value['development_rows'])):
        stream = io.StringIO(newline=''); writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)
        payloads[name] = stream.getvalue()
    for name, text in payloads.items():
        path = output / name
        require(not path.exists() or path.read_bytes() == text.encode(), 'Existing analysis differs: ' + str(path))
    output.mkdir(parents=True, exist_ok=True)
    for name, text in payloads.items():
        path = output / name
        if not path.exists():
            with path.open('x', newline='') as stream: stream.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--summary', type=Path, default=ROOT / SUMMARY)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args(argv)
    try:
        result = analyze(args.summary)
        write_outputs(result, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Development analysis stopped: {error}\n')
    print(json.dumps({'status': result['status'], **result['counts'], 'report': str(args.output.resolve() / 'REPORT.md'),
                     'fitting_performed': False, 'prospective_cost_labels_loaded': False}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
