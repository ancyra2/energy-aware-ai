"""Audit saved bridge artifacts and compare retained means; no live collection.

No framework import, checkpoint load, image decode, sensor read, fitting,
correction or automatic follow-on campaign. Raw evidence remains read-only.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict
from datetime import datetime
import io
import json
import math
from pathlib import Path
import re
from typing import Callable

from energy_benchmark.benchmark.bridge_comparison import conditions_from_runs, compare_conditions
from energy_benchmark.benchmark.energy_campaign import aggregate
from energy_benchmark.benchmark.environment import assert_environment_unchanged, compare_environments
from energy_benchmark.benchmark.statistics import summarize
from energy_benchmark.measurement.estimation import EstimationPolicy
from energy_benchmark.measurement.powerjoular_adapter import adapt_estimate, TimingQualification

import run_pi_v4_bridge as bridge

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = Path('artifacts/results/v4-environment-bridge-v1/20261014T074252375741_energy_campaign_cac02389c3a94ddbaa17d9a2f9cc6c6b/summary.json')
OUTPUT = Path('docs/analysis/pi5-v4-bridge-20261014')
PHASES = ('before_cooldown', 'before_warmup', 'after_warmup', 'after_measured')
CAMPAIGN_CSV_FIELDS = ['sequence_index', 'round', 'model', 'batch_size', 'repeat_index', 'run_id', 'status',
    'reason', 'estimation_status', 'estimation_reason', 'summary_file', 'source_kind', 'timing_mode',
    'timing_uncertainty_s', 'local_physical_validation', 'measured_images', 'mean_latency_ms',
    'pipeline_images_per_s', 'estimated_total_energy_j', 'estimated_energy_per_image_j']


def same(actual, expected, label: str) -> None:
    """Compare finite numeric leaves with roundoff tolerance; preserve types."""
    if isinstance(expected, dict):
        bridge.require(isinstance(actual, dict) and set(actual) == set(expected), label + ': fields differ')
        for key, value in expected.items():
            same(actual[key], value, f'{label}.{key}')
    elif isinstance(expected, list):
        bridge.require(isinstance(actual, list) and len(actual) == len(expected), label + ': coverage differs')
        for index, value in enumerate(expected):
            same(actual[index], value, f'{label}[{index}]')
    elif type(expected) is float:
        bridge.require(type(actual) in (int, float) and math.isfinite(actual) and
                       math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), label + ': numeric value differs')
    else:
        bridge.require(type(actual) is type(expected) and actual == expected, label + ': value/type differs')


def validate_campaign(summary: dict, plan: dict, registered: dict) -> None:
    same(plan, registered['campaign_plan'], 'registered campaign plan')
    same(summary['config'], plan['config'], 'campaign config')
    same(summary['schedule'], plan['schedule'], 'campaign execution order')
    same({key: summary[key] for key in ('schema_version', 'result_type', 'status', 'completed_run_count',
         'aborted_run_count', 'unavailable_estimate_count', 'not_run_count', 'source_kind', 'timing_mode',
         'timing_uncertainty_s', 'local_physical_validation', 'reason')}, {
         'schema_version': '1.0', 'result_type': 'nominal_energy_campaign', 'status': 'completed',
         'completed_run_count': 27, 'aborted_run_count': 0, 'unavailable_estimate_count': 0,
         'not_run_count': 0, 'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time',
         'timing_uncertainty_s': None, 'local_physical_validation': False, 'reason': None}, 'campaign boundary')
    bridge.require(len(summary['attempts']) == 27, 'Incomplete bridge: all 27 attempts are required')
    identifiers = []
    for entry, attempt in zip(plan['schedule'], summary['attempts'], strict=True):
        same({key: attempt[key] for key in entry}, entry, 'attempt sequence')
        bridge.require(attempt['status'] == 'completed' and isinstance(attempt['run_id'], str) and
                       re.fullmatch(r'[0-9a-f]{32}', attempt['run_id']), 'Incomplete/invalid run identity')
        identifiers.append(attempt['run_id'])
    bridge.require(len(set(identifiers)) == 27, 'Duplicate bridge run ID')


def validate_sidecar(document: dict, registration: dict, registration_hash: str) -> None:
    same({key: document[key] for key in ('schema_version', 'result_type', 'status', 'registration_sha256',
         'outside_measured_interval', 'applications_closed_operator_acknowledgement',
         'application_process_state_verified', 'manual_context_sha256', 'reason')}, {
         'schema_version': '1.0', 'result_type': 'v4_bridge_pre_worker_environment',
         'status': 'verified_before_worker', 'registration_sha256': registration_hash,
         'outside_measured_interval': True, 'applications_closed_operator_acknowledgement': True,
         'application_process_state_verified': False, 'manual_context_sha256': registration['manual_context_sha256'],
         'reason': None}, 'pre-worker sidecar')
    same(document['owner_reported_hardware_context'], registration['owner_reported_hardware_context'], 'owner context')
    assert_environment_unchanged(registration['environment'], document['current_environment'])
    same(document['environment_comparison'], compare_environments(registration['environment'],
         document['current_environment']), 'saved environment comparison')
    same(document['observer_preflight'], registration['observer_preflight'], 'saved observer preflight')


def validate_inference(inference: dict, entry: dict, checkpoint: str, parameter_count: int,
                       environment: dict, binding: dict, panel: list[str], window: dict) -> None:
    runtime, data, stats = (inference[key] for key in ('runtime_metadata', 'dataset', 'statistics'))
    batch = entry['batch_size']
    same({key: runtime[key] for key in ('model_name', 'checkpoint_sha256', 'parameter_count', 'device',
         'device_name', 'dtype', 'autocast', 'torch_num_threads')}, {
         'model_name': entry['model'], 'checkpoint_sha256': checkpoint, 'parameter_count': parameter_count,
         'device': 'cpu', 'device_name': 'cpu', 'dtype': 'float32', 'autocast': False,
         'torch_num_threads': 4}, 'fixed checkpoint/runtime')
    same({key: runtime['system'][key] for key in environment['system']}, environment['system'], 'reported system')
    same({key: runtime[key] for key in ('torch_version', 'torchvision_version', 'pillow_version')}, {
        'torch_version': environment['dependencies']['torch'], 'torchvision_version': environment['dependencies']['torchvision'],
        'pillow_version': environment['dependencies']['Pillow']}, 'reported dependencies')
    same(runtime['config'], {'batch_size': batch, 'warmup': 40 // batch, 'iterations': 300 // batch,
         'threads': 4, 'device': 'cpu', 'environment_label': bridge.PROTOCOL}, 'inference workload')
    same(runtime['input_shape_requested'], [batch, 3, 224, 224], 'input shape')
    same(inference['preprocessing'], {'resize': [224, 224], 'interpolation': 'bilinear',
        'antialias': True, 'crop': None, 'mean': [.485, .456, .406], 'std': [.229, .224, .225],
        'input': 'PIL RGB -> float32 CHW / 255'}, 'evaluation preprocessing')
    same({key: data[key] for key in ('manifest_sha256', 'assignment_sha256', 'split_sha256')},
         {key: binding[key] for key in ('manifest_sha256', 'assignment_sha256', 'split_sha256')}, 'bound dataset')
    same(data['panel_sample_ids'], panel, 'panel identities')
    same({key: data[key] for key in ('test_images', 'panel_images', 'unique_measured_images', 'completed_panel_cycles')},
         {'test_images': 4050, 'panel_images': 100, 'unique_measured_images': 100, 'completed_panel_cycles': 3}, 'panel coverage')
    batches = inference['batches']
    bridge.require(len(batches) == 300 // batch, 'Measured batch count differs')
    same([sample for row in batches for sample in row['sample_ids']], panel * 3, 'actual measured panel order')
    for position, row in enumerate(batches):
        same(row['batch_size_actual'], batch, 'actual batch size')
        same(row['iteration'], position + 1, 'actual iteration order')
        bridge.require(len(row['sample_ids']) == batch, 'Actual batch sample coverage differs')
        bridge.require(all(type(row[key]) is int and row[key] >= 0 for key in ('preparation_ns', 'transfer_ns')),
                       'Invalid batch preparation/transfer timing')
    same(window['measured_images'], 300, 'window image denominator')
    same(window['measured_batches'], 300 // batch, 'window batch denominator')
    raw_duration = window['window_end_ns'] - window['window_start_ns']
    expected = asdict(summarize(tuple(row['forward_latency_ns'] for row in batches), raw_duration, 1))
    expected.pop('throughput_inferences_per_s')
    expected.pop('throughput_samples_per_s')
    duration, forwards = expected['wall_clock_measured_duration_s'], expected['summed_inference_duration_s']
    expected.update(measured_images=300, measured_batches=300 // batch,
        pipeline_batches_per_s=len(batches) / duration, pipeline_images_per_s=300 / duration,
        forward_batches_per_s=len(batches) / forwards, forward_images_per_s=300 / forwards,
        preparation_duration_s=sum(row['preparation_ns'] for row in batches) / 1e9,
        transfer_duration_s=sum(row['transfer_ns'] for row in batches) / 1e9)
    same(stats, expected, 'recomputed saved statistics')


def validate_thermal(detail: dict, inference: dict, sequence: int) -> dict:
    rows = inference['telemetry']
    same([row['phase'] for row in rows], list(PHASES), 'telemetry phase order')
    snapshots = {row['phase']: row['snapshot'] for row in rows}
    admission = detail['cooldown_admission']['record']
    same(inference['cooldown'], admission, 'recorded cooldown')
    bridge.require(admission['cooldown_threshold_met'] is True and admission['timed_out'] is False and
                   type(admission['cooldown_threshold_c']) in (int, float) and admission['cooldown_threshold_c'] == 58,
                   'Failed/changed temperature admission')
    start = snapshots['before_warmup']['cpu_temperature_c']
    bridge.require(type(start) in (int, float) and math.isfinite(start) and start <= 58,
                   'Temperature gate missing or above threshold before warm-up')
    same(detail['thermal_boundaries']['post_settling_telemetry'], rows[1], 'post-settling boundary')
    wait = detail['thermal_boundaries']['post_settling_wait']
    bridge.require(wait['policy'] == 'bounded_wait' and wait['threshold_met'] is True and
                   type(wait['admission_total_s']) in (float, int) and 0 <= wait['admission_total_s'] <= 600,
                   'Post-settling admission mismatch/timeout')
    cooldown = admission['cooldown_duration_actual_s']
    bridge.require(type(cooldown) in (float, int) and math.isfinite(cooldown) and
                   cooldown >= (0 if sequence == 1 else 10), 'Cooldown minimum violated')
    bridge.require(detail['settling_actual_s'] >= 10, 'Settling minimum violated')
    bridge.require(all(type(row['snapshot']['timestamp_monotonic_s']) in (int, float) for row in rows) and
                   all(before['snapshot']['timestamp_monotonic_s'] < after['snapshot']['timestamp_monotonic_s']
                       for before, after in zip(rows, rows[1:])), 'Boundary observations out of order')
    return {**{f'temperature_{phase}_c': snapshots[phase]['cpu_temperature_c'] for phase in PHASES},
        'actual_cooldown_duration_s': cooldown, 'admission_total_s': wait['admission_total_s'],
        'settling_actual_s': detail['settling_actual_s'],
        'boundary_governors': [snapshots[phase]['cpu_governor'] for phase in PHASES],
        'boundary_frequencies_hz': [snapshots[phase]['cpu_frequency_hz'] for phase in PHASES],
        'boundary_utilization_percent': [snapshots[phase]['cpu_utilization_percent'] for phase in PHASES],
        'boundary_ram_usage_percent': [snapshots[phase]['ram_usage_percent'] for phase in PHASES],
        'boundary_throttling': [snapshots[phase]['throttled'] for phase in PHASES]}


def validate_campaign_csv(path: Path, attempts: list[dict]) -> None:
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        bridge.require(reader.fieldnames == CAMPAIGN_CSV_FIELDS, 'Campaign CSV columns differ')
        rows = list(reader)
    bridge.require(len(rows) == len(attempts), 'Campaign CSV coverage differs')
    for row, attempt in zip(rows, attempts, strict=True):
        values = {**attempt, **attempt['statistics'], **attempt['metrics']}
        for key in row:
            expected = values.get(key)
            if type(expected) is float:
                same(float(row[key]), expected, 'campaign CSV ' + key)
            else:
                bridge.require(row[key] == ('' if expected is None else str(expected)), 'Campaign CSV differs: ' + key)


def analyze(summary_path: Path, *, root: Path = ROOT, registration_checker: Callable = bridge.check,
            estimate_adapter: Callable = adapt_estimate) -> dict:
    root = root.resolve()
    registered = registration_checker(root, check_environment=False)  # no live host observations
    sources = dict(registered['input_hashes'])
    def checked(path: Path | str, *, expected: str | None = None, inside: Path | None = None, decode: bool = True):
        path = Path(path).resolve(strict=True)
        bridge.require(path.is_relative_to(root) and (inside is None or path.is_relative_to(inside.resolve())),
                       'Unsafe result/source path: ' + str(path))
        checksum = bridge.digest(path)
        bridge.require(expected is None or checksum == expected, 'Raw artifact hash differs: ' + str(path))
        key = str(path.relative_to(root))
        bridge.require(key not in sources or sources[key] == checksum, 'Changed pinned source: ' + key)
        sources[key] = checksum
        return bridge.read_json(path) if decode else checksum
    registration_hash = checked(root / bridge.REGISTRATION, decode=False)
    preparation = checked(root / bridge.OUTPUT / 'verification.json')
    same(registration_hash, preparation['registration_sha256'], 'pre-execution registration seal')
    base = registered['campaign_plan']['base_plan']
    summary_path = summary_path.resolve(strict=True)
    bridge.require(summary_path.is_relative_to(Path(base['paths']['output_directory'])), 'Result is outside the bridge root')
    summary, plan = checked(summary_path), checked(summary_path.parent / 'plan.json')
    validate_campaign(summary, plan, registered)
    checked(summary_path.with_suffix('.csv'), decode=False)
    validate_campaign_csv(summary_path.with_suffix('.csv'), summary['attempts'])
    baseline = checked(root / bridge.BASELINE, expected=registered['baseline_reference_sha256'])
    bound, manifest = checked(base['paths']['binding']), checked(base['paths']['manifest'])
    same(checked(base['paths']['manifest'], decode=False), bound['manifest_sha256'], 'bound manifest hash')
    panel = [row['sample_id'] for row in sorted((row for row in manifest['samples'] if row['split'] == 'test'),
                                               key=lambda row: row['split_position'])[:100]]
    checkpoint_records = checked(base['paths']['checkpoint_audit'])['checkpoints']
    checkpoints = {row['training_metadata']['model_name']: row['sha256'] for row in checkpoint_records}
    static_records = checked(root / bridge.STATIC_AUDIT)['models']
    parameter_counts = {row['model']: row['parameter_count'] for row in static_records}
    bridge.require(all(row['checkpoint_sha256'] == checkpoints[row['model']] for row in static_records
                       if row['model'] in bridge.MODELS), 'Static/checkpoint audit identities differ')
    bridge.validate_baseline(baseline, {model: checkpoints[model] for model in bridge.MODELS})
    runs, used_paths = [], set()
    for entry, attempt in zip(plan['schedule'], summary['attempts'], strict=True):
        job_folder = summary_path.parent / f"attempt_{entry['sequence_index']:03d}"
        expected_run = copy.deepcopy(base)
        expected_run['config'].update(model=entry['model'], batch_size=entry['batch_size'])
        expected_run['paths'].update(checkpoint=str(Path(base['paths']['checkpoint_root']) / entry['model'] / 'best_checkpoint.pt'),
                                     output_directory=str(job_folder))
        job = checked(job_folder / 'job.json')
        same(job, {'plan': expected_run, 'first_attempt': entry['sequence_index'] == 1}, 'worker job')
        sidecar = checked(job_folder / 'bridge_environment.json')
        validate_sidecar(sidecar, registered, registration_hash)
        outcome = checked(job_folder / 'outcome.json')
        same({key: attempt[key] for key in outcome}, outcome, 'attempt/worker outcome')
        detail_path = Path(attempt['summary_file']).resolve(strict=True)
        bridge.require(detail_path not in used_paths, 'Duplicate raw result path')
        used_paths.add(detail_path)
        detail = checked(detail_path, inside=job_folder)
        run_folder = detail_path.parent
        same(checked(run_folder / 'plan.json'), expected_run, 'saved worker plan')
        same(detail['config'], expected_run['config'], 'per-run protocol')
        bridge.require(set(detail['files']) == set(detail['file_hashes']) ==
                       {'inference_json', 'inference_csv', 'observer_json', 'estimate_json', 'estimate_csv'},
                       'Run raw file coverage differs')
        raw = {key: checked(path, expected=detail['file_hashes'][key], inside=run_folder,
                            decode=key.endswith('_json')) for key, path in detail['files'].items()}
        inference, estimate, observer = (raw[key] for key in ('inference_json', 'estimate_json', 'observer_json'))
        window = checked(run_folder / 'window.json')
        for source in observer['raw_files'].values():
            checked(source['path'], expected=source['sha256'], inside=run_folder, decode=False)
        for name in ('worker.stdout.log', 'worker.stderr.log'):
            checked(job_folder / name, decode=False)
        bridge.require(all(value['run_id'] == attempt['run_id'] for value in (detail, inference, estimate, observer, window)),
                       'Raw run identities differ')
        bridge.require(all(value['status'] == 'completed' for value in (detail, inference, observer, window)), 'Raw run incomplete')
        same(detail['metrics'], attempt['metrics'], 'attempt/raw energy metrics')
        same(detail['metrics'], estimate['metrics'], 'raw estimate metrics')
        same(detail['statistics'], attempt['statistics'], 'attempt/raw statistics')
        same(detail['statistics'], inference['statistics'], 'raw inference statistics')
        for value in (detail, attempt):
            same({key: value[key] for key in ('source_kind', 'timing_mode', 'timing_uncertainty_s', 'local_physical_validation', 'estimation_status')},
                 {'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time', 'timing_uncertainty_s': None,
                  'local_physical_validation': False, 'estimation_status': 'estimated_under_assumptions'}, 'conditional estimate boundary')
        same(detail['preflight'], registered['observer_preflight'], 'worker preflight')
        validate_inference(inference, entry, checkpoints[entry['model']], parameter_counts[entry['model']],
                           registered['environment']['signature'], bound, panel, window)
        thermal = validate_thermal(detail, inference, entry['sequence_index'])
        same(thermal['boundary_governors'], [registered['environment']['signature']['cpu_governors']['cpu0']] * 4,
             'boundary governor observations')
        bridge.require(datetime.fromisoformat(sidecar['checked_at_utc']) < datetime.fromisoformat(inference['started_at_utc']),
                       'Pre-worker environment check is not before inference')
        source_contract = {'run_id': attempt['run_id'], 'status': 'completed', 'version': base['lock']['version'],
            'binary_sha256': base['lock']['binary_sha256'], 'raw_csv_sha256': observer['raw_files']['raw.csv']['sha256'],
            'model_id': base['lock']['model_id'], 'timezone': 'UTC'}
        config = expected_run['config']
        recomputed = estimate_adapter(Path(observer['raw_files']['raw.csv']['path']), run=window, observer=source_contract,
            policy=EstimationPolicy(config['max_sample_gap_s'], config['allow_approximate_alignment'], config['timing_mode']),
            timing=TimingQualification(None, None), max_clock_disagreement_s=config['max_clock_disagreement_s'])
        same(estimate, recomputed, 'recomputed nominal estimate from raw CSV/window')
        stats = inference['statistics']
        runs.append({**entry, 'run_id': attempt['run_id'], 'summary_file': str(detail_path),
            'checkpoint_sha256': checkpoints[entry['model']], 'measured_images': stats['measured_images'],
            'wall_clock_measured_duration_s': stats['wall_clock_measured_duration_s'],
            'pipeline_ms_per_image': 1000 * stats['wall_clock_measured_duration_s'] / stats['measured_images'],
            'estimated_energy_per_image_j': estimate['metrics']['estimated_energy_per_image_j'],
            'overhead_percentage': stats['overhead_percentage'], 'kernel': inference['runtime_metadata']['system']['kernel'],
            'environment_signature_sha256': sidecar['current_environment']['signature_sha256'], **thermal})
    same(summary['conditions'], aggregate(summary['attempts']), 'published campaign aggregation')
    conditions = conditions_from_runs(runs)
    comparison = compare_conditions(baseline['conditions'], conditions)
    flag_conditions = sorted({row['condition_id'] for row in comparison['comparisons'] if row['review_flag']})
    for path in (Path(__file__), root / 'tests/test_pi_v4_bridge_analysis.py'):
        checked(path, decode=False)
    bridge.verify_hashes(root, sources)  # no source/raw mutation during analysis
    return {'schema_version': '1.0', 'result_type': 'pi_v4_environment_bridge_analysis',
        'status': 'verified_review_required' if flag_conditions else 'verified_no_threshold_flag',
        'source_summary': str(summary_path), 'registration_sha256': registration_hash,
        'baseline_reference_sha256': registered['baseline_reference_sha256'],
        'source_hashes': dict(sorted(sources.items())), 'counts': {'runs': 27, 'conditions': 9, 'architectures': 3,
            'flagged_conditions': len(flag_conditions), 'flagged_target_comparisons': sum(row['review_flag'] for row in comparison['comparisons'])},
        'environment': registered['environment'], 'historical_kernel': baseline['historical_kernel'],
        'historical_conditions': baseline['conditions'], 'conditions': conditions, 'comparison': comparison,
        'flagged_condition_ids': flag_conditions, 'runs': runs,
        'preserved_v3_source_count': len(registered['protected_v3_source_hashes']),
        'thermal_summary': {'before_warmup_min_c': min(row['temperature_before_warmup_c'] for row in runs),
            'before_warmup_max_c': max(row['temperature_before_warmup_c'] for row in runs),
            'after_warmup_min_c': min(row['temperature_after_warmup_c'] for row in runs),
            'after_warmup_max_c': max(row['temperature_after_warmup_c'] for row in runs),
            'after_measured_min_c': min(row['temperature_after_measured_c'] for row in runs),
            'after_measured_max_c': max(row['temperature_after_measured_c'] for row in runs),
            'total_actual_cooldown_s': sum(row['actual_cooldown_duration_s'] for row in runs),
            'total_measured_wall_s': sum(row['wall_clock_measured_duration_s'] for row in runs),
            'temperature_admission_violations': 0},
        'local_physical_validation': False, 'fitting_performed': False, 'new_collection_performed': False,
        'correction_performed': False, 'automatic_pooling_authorized': False,
        'development_execution_enabled': False, 'prospective_execution_enabled': False,
        'qualifications': [
            'Targets are conditional software-estimated J/image and measured pipeline wall ms/image; physical calibration and total source timing uncertainty remain unknown.',
            'The inclusive predeclared 10% flag is a workflow review rule, not a significance/equivalence test or causal kernel diagnosis.',
            'All three repeats remain, including first-round slowing and high variability. SD/CV are descriptive; no correction, exclusion or fastest-repeat selection.',
            'Same checkpoint, panel and registered environment within the bridge do not establish equivalence to the earlier campaign or isolate a drift mechanism.',
            'CPU frequency/utilization snapshots are boundary observations, not measured-interval time averages. Throttling and ambient/fan-policy state remain unknown.',
            'Bridge controls stay separate from V4 training rows. Review precedes a separately registered development stage; no automatic acquisition or changed V4 features/folds.',
        ]}


def report_text(result: dict) -> str:
    by_key = {(row['condition_id'], row['target']): row for row in result['comparison']['comparisons']}
    text = ('# Completed V4 environment bridge\n\n'
        f"Saved-record audit: {result['counts']['runs']}/27 complete, with no aborted, unavailable or unattempted run. "
        'Registered order, jobs, original checkpoints, panel coverage, runtime/environment sidecars, raw hashes, thermal admission and all statistics were verified. '
        'Nominal estimates were independently recomputed using the existing adapter and retained raw CSV/clock windows. No inference, sensor/observer collection or predictor fit was executed.\n\n'
        f"**{result['counts']['flagged_conditions']}/9 conditions and {result['counts']['flagged_target_comparisons']}/18 target comparisons reach the predeclared 10% review flag.** "
        'This is a documented environment-drift review, not an interchangeable-results or causal-kernel claim.\n\n'
        '| Model | Batch | Old estimated J/image | Bridge estimated J/image | Energy change (%) | Old pipeline ms/image | Bridge pipeline ms/image | Time change (%) | Review flag |\n'
        '|---|---:|---:|---:|---:|---:|---:|---:|---|\n')
    for row in result['conditions']:
        energy = by_key[(row['condition_id'], 'conditional_estimated_energy_j_per_image')]
        time = by_key[(row['condition_id'], 'pipeline_ms_per_image')]
        flags = ', '.join(name for name, target in [('energy', energy), ('time', time)] if target['review_flag']) or 'none'
        text += (f"| {row['model']} | {row['batch_size']} | {energy['historical']['mean']:.6f} | {energy['current']['mean']:.6f} | "
            f"{100 * energy['signed_difference'] / energy['historical']['mean']:+.2f} | {time['historical']['mean']:.3f} | "
            f"{time['current']['mean']:.3f} | {100 * time['signed_difference'] / time['historical']['mean']:+.2f} | {flags} |\n")
    text += ('\nChanges use the historical mean as denominator. Pipeline time is derived per run as '
        '`1000 * measured_wall_seconds / 300` before averaging. All raw values, sample SD/CV, identities, signed/absolute differences '
        'and ratios remain in `analysis.json` and `comparisons.csv`. Energy units throughout this table are conditional estimates.\n\n'
        '## Flag review and variation\n\n')
    for row in result['comparison']['comparisons']:
        if row['review_flag']:
            text += (f"- {row['condition_id']} / {row['target']}: raw old {row['historical']['values']}; "
                f"raw bridge {row['current']['values']}. Sample CV {row['historical']['cv_percent']:.2f}% -> {row['current']['cv_percent']:.2f}%.\n")
    thermal = result['thermal_summary']
    text += (f"\nAll pre-warm-up admissions passed: {thermal['before_warmup_min_c']:.2f}–{thermal['before_warmup_max_c']:.2f} C. "
        f"After warm-up: {thermal['after_warmup_min_c']:.2f}–{thermal['after_warmup_max_c']:.2f} C; after measured: "
        f"{thermal['after_measured_min_c']:.2f}–{thermal['after_measured_max_c']:.2f} C. The 58 C rule applies before warm-up, not throughout inference. "
        f"Actual passive cooldown totals {thermal['total_actual_cooldown_s'] / 60:.2f} min, separately from "
        f"{thermal['total_measured_wall_s'] / 60:.2f} min of measured intervals. No temperature/frequency mechanism is identified.\n\n"
        'ResNet18 batch four shows higher means for both targets; ConvNeXt batch two reaches the flag only for estimated energy. '
        'Their first bridge repeats are slower/more costly than later repeats, but every repeat is retained. '
        'Most comparisons are below the flag; this does not nullify the flagged conditions. Historical ResNet18 batch-one energy/time CVs '
        '(30.90%/19.67%) already show that campaign variation is not negligible. No common correction factor is inferred.\n\n'
        '## Acquisition recommendation and limits\n\n'
        'Proceeding to the six new development architectures can be considered under the unchanged registered protocol, with these differences '
        'explicitly retained as mixed-campaign limitations. These controls do not demonstrate environment equivalence. Preserve the old 99 runs '
        'and keep all 27 bridge controls diagnostic. Do not replace the old means, add bridge rows to training, fit a campaign/kernel dummy or '
        'rescale labels. The registered 51-condition development set remains unchanged. An alternative contemporaneous dataset would require '
        'a separate versioned acquisition decision; no such redesign is performed here.\n\n'
        'This report does not automatically authorize or launch the next 54 runs. The next operator stage requires its own exact schedule/input/environment '
        'registration and a recorded acquisition decision acknowledging these flags. The three prospective test costs remain sealed behind final '
        'V4 fitting/forecast registration. Frozen V3, earlier raw evidence and Word v10 are unchanged.\n\n')
    text += '\n\n'.join(result['qualifications']) + '\n\n'
    text += ('Reproduce this saved-record analysis:\n\n```bash\n.venv/bin/python scripts/analyze_pi_v4_bridge.py\n```\n')
    return text


def write_outputs(result: dict, output: Path, *, root: Path = ROOT) -> None:
    root, output = root.resolve(), output.resolve()
    bridge.require(any(output.is_relative_to(root / name) for name in ('docs/analysis', 'artifacts/analysis')) and
                   not any(Path(root / name).resolve().is_relative_to(output) for name in result['source_hashes']),
                   'Output must be a separate analysis directory, outside protected inputs')
    outputs = {'REPORT.md': report_text(result)}
    flat = [{key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()}
            for row in result['runs']]
    comparisons = []
    for row in result['comparison']['comparisons']:
        comparisons.append({key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})
    for name, rows in (('runs.csv', flat), ('comparisons.csv', comparisons)):
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        outputs[name] = stream.getvalue()
    outputs['analysis.json'] = json.dumps(result, indent=2, allow_nan=False) + '\n'
    for name, text in outputs.items():
        path = output / name
        bridge.require(not path.exists() or path.read_bytes() == text.encode(), 'Existing analysis differs: ' + str(path))
    output.mkdir(parents=True, exist_ok=True)
    for name, text in outputs.items():
        path = output / name
        if not path.exists():
            with path.open('x', newline='') as stream:
                stream.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--summary', type=Path, default=ROOT / SUMMARY)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args(argv)
    try:
        result = analyze(args.summary)
        write_outputs(result, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Bridge analysis stopped: {error}\n')
    print(json.dumps({'status': result['status'], 'report': str(args.output.resolve() / 'REPORT.md'),
                      **result['counts'], 'new_collection_performed': False}, indent=2))
    return 0  # Valid flagged evidence is a result, not an integrity failure.


if __name__ == '__main__':
    raise SystemExit(main())
