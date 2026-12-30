"""Audit the operator's saved cost test and score sealed forecasts once; no fit."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Callable

from energy_benchmark.benchmark.energy_campaign import aggregate
from energy_benchmark.benchmark.environment import assert_environment_unchanged, compare_environments
from energy_benchmark.benchmark.saved_results import condition_means, TARGETS
from energy_benchmark.benchmark.frozen_validation import compare, metrics, batch_selection, METHODS
from energy_benchmark.measurement.estimation import EstimationPolicy
from energy_benchmark.measurement.powerjoular_adapter import adapt_estimate, TimingQualification

import analyze_pi_v4_development as saved
import run_pi_v4_prospective as stage

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = Path('artifacts/results/v4-prospective-cost-v1/20261014T123527510307_energy_campaign_c1a9a8f8174748a8b5fdb213c5328e20/summary.json')
OUTPUT = Path('docs/analysis/pi5-v4-prospective-20261014')
same, require = saved.same, saved.require


def validate_campaign(summary: dict, plan: dict, registration: dict) -> None:
    same(plan, registration['campaign_plan'], 'registered prospective plan')
    same(summary['config'], plan['config'], 'registered test config')
    same(summary['schedule'], plan['schedule'], 'registered test sequence')
    same({k: summary[k] for k in ('schema_version', 'result_type', 'status', 'reason', 'completed_run_count',
        'aborted_run_count', 'unavailable_estimate_count', 'not_run_count', 'source_kind', 'timing_mode',
        'timing_uncertainty_s', 'local_physical_validation')}, {'schema_version': '1.0', 'result_type': 'nominal_energy_campaign',
        'status': 'completed', 'reason': None, 'completed_run_count': 27, 'aborted_run_count': 0,
        'unavailable_estimate_count': 0, 'not_run_count': 0, 'source_kind': 'model_estimate',
        'timing_mode': 'nominal_write_time', 'timing_uncertainty_s': None, 'local_physical_validation': False}, 'complete conditional cost test')
    require(len(summary['attempts']) == 27, 'Missing test attempts; no reduced-set evaluation')
    for row, entry in zip(summary['attempts'], plan['schedule'], strict=True):
        same({k: row[k] for k in entry}, entry, 'actual registered execution order')
        require(row['status'] == 'completed', 'Incomplete test attempt')


def validate_claim(claim: dict, receipt: dict, summary: dict, summary_path: Path, record: dict, registration_hash: str, claim_hash: str) -> None:
    same({k: claim[k] for k in ('schema_version', 'result_type', 'status', 'protocol_id', 'registration_sha256',
        'prediction_seal_sha256', 'prospective_predictions_sha256', 'applications_closed_operator_acknowledgement',
        'application_process_state_verified')}, {'schema_version': '1.0', 'result_type': 'v4_prospective_exclusive_launch_claim',
        'status': 'claimed_once', 'protocol_id': stage.PROTOCOL, 'registration_sha256': registration_hash,
        'prediction_seal_sha256': record['prediction_seal_sha256'], 'prospective_predictions_sha256': record['prospective_predictions_sha256'],
        'applications_closed_operator_acknowledgement': True, 'application_process_state_verified': False}, 'exclusive test claim')
    same({k: receipt[k] for k in ('status', 'reason', 'completed_run_count', 'aborted_run_count', 'unavailable_estimate_count', 'not_run_count')},
        {k: summary[k] for k in ('status', 'reason', 'completed_run_count', 'aborted_run_count', 'unavailable_estimate_count', 'not_run_count')}, 'test completion receipt')
    same([receipt['summary_file'], receipt['csv_file'], receipt['launch_claim_sha256'], receipt['registration_sha256']],
        [str(summary_path.resolve()), str(summary_path.with_suffix('.csv').resolve()), claim_hash, registration_hash], 'single claimed campaign identity')


def validate_sidecar(value: dict, record: dict, registration_hash: str, claim_hash: str) -> None:
    same({k: value[k] for k in ('schema_version', 'result_type', 'status', 'registration_sha256', 'prediction_seal_sha256',
        'final_model_sha256', 'prospective_predictions_sha256', 'launch_claim_sha256', 'outside_measured_interval',
        'applications_closed_operator_acknowledgement', 'application_process_state_verified', 'manual_context_sha256', 'reason')},
        {'schema_version': '1.0', 'result_type': 'v4_prospective_pre_worker_environment', 'status': 'verified_before_worker',
        'registration_sha256': registration_hash, 'prediction_seal_sha256': record['prediction_seal_sha256'],
        'final_model_sha256': record['final_model_sha256'], 'prospective_predictions_sha256': record['prospective_predictions_sha256'],
        'launch_claim_sha256': claim_hash, 'outside_measured_interval': True, 'applications_closed_operator_acknowledgement': True,
        'application_process_state_verified': False, 'manual_context_sha256': record['manual_context_sha256'], 'reason': None}, 'pre-worker forecast/claim provenance')
    assert_environment_unchanged(record['environment'], value['current_environment'])
    same(value['environment_comparison'], compare_environments(record['environment'], value['current_environment']), 'saved environment comparison')
    same(value['owner_reported_hardware_context'], record['owner_reported_hardware_context'], 'dated owner hardware context')
    same(value['observer_preflight'], record['observer_preflight'], 'saved read-only preflight')


def audit_campaign(summary_path: Path, root: Path, record: dict, store: saved.Sources, static: dict, forecast: dict,
                   *, adapter: Callable = adapt_estimate) -> list[dict]:
    summary_path = summary_path.resolve(strict=True)
    require(summary_path.is_relative_to(Path(record['campaign_plan']['base_plan']['paths']['output_directory'])), 'Result outside prospective root')
    summary, plan = store.read(summary_path), store.read(summary_path.parent / 'plan.json')
    validate_campaign(summary, plan, record)
    store.read(summary_path.with_suffix('.csv'), decode=False)
    saved.shared.validate_campaign_csv(summary_path.with_suffix('.csv'), summary['attempts'])
    reg_hash = store.read(root / stage.REGISTRATION, decode=False)
    claim, receipt = store.read(root / stage.CLAIM), store.read(root / stage.RECEIPT)
    claim_hash = store.read(root / stage.CLAIM, decode=False)
    validate_claim(claim, receipt, summary, summary_path, record, reg_hash, claim_hash)
    predicted_at, claimed_at = (datetime.fromisoformat(v) for v in (forecast['created_at_utc'], claim['claimed_at_utc']))
    require(predicted_at < claimed_at, 'Campaign claim predates frozen test forecasts')
    base = plan['base_plan']
    binding, manifest = store.read(base['paths']['binding']), store.read(base['paths']['manifest'])
    same(store.read(base['paths']['manifest'], decode=False), binding['manifest_sha256'], 'bound manifest hash')
    panel = [r['sample_id'] for r in sorted((r for r in manifest['samples'] if r['split'] == 'test'), key=lambda r: r['split_position'])[:100]]
    runs, paths = [], set()
    for entry, attempt in zip(plan['schedule'], summary['attempts'], strict=True):
        job_folder = summary_path.parent / f"attempt_{entry['sequence_index']:03d}"
        stage.validate_job(job_folder / 'job.json', record)
        job = store.read(job_folder / 'job.json')
        sidecar = store.read(job_folder / 'prospective_environment.json')
        validate_sidecar(sidecar, record, reg_hash, claim_hash)
        outcome = store.read(job_folder / 'outcome.json')
        same({k: attempt[k] for k in outcome}, outcome, 'published worker outcome')
        detail_path = Path(attempt['summary_file']).resolve(strict=True)
        require(detail_path not in paths, 'Duplicate raw result path')
        paths.add(detail_path)
        detail = store.read(detail_path, inside=job_folder); folder = detail_path.parent
        same(store.read(folder / 'plan.json'), job['plan'], 'saved per-run plan')
        same(detail['config'], job['plan']['config'], 'actual run protocol')
        require(set(detail['files']) == set(detail['file_hashes']) ==
            {'inference_json', 'inference_csv', 'observer_json', 'estimate_json', 'estimate_csv'}, 'Raw file coverage differs')
        raw = {k: store.read(path, expected=detail['file_hashes'][k], inside=folder, decode=k.endswith('_json')) for k, path in detail['files'].items()}
        inference, estimate, observer = (raw[k] for k in ('inference_json', 'estimate_json', 'observer_json'))
        window = store.read(folder / 'window.json')
        for file in observer['raw_files'].values(): store.read(file['path'], expected=file['sha256'], inside=folder, decode=False)
        for name in ('worker.stdout.log', 'worker.stderr.log'): store.read(job_folder / name, decode=False)
        require(all(r['run_id'] == attempt['run_id'] for r in (detail, inference, estimate, observer, window)), 'Raw run identities differ')
        require(all(r['status'] == 'completed' for r in (detail, inference, observer, window)), 'Incomplete raw run/observer/window')
        for r in (detail, attempt):
            same({k: r[k] for k in ('source_kind', 'timing_mode', 'timing_uncertainty_s', 'local_physical_validation', 'estimation_status')},
                {'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time', 'timing_uncertainty_s': None,
                'local_physical_validation': False, 'estimation_status': 'estimated_under_assumptions'}, 'conditional test source boundary')
        same(detail['metrics'], attempt['metrics'], 'published estimate values'); same(estimate['metrics'], detail['metrics'], 'raw estimate values')
        same(detail['statistics'], attempt['statistics'], 'published statistics'); same(inference['statistics'], detail['statistics'], 'raw statistics')
        same(detail['preflight'], record['observer_preflight'], 'worker preflight')
        require(observer['local_physical_validation'] is False and observer['calibration_scope'] == 'unknown', 'Physical source boundary differs')
        saved.validate_inference(inference, entry, static[entry['model']], record['environment']['signature'], binding, panel, window, stage.PROTOCOL)
        thermal = saved.shared.validate_thermal(detail, inference, entry['sequence_index'])
        same(thermal['boundary_governors'], [record['environment']['signature']['cpu_governors']['cpu0']] * 4, 'boundary governor observation')
        require(claimed_at <= datetime.fromisoformat(sidecar['checked_at_utc']) < datetime.fromisoformat(inference['started_at_utc']), 'Forecast/claim/check must precede inference')
        c = detail['config']
        source = {'run_id': attempt['run_id'], 'status': 'completed', 'version': base['lock']['version'],
            'binary_sha256': base['lock']['binary_sha256'], 'raw_csv_sha256': observer['raw_files']['raw.csv']['sha256'],
            'model_id': base['lock']['model_id'], 'timezone': 'UTC'}
        same(estimate, adapter(Path(observer['raw_files']['raw.csv']['path']), run=window, observer=source,
            policy=EstimationPolicy(c['max_sample_gap_s'], c['allow_approximate_alignment'], c['timing_mode']),
            timing=TimingQualification(None, None), max_clock_disagreement_s=c['max_clock_disagreement_s']), 'raw CSV/window estimate reconstruction')
        stats, meta = inference['statistics'], inference['runtime_metadata']
        runs.append({**entry, 'run_id': attempt['run_id'], 'summary_file': str(detail_path),
            'checkpoint_sha256': meta['checkpoint_sha256'], 'parameter_count': meta['parameter_count'], 'kernel': meta['system']['kernel'],
            'measured_images': stats['measured_images'], 'wall_clock_measured_duration_s': stats['wall_clock_measured_duration_s'],
            'estimated_energy_per_image_j': estimate['metrics']['estimated_energy_per_image_j'],
            'mean_batch_latency_ms': stats['mean_latency_ms'], 'overhead_percentage': stats['overhead_percentage'], **thermal})
    same(summary['conditions'], aggregate(summary['attempts']), 'published equal-repeat aggregates')
    condition_means(runs, stage.MODELS)
    return runs


def analyze(summary_path: Path, *, root: Path = ROOT, checker: Callable = stage.check) -> dict:
    root = root.resolve(); record = checker(root, check_environment=False)
    store = saved.Sources(root, record['input_hashes'])
    proof = store.read(root / stage.OUTPUT / 'verification.json')
    same(store.read(root / stage.REGISTRATION, decode=False), proof['registration_sha256'], 'pre-execution registration seal')
    forecast = store.read(root / stage.FORECAST)
    same(store.read(root / stage.FORECAST, decode=False), record['prospective_predictions_sha256'], 'original-null forecast bytes')
    static = {r['model']: r for r in store.read(root / stage.bridge.STATIC_AUDIT)['models']}
    runs = audit_campaign(summary_path, root, record, store, static, forecast)
    conditions = condition_means(runs, stage.MODELS)
    compared = compare(conditions, forecast['predictions'])
    result_metrics = metrics(compared)
    for path in ('scripts/analyze_pi_v4_prospective.py', 'scripts/plot_pi_v4_prospective.py',
        'src/energy_benchmark/benchmark/frozen_validation.py', 'tests/test_v4_prospective_analysis.py'):
        store.read(root / path, decode=False)
    stage.bridge.verify_hashes(root, store.hashes)
    return {'schema_version': '4.1', 'result_type': 'frozen_v4_prospective_cost_evaluation', 'status': 'audited_completed_test',
        'source_summary': str(summary_path.resolve()), 'registration_sha256': proof['registration_sha256'],
        'prediction_seal_sha256': record['prediction_seal_sha256'], 'final_model_sha256': record['final_model_sha256'],
        'original_forecast_sha256': record['prospective_predictions_sha256'], 'environment': record['environment'],
        'counts': {'runs': 27, 'conditions': 9, 'architectures': 3, 'comparison_rows': 72},
        'runs': runs, 'conditions': conditions, 'compared_predictions': compared, 'metrics': result_metrics,
        'batch_selection': batch_selection(compared), 'source_hashes': dict(sorted(store.hashes.items())),
        'boundary_temperature_c': {phase: saved.bounds([r[f'temperature_{phase}_c'] for r in runs]) for phase in saved.shared.PHASES},
        'total_measured_wall_s': sum(r['wall_clock_measured_duration_s'] for r in runs),
        'total_actual_cooldown_s': sum(r['actual_cooldown_duration_s'] for r in runs),
        'protected_v3_sources_verified': len(record['protected_v3_source_hashes']), 'source_kind': 'model_estimate',
        'timing_mode': 'nominal_write_time', 'timing_uncertainty_s': None, 'local_physical_validation': False,
        'refitting_performed': False, 'forecast_replacement_performed': False, 'repeat_exclusion_performed': False,
        'new_collection_performed': False, 'qualification': 'One preserved prospective cost test. Three architectures, not nine independent families. Conditional estimator labels; no physical calibration or broad transfer claim.'}


def report_text(value: dict) -> str:
    text = ('# Frozen V4 prospective cost-test evaluation\n\n'
        'All 27 registered runs passed saved-record auditing: schedule/jobs, exclusive claim/receipt, original forecast/model/seal identities, '
        'fixed checkpoints/panel, CPU FP32/four-thread runtime, stable environment and passive admissions. Batch-clock statistics and raw-CSV nominal '
        'estimates were reconstructed using the retained definitions/adapter. No fitting, forecast regeneration, CNN or observer collection occurred in analysis.\n\n'
        'Nine equal-repeat condition means from three architectures are compared once with all four forecasts sealed before collection. '
        'Original forecast actuals remain null; joined observations are saved separately. Negative references and all repeats are retained. '
        'Primary target is conditional software-estimated J/image, without local physical validation. Secondary target is pipeline wall ms/image.\n\n'
        '## Prospective scores\n\n| Target | Method | MAE | RMSE | MAPE (%) | Pooled R² | Equal-family MAE | Nonpositive forecasts |\n'
        '|---|---|---:|---:|---:|---:|---:|---:|\n')
    for row in value['metrics']:
        if row['scope'] == 'pooled':
            r2 = 'unavailable' if row['r2'] is None else f"{row['r2']:.4f}"
            text += f"| {row['target']} | {row['method']} | {row['mae']:.4f} | {row['rmse']:.4f} | {row['mape_percent']:.2f} | {r2} | {row['equal_family_mae']:.4f} | {row['nonpositive_prediction_count']} |\n"
    text += ('\nPooled R² can be dominated by between-model separation; each family contains only one architecture/three batches. '
        'Family scores with small batch-target variance can be very negative. MAPE/MAE and each individual residual are retained, with no '
        'row filtering, clipping, bias correction or retrospective winner selection. Test results cannot revise the frozen model or its selection rule.\n\n'
        '## Observed condition means and frozen V4 errors\n\n'
        '| Model | Batch | Conditional J/image | Energy SD | Energy CV (%) | V4 energy forecast | Signed error (%) | Pipeline ms/image | Time SD | Time CV (%) | V4 time forecast | Signed error (%) |\n'
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n')
    for condition in value['conditions']:
        e, t = (condition[k] for k in TARGETS)
        comparisons = [r for r in value['compared_predictions'] if r['condition_id'] == condition['condition_id'] and r['method'] == 'v4_joint_selection']
        pe, pt = (next(r for r in comparisons if r['target'] == k) for k in TARGETS)
        text += f"| {condition['model']} | {condition['batch_size']} | {e['mean']:.6f} | {e['sample_stddev']:.6f} | {e['cv_percent']:.2f} | {pe['predicted']:.6f} | {pe['signed_percentage_error']:.2f} | {t['mean']:.3f} | {t['sample_stddev']:.3f} | {t['cv_percent']:.2f} | {pt['predicted']:.3f} | {pt['signed_percentage_error']:.2f} |\n"
    text += ('\nPipeline ms/image is computed per run as `1000 * measured_wall_s / 300` before averaging, never from inverse mean throughput. '
        'Sample SD/CV describe three-repeat variation, not confidence intervals. All values and run IDs are exported.\n\n'
        '## Per-architecture V4 transfer\n\n| Target | Architecture | MAE | MAPE (%) | R² | Mean signed error |\n|---|---|---:|---:|---:|---:|\n')
    for row in value['metrics']:
        if row['scope'] == 'architecture' and row['method'] == 'v4_joint_selection':
            text += f"| {row['target']} | {row['group']} | {row['mae']:.4f} | {row['mape_percent']:.2f} | {row['r2']} | {row['mean_signed_error']:.4f} |\n"
    text += '\n'
    for target in TARGETS:
        subset = [r for r in value['compared_predictions'] if r['target'] == target and r['method'] == 'v4_joint_selection']
        maximum = max(subset, key=lambda r: abs(r['signed_percentage_error']))
        text += f"- Largest V4 absolute percentage error for {target}: {maximum['condition_id']}, {maximum['signed_percentage_error']:.2f}% signed.\n"
        batch = [r for r in value['batch_selection'] if r['target'] == target and r['method'] == 'v4_joint_selection']
        text += f"- V4 observed-mean minimum batch matches: {sum(r['match'] for r in batch)}/{len(batch)} architectures. This is secondary descriptive evidence, not optimal deployment.\n"
    text += ('\nAlexNet/VGG feature-range warnings were known before costs; extrapolation is retained, not a post-result exclusion. '
        'Comparison forecasts were likewise fixed before labels. The three-family result does not establish universal transfer, '
        'architecture-specific batch interactions, or a causal operation/memory/DVFS mechanism. Boundary observations cannot identify such causes.\n\n'
        '## Thermal/environment and provenance\n\n')
    for phase, bound in value['boundary_temperature_c'].items():
        text += f"- {phase}: {bound['min']}–{bound['max']} C; {bound['available_count']} available / {bound['unavailable_count']} unavailable.\n"
    text += (f"\nAll 27 before-warm-up gates passed <=58 C including after settling. The threshold is an admission rule, not a measured-interval limit. "
        f"Measured windows total {value['total_measured_wall_s']/60:.2f} min; actual passive cooldown totals {value['total_actual_cooldown_s']/60:.2f} min. "
        'Those totals omit other lifecycle work and are not campaign wall duration. Registered host signatures match development; historical pooling/bridge '
        'drift limitations remain. Case/cooler and application closure are owner statements. Ambient/fan policy, throttling, physical calibration '
        'and total estimator timing uncertainty remain unknown. Frequency/utilization are boundary observations, not interval averages.\n\n'
        '## Preserved outcome and reproducibility\n\n'
        'This completes the declared prospective cost test: retain the full outcome even if any method is worse than a reference. '
        'No new feature, alpha, family partition, polynomial term, model replacement, correction, selected repeat or rerun is introduced. '
        'Frozen V3, V4 fits, original-null forecasts, previous raw records and Word v10 remain unchanged. Any later learning from these costs '
        'is a separate version requiring a new untouched test set. Twenty main architectures/60 conditions/180 runs are now retained, '
        'plus 27 separate diagnostic bridge runs; bridge controls never become training rows.\n\n'
        'Reproduce without collection or fitting:\n\n```bash\n.venv/bin/python scripts/analyze_pi_v4_prospective.py\n```\n'
        'Existing differing outputs cannot be overwritten; immutable test sources and exact saved predictions are reused.\n')
    return text


def write_outputs(value: dict, output: Path, *, root: Path = ROOT) -> None:
    output, root = output.resolve(), root.resolve()
    require(any(output.is_relative_to(root / p) for p in ('docs/analysis', 'artifacts/analysis')) and
        not any((root / p).resolve().is_relative_to(output) for p in value['source_hashes']), 'Unsafe evaluation output location')
    payloads = {'evaluation.json': json.dumps(value, indent=2, allow_nan=False) + '\n', 'REPORT.md': report_text(value)}
    import io
    for name, rows in (('runs.csv', value['runs']), ('comparisons.csv', value['compared_predictions']),
        ('metrics.csv', value['metrics']), ('batch_selection.csv', value['batch_selection'])):
        stream = io.StringIO(newline=''); writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)
        payloads[name] = stream.getvalue()
    for name, text in payloads.items():
        path = output / name
        require(not path.exists() or path.read_bytes() == text.encode(), 'Existing evaluation differs: ' + str(path))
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
        value = analyze(args.summary); write_outputs(value, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'V4 test evaluation stopped: {error}\n')
    print(json.dumps({'status': value['status'], 'counts': value['counts'], 'report': str(args.output.resolve() / 'REPORT.md'),
        'pooled_metrics': [r for r in value['metrics'] if r['scope'] == 'pooled'], 'refitting_performed': False}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
