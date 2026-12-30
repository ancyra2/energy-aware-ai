"""Audit operator results and score sealed predictions; no fitting or inference."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics

from run_unseen_pi_validation import check, ROOT, OUTPUT as REGISTRATION_DIR
from energy_benchmark.benchmark.energy_campaign import aggregate
from evaluate_pi_prediction import scores

TARGETS = ('estimated_energy_per_image_j', 'pipeline_ms_per_image')
FAMILIES = {'densenet121': 'densenet', 'regnet_y_400mf': 'regnet', 'squeezenet1_1': 'squeezenet'}


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def describe(values: list[float]) -> dict:
    require(len(values) == 3 and all(math.isfinite(v) and v > 0 for v in values),
            'Expected three finite positive repeat values')
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    return {'values': values, 'mean': mean, 'sample_sd': sd, 'cv_percent': 100 * sd / mean}


def derive_conditions(runs: list[dict]) -> list[dict]:
    """Average per-run wall ms/image, never invert averaged throughput."""
    expected = {(m,b,r) for m in FAMILIES for b in (1,2,4) for r in (1,2,3)}
    require(len(runs) == 27 and {(r['model'],r['batch_size'],r['round']) for r in runs} == expected,
            'Expected all 27 unique model/batch/round attempts')
    require(len({r['run_id'] for r in runs}) == 27, 'Duplicate run ID')
    conditions = []
    for model, family in FAMILIES.items():
        for batch in (1,2,4):
            group = sorted((r for r in runs if r['model'] == model and r['batch_size'] == batch), key=lambda r:r['round'])
            require(all(r['measured_images'] == 300 for r in group), 'Image denominator changed')
            conditions.append({'condition_id': f'{model}:b{batch}', 'model': model, 'family': family,
                               'batch_size': batch, 'repeat_count': 3, 'run_ids': [r['run_id'] for r in group],
                               'estimated_energy_per_image_j': describe([r['estimated_energy_per_image_j'] for r in group]),
                               'pipeline_ms_per_image': describe([1000*r['wall_clock_measured_duration_s']/r['measured_images'] for r in group]),
                               'mean_batch_latency_ms': describe([r['mean_latency_ms'] for r in group])})
    return conditions


def join_predictions(conditions: list[dict], predictions: list[dict]) -> list[dict]:
    by_id = {c['condition_id']: c for c in conditions}
    expected = {(c['condition_id'],t) for c in conditions for t in TARGETS}
    require(len(by_id) == 9 and len(predictions) == 18 and
            {(p['condition_id'],p['target']) for p in predictions} == expected, 'Prediction coverage mismatch')
    rows = []
    for p in predictions:
        c = by_id[p['condition_id']]
        require(p['model'] == c['model'] and p['family'] == c['family'] and p['batch_size'] == c['batch_size'],
                'Prediction identity mismatch')
        require(p['actual'] is None and math.isfinite(p['predicted']), 'Prediction was altered or is non-finite')
        actual = c[p['target']]['mean']
        rows.append({**p, 'actual': actual, 'repeat_values': c[p['target']]['values'],
                     'repeat_sample_sd': c[p['target']]['sample_sd'],
                     'repeat_cv_percent': c[p['target']]['cv_percent'],
                     'residual_predicted_minus_actual': p['predicted'] - actual,
                     'signed_percentage_error': 100 * (p['predicted']/actual - 1)})
    return rows


def evaluation(rows: list[dict]) -> dict:
    result = {}
    for target in TARGETS:
        selected = [r for r in rows if r['target'] == target]
        groups = {family: scores([r for r in selected if r['family'] == family]) for family in FAMILIES.values()}
        result[target] = {'pooled': scores(selected), 'per_family': groups,
                          'equal_family_mae': statistics.mean(s['mae'] for s in groups.values()),
                          'mean_signed_error': statistics.mean(r['predicted']-r['actual'] for r in selected),
                          'mape_percent': statistics.mean(abs(r['signed_percentage_error']) for r in selected)}
    return result


def build(summary_path: Path, output: Path) -> dict:
    require(not output.exists(), 'Output exists: preserve previous analysis')
    registered = check()  # Verify unchanged sealed forecasts, old sources and runtime registration.
    sources = {}
    def read(path):
        from energy_benchmark.measurement.observer import digest
        path = Path(path).resolve()
        sources[str(path)] = digest(path)
        return json.loads(path.read_text())
    def verify_file(path, expected):
        from energy_benchmark.measurement.observer import digest
        path = Path(path).resolve()
        require(digest(path) == expected, 'Raw artifact changed: '+str(path))
        sources[str(path)] = expected
    read(REGISTRATION_DIR/'registration.json')
    s = read(summary_path)
    campaign = read(summary_path.parent/'plan.json')
    require(campaign == registered['campaign_plan'], 'Campaign differs from registered plan')
    require(s['schedule'] == campaign['schedule'] and s['config'] == campaign['config'], 'Execution order/config mismatch')
    require(s['status'] == 'completed' and s['completed_run_count'] == 27 and
            all(s[k] == 0 for k in ('aborted_run_count','unavailable_estimate_count','not_run_count')),
            'Incomplete campaign: do not silently analyze a reduced set')
    require(len(s['attempts']) == 27, 'Missing attempts')
    predictions_document = read(ROOT/'docs/analysis/pi5-unseen-predictions-20261012/predictions.json')
    from datetime import datetime as dt
    predicted_at = dt.fromisoformat(predictions_document['created_at_utc'])
    bound = read(Path(campaign['base_plan']['paths']['binding']))
    manifest = read(Path(campaign['base_plan']['paths']['manifest']))
    panel = [r['sample_id'] for r in sorted((r for r in manifest['samples'] if r['split'] == 'test'), key=lambda r:r['split_position'])[:100]]
    checkpoints = {r['model']: r['checkpoint_sha256'] for r in predictions_document['models']}
    base = campaign['base_plan']['config']
    runs = []
    for entry, a in zip(campaign['schedule'], s['attempts'], strict=True):
        require(all(a[k] == v for k,v in entry.items()) and a['status'] == 'completed', 'Attempt schedule/status mismatch')
        detail = read(a['summary_file']); folder = Path(a['summary_file']).parent
        plan = read(folder/'plan.json')
        for filename, expected in plan['input_hashes'].items():
            require(campaign['base_plan']['input_hashes'].get(filename) == expected, 'Unregistered input')
            verify_file(filename, expected)
        expected_config = dict(base, model=entry['model'], batch_size=entry['batch_size'],
                               protocol_id=s['config']['protocol_id'], environment_label=s['config']['environment_label'])
        require(plan['config'] == detail['config'] == expected_config, 'Per-run protocol mismatch')
        for key, filename in detail['files'].items():
            verify_file(filename, detail['file_hashes'][key])
        inference = read(detail['files']['inference_json']); estimate = read(detail['files']['estimate_json'])
        observer = read(detail['files']['observer_json']); window = read(folder/'window.json')
        for raw in observer['raw_files'].values():verify_file(raw['path'], raw['sha256'])
        require(a['run_id'] == detail['run_id'] == inference['run_id'] == estimate['run_id'] == observer['run_id'] == window['run_id'], 'Run identity mismatch')
        require(detail['status'] == observer['status'] == window['status'] == 'completed', 'Run/observer/window incomplete')
        require(detail['metrics'] == a['metrics'] == estimate['metrics'] and detail['statistics'] == a['statistics'] == inference['statistics'], 'Summary differs from raw result')
        require(estimate['status'] == a['estimation_status'] == 'estimated_under_assumptions' and
                estimate['source_kind'] == a['source_kind'] == 'model_estimate' and
                estimate['local_physical_validation'] is False and a['local_physical_validation'] is False and
                estimate['policy']['timing_mode'] == a['timing_mode'] == 'nominal_write_time', 'Estimation source boundary changed')
        require(estimate['source']['raw_artifact_sha256'] == observer['raw_files']['raw.csv']['sha256'] and
                estimate['source']['binary_sha256'] == campaign['base_plan']['lock']['binary_sha256'], 'Observer source mismatch')
        meta = inference['runtime_metadata']; data = inference['dataset']; stats = inference['statistics']; batch = entry['batch_size']
        require(dt.fromisoformat(inference['started_at_utc']) > predicted_at, 'Run predates sealed forecasts')
        require(meta['model_name'] == entry['model'] and meta['checkpoint_sha256'] == checkpoints[entry['model']] and
                meta['device'] == 'cpu' and meta['dtype'] == 'float32' and meta['autocast'] is False and meta['torch_num_threads'] == 4,
                'Checkpoint/runtime mismatch')
        require(meta['config'] == {'batch_size':batch,'warmup':40//batch,'iterations':300//batch,'threads':4,'device':'cpu',
                                  'environment_label':s['config']['environment_label']} and meta['input_shape_requested'] == [batch,3,224,224], 'Inference config mismatch')
        require(all(data[k] == bound[k] for k in ('manifest_sha256','assignment_sha256','split_sha256')), 'Dataset linkage mismatch')
        require(data['panel_sample_ids'] == panel and stats['measured_images'] == 300 and stats['measured_batches'] == 300//batch,
                'Panel/workload mismatch')
        require([sample for b in inference['batches'] for sample in b['sample_ids']] == panel*3 and
                len(inference['batches']) == 300//batch and all(b['batch_size_actual'] == batch and len(b['sample_ids']) == batch for b in inference['batches']),
                'Actual panel order or batch size changed')
        require(math.isclose(sum(b['forward_latency_ns'] for b in inference['batches'])/1e9, stats['summed_inference_duration_s'], rel_tol=1e-12), 'Forward duration mismatch')
        require(window['measured_images'] == 300 and window['measured_batches'] == 300//batch and
                math.isclose((window['window_end_ns']-window['window_start_ns'])/1e9,stats['wall_clock_measured_duration_s'],rel_tol=1e-12), 'Measured window mismatch')
        require(math.isclose(estimate['metrics']['estimated_total_energy_j']/300,estimate['metrics']['estimated_energy_per_image_j'],rel_tol=1e-12), 'Energy denominator mismatch')
        snapshots = {t['phase']:t['snapshot'] for t in inference['telemetry']}
        admission = detail['cooldown_admission']['record']
        require(admission['cooldown_threshold_met'] and snapshots['before_warmup']['cpu_temperature_c'] is not None and
                snapshots['before_warmup']['cpu_temperature_c'] <= 58, 'Temperature admission violation')
        runs.append({**entry, 'run_id':a['run_id'], 'summary_file':a['summary_file'],
                     'estimated_energy_per_image_j':a['metrics']['estimated_energy_per_image_j'],
                     **{k:stats[k] for k in ('measured_images','wall_clock_measured_duration_s','mean_latency_ms','overhead_percentage')},
                     'kernel':meta['system']['kernel'], 'torch_version':meta['torch_version'], 'torchvision_version':meta['torchvision_version'],
                     'temperature_before_warmup_c':snapshots['before_warmup']['cpu_temperature_c'],
                     'temperature_after_warmup_c':snapshots['after_warmup']['cpu_temperature_c'],
                     'temperature_after_measured_c':snapshots['after_measured']['cpu_temperature_c'],
                     'governors':sorted({t['cpu_governor'] for t in snapshots.values() if t['cpu_governor'] is not None}),
                     'cooldown_admission_total_s':detail['thermal_boundaries']['post_settling_wait']['admission_total_s']})
    require(aggregate(s['attempts']) == s['conditions'], 'Published aggregation differs from repeat-level recomputation')
    conditions = derive_conditions(runs)
    compared = join_predictions(conditions, predictions_document['predictions'])
    from energy_benchmark.measurement.observer import digest
    sources[str(Path(__file__).resolve())] = digest(Path(__file__))
    report = {'schema_version':'1.0','result_type':'frozen_unseen_validation_evaluation','status':'audited',
              'created_at_utc':datetime.now(timezone.utc).isoformat(), 'source_summary':str(summary_path.resolve()),
              'predictor_lock_sha256':predictions_document['predictor_lock_sha256'], 'source_hashes':sources,
              'conditions':conditions,'compared_predictions':compared,'evaluation':evaluation(compared),
              'run_count':27,'condition_count':9,'architecture_count':3,'runs':runs,
              'local_physical_validation':False,'refitting_performed':False,
              'qualifications':['Targets: conditional software-estimated J/image and measured pipeline wall ms/image.',
                                'Nine batch conditions represent three architectures, not nine independent families.',
                                'Pooled R² can be dominated by between-family separation; per-family errors are retained.',
                                'Boundary frequency/utilization are not measured-interval time averages.',
                                'Kernel differs from original campaign; architecture transfer and environment drift are not isolated.',
                                'All repeats retained; repeat SD is descriptive, not a confidence interval.']}
    output.mkdir(parents=True)
    for name, data in [('runs.csv',runs),('comparisons.csv',compared)]:
        with (output/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader()
            writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in data)
    report['output_hashes']={p.name:digest(p) for p in output.glob('*.csv')}
    (output/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=build(args.summary,args.output)
    print(json.dumps(result['evaluation'],indent=2))
