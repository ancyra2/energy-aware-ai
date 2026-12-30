"""Fresh-process, matched-work campaign of explicitly conditional energy estimates."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import signal
import statistics
from uuid import uuid4

import yaml

from energy_benchmark.benchmark import energy_run
from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario
from energy_benchmark.benchmark.image_pilot import ImagePilotOptions
from energy_benchmark.benchmark.observer_pilot import launch_worker, save
from energy_benchmark.measurement.observer import digest


def prepare(path: Path) -> dict:
    """Freeze all model identities and the existing rotated-wave schedule, read only."""
    path = path.resolve()
    c = yaml.safe_load(path.read_text())
    if not isinstance(c, dict) or set(c) != {'protocol_id', 'base_config', 'environment_label',
                                           'models', 'batch_sizes', 'repeats', 'worker_timeout_seconds'}:
        raise ValueError('Campaign YAML must contain exactly the documented keys')
    for key in ('protocol_id', 'base_config', 'environment_label'):
        if not isinstance(c[key], str) or not c[key].strip():
            raise ValueError(f'{key} must be nonempty')
    timeout = c['worker_timeout_seconds']
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('worker_timeout_seconds must be positive and finite')
    base = energy_run.prepare(path.parent / c['base_config'])
    b = base['config']
    options = ImagePilotOptions(models=tuple(c['models']), repeats=c['repeats'],
                                panel_images=b['panel_images'], panel_cycles=b['panel_cycles'])
    scenario = MultiModelBatchScenario(tuple(c['batch_sizes']), b['warmup_images'])
    schedule = scenario.plan(options)
    hashes = dict(base['input_hashes'])
    hashes[str(path)] = digest(path)
    for model in options.models:
        checkpoint = Path(base['paths']['checkpoint_root']) / model / 'best_checkpoint.pt'
        hashes[str(checkpoint)] = digest(checkpoint)
    base['input_hashes'] = hashes
    return {'schema_version': '1.0', 'result_type': 'nominal_energy_campaign_plan',
            'status': 'planned_only', 'config': c, 'base_plan': base, 'schedule': schedule,
            'attempt_count': len(schedule), 'source_kind': 'model_estimate',
            'notice': base['notice']}


def aggregate(attempts: list[dict]) -> dict:
    """Equal-run descriptive means; retain individual values and actual denominators."""
    groups = {}
    for a in attempts:
        if a['status'] != 'completed':
            continue
        groups.setdefault(f"{a['model']}/batch-{a['batch_size']}", []).append(a)
    result = {}
    for key, group in groups.items():
        latencies = [a['statistics']['mean_latency_ms'] for a in group]
        def describe(values):
            return {'values': values, 'mean': statistics.mean(values),
                    'sample_stddev': statistics.stdev(values) if len(values) > 1 else None}
        mean = statistics.mean(latencies)
        result[key] = {
            'completed_repeats': len(group), 'run_ids': [a['run_id'] for a in group],
            'measured_images': [a['statistics']['measured_images'] for a in group],
            'mean_batch_latency_ms': describe(latencies),
            'amortized_forward_ms_per_image': describe([v / a['batch_size'] for v, a in zip(latencies, group)]),
            'run_mean_latency_cv_percent': 100 * statistics.stdev(latencies) / mean if len(group) > 1 and mean else None,
            'pipeline_images_per_s': describe([a['statistics']['pipeline_images_per_s'] for a in group]),
            'estimated_energy_per_image_j': describe([a['metrics']['estimated_energy_per_image_j'] for a in group]),
            'estimated_total_energy_j': describe([a['metrics']['estimated_total_energy_j'] for a in group]),
        }
    return result


def publish(folder: Path, summary: dict) -> None:
    """Only this campaign's progress summary is replaced; raw run files are immutable."""
    summary['conditions'] = aggregate(summary['attempts'])
    summary['completed_run_count'] = sum(a['status'] == 'completed' for a in summary['attempts'])
    summary['aborted_run_count'] = sum(a['status'] == 'aborted' for a in summary['attempts'])
    summary['unavailable_estimate_count'] = sum(a['status'] == 'completed_with_unavailable_estimate' for a in summary['attempts'])
    summary['not_run_count'] = len(summary['schedule']) - len(summary['attempts'])
    temp = folder / 'summary.tmp'
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    temp.replace(folder / 'summary.json')
    fields = ['sequence_index', 'round', 'model', 'batch_size', 'repeat_index', 'run_id', 'status',
              'reason', 'estimation_status', 'estimation_reason', 'summary_file', 'source_kind', 'timing_mode', 'timing_uncertainty_s',
              'local_physical_validation', 'measured_images', 'mean_latency_ms', 'pipeline_images_per_s',
              'estimated_total_energy_j', 'estimated_energy_per_image_j']
    temp = folder / 'summary.csv.tmp'
    with temp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for a in summary['attempts']:
            writer.writerow({**a, **a.get('statistics', {}), **(a.get('metrics') or {}),
                             'source_kind': 'model_estimate', 'timing_mode': summary['timing_mode'],
                             'timing_uncertainty_s': None, 'local_physical_validation': False})
    temp.replace(folder / 'summary.csv')


def campaign(plan: dict, *, launch=launch_worker) -> dict:
    folder = Path(plan['base_plan']['paths']['output_directory']) / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '_energy_campaign_' + uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    summary = {'schema_version': '1.0', 'result_type': 'nominal_energy_campaign', 'status': 'running',
               'reason': None, 'schedule': plan['schedule'], 'attempts': [], 'config': plan['config'],
               'source_kind': 'model_estimate', 'timing_mode': plan['base_plan']['config']['timing_mode'],
               'timing_uncertainty_s': None, 'local_physical_validation': False, 'notice': plan['notice']}
    publish(folder, summary)
    for entry in plan['schedule']:
        attempt = {**entry, 'status': 'aborted', 'reason': None}
        job_dir = folder / f"attempt_{entry['sequence_index']:03d}"
        job_dir.mkdir()
        run_plan = copy.deepcopy(plan['base_plan'])
        run_plan['config'].update(model=entry['model'], batch_size=entry['batch_size'],
                                 protocol_id=plan['config']['protocol_id'],
                                 environment_label=plan['config']['environment_label'])
        run_plan['paths']['checkpoint'] = str(Path(run_plan['paths']['checkpoint_root']) / entry['model'] / 'best_checkpoint.pt')
        run_plan['paths']['output_directory'] = str(job_dir)
        job = {'plan': run_plan, 'first_attempt': entry['sequence_index'] == 1}
        save(job_dir / 'job.json', job)
        try:
            logging.info('Campaign %d/%d: %s batch=%d round=%d', entry['sequence_index'],
                         len(plan['schedule']), entry['model'], entry['batch_size'], entry['round'])
            launch(job_dir / 'job.json', plan['config']['worker_timeout_seconds'],
                   module='energy_benchmark.benchmark.energy_campaign')
            result = json.loads((job_dir / 'outcome.json').read_text())
            detail = json.loads(Path(result['summary_file']).read_text())
            attempt.update(result)
            attempt['statistics'] = detail.get('statistics', {})
            if result['status'] == 'completed':
                expected = run_plan['config']['panel_images'] * run_plan['config']['panel_cycles']
                stats = attempt['statistics']
                if stats['measured_images'] != expected or stats['measured_batches'] != expected // entry['batch_size']:
                    raise ValueError('Actual workload does not match frozen campaign')
        except (Exception, KeyboardInterrupt) as error:
            # A timed-out worker may have finished graceful cleanup and saved raw output.
            outcome = job_dir / 'outcome.json'
            if outcome.exists():
                try:
                    attempt.update(json.loads(outcome.read_text()))
                except (OSError, ValueError):
                    pass
            attempt.update(status='aborted', reason=str(error) or type(error).__name__)
        summary['attempts'].append(attempt)
        if attempt['status'] != 'completed':
            summary.update(status='aborted', reason=attempt['reason'] or attempt.get('estimation_reason'))
            publish(folder, summary)
            break
        publish(folder, summary)
    else:
        summary['status'] = 'completed'
        publish(folder, summary)
    return {'summary_file': str(folder / 'summary.json'), 'csv_file': str(folder / 'summary.csv'),
            **{k: summary[k] for k in ('status', 'reason', 'completed_run_count', 'aborted_run_count',
                                      'unavailable_estimate_count', 'not_run_count')}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=energy_run.ROOT / 'configs/energy_campaign.yaml')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    if args.worker:
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        job = json.loads(args.worker.read_text())
        result = energy_run.execute(job['plan'], first_attempt=job['first_attempt'], isolated_session=False)
        save(args.worker.parent / 'outcome.json', result)
        return 0  # Structured outcome carries failed-run reasons to the parent.
    try:
        plan = prepare(args.config)
        result = campaign(plan) if args.run else plan
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result['status'] in ('completed', 'planned_only') else 1


if __name__ == '__main__':
    raise SystemExit(main())
