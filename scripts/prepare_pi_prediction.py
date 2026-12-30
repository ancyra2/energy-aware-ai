"""Offline Pi prediction dataset v1. Standard library only; never loads models."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

FAMILIES = {
    'resnet18': 'resnet', 'resnet50': 'resnet',
    'mobilenet_v3_small': 'mobilenet_v3', 'mobilenet_v3_large': 'mobilenet_v3',
    'efficientnet_b0': 'efficientnet', 'efficientnet_b2': 'efficientnet',
    'shufflenet_v2_x1_0': 'shufflenet_v2', 'convnext_tiny': 'convnext',
}
TARGETS = ('estimated_energy_per_image_j', 'pipeline_ms_per_image')
FEATURES = ['parameter_count', 'batch_size']


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signature(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def build(summary_path: Path) -> tuple[list[dict], list[dict], dict]:
    """Validate linked records before constructing any condition means."""
    sources: dict[str, str] = {}

    def read(path: Path) -> dict:
        path = path.resolve()
        # Hash the exact bytes parsed, rather than two potentially different reads.
        raw = path.read_bytes()
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    campaign = read(summary_path)
    require(campaign['result_type'] == 'nominal_energy_campaign' and
            campaign['schema_version'] == '1.0' and campaign['status'] == 'completed',
            'Expected completed nominal campaign schema 1.0')
    attempts = campaign['attempts']
    require(len(attempts) == 72 and len(campaign['schedule']) == 72, 'Expected 72 attempts')
    rows, seen, checkpoints, invariants = [], set(), {}, set()
    for index, (attempt, scheduled) in enumerate(zip(attempts, campaign['schedule']), 1):
        require(all(attempt[k] == v for k, v in scheduled.items()), 'Schedule mismatch')
        require(attempt['sequence_index'] == index, 'Sequence mismatch')
        run_path = Path(attempt['summary_file'])
        run = read(run_path)
        inf_path, est_path = (Path(run['files'][k]) for k in ('inference_json', 'estimate_json'))
        inf, estimate = read(inf_path), read(est_path)
        run_id = run['run_id']
        require(run_id == attempt['run_id'] == estimate['run_id'] and run_id not in seen,
                'Duplicate or mismatched run identity')
        seen.add(run_id)
        require(all(x['status'] == 'completed' for x in (attempt, run, inf)), 'Incomplete run')
        require(estimate['status'] == run['estimation_status'] == attempt['estimation_status'] ==
                'estimated_under_assumptions', 'Unavailable or changed estimate status')
        for record in (campaign, attempt, run, estimate):
            require(record['source_kind'] == 'model_estimate' and
                    record['local_physical_validation'] is False, 'Estimate qualification mismatch')
        require(run['timing_mode'] == attempt['timing_mode'] == campaign['timing_mode'] ==
                estimate['policy']['timing_mode'] == 'nominal_write_time', 'Timing mode mismatch')
        meta, data, stats = inf['runtime_metadata'], inf['dataset'], inf['statistics']
        model, batch = attempt['model'], attempt['batch_size']
        require(model in FAMILIES and batch in (1, 2, 4), 'Unexpected condition')
        require(meta['model_name'] == run['config']['model'] == model and
                meta['config']['batch_size'] == run['config']['batch_size'] == batch,
                'Model/batch mismatch')
        require(meta['config']['warmup'] * batch == run['config']['warmup_images'] == 40 and
                meta['config']['iterations'] * batch == 300, 'Workload mismatch')
        require(meta['device'] == 'cpu' and meta['dtype'] == 'float32' and
                meta['torch_num_threads'] == 4 and meta['autocast'] is False and
                meta['input_shape_requested'] == [batch, 3, 224, 224], 'Runtime mismatch')
        require(stats == attempt['statistics'] == run['statistics'], 'Statistics mismatch')
        require(estimate['metrics'] == run['metrics'] == attempt['metrics'], 'Energy mismatch')
        require(stats['measured_images'] == estimate['window']['measured_images'] == 300 and
                stats['measured_batches'] == estimate['window']['measured_batches'] == 300 // batch,
                'Denominator mismatch')
        batches = inf['batches']
        require(len(batches) == 300 // batch and
                all(b['batch_size_actual'] == len(b['sample_ids']) == batch for b in batches),
                'Batch records mismatch')
        sample_ids = [sample for b in batches for sample in b['sample_ids']]
        require(len(set(sample_ids)) == 100 and sample_ids == sample_ids[:100] * 3 and
                data['panel_images'] == data['unique_measured_images'] == 100 and
                data['completed_panel_cycles'] == 3, 'Panel identity/coverage mismatch')
        params = meta['parameter_count']
        require(type(params) is int and params > 0, 'Invalid parameter count')
        identity = (meta['checkpoint_sha256'], params)
        require(len(identity[0]) == 64, 'Invalid checkpoint hash')
        require(checkpoints.setdefault(model, identity) == identity, 'Checkpoint changed within model')
        runtime = {k: v for k, v in meta.items() if k not in
                   ('config', 'model_name', 'checkpoint_sha256', 'parameter_count', 'input_shape_requested')}
        config = {k: v for k, v in run['config'].items() if k not in ('model', 'batch_size')}
        source = {k: v for k, v in estimate['source'].items() if k != 'raw_artifact_sha256'}
        common = {'runtime': runtime, 'config': config, 'preprocessing': inf['preprocessing'],
                  'dataset': {k: data[k] for k in ('manifest_sha256', 'assignment_sha256', 'split_sha256')},
                  'sample_order': signature(sample_ids), 'source': source,
                  'boundary': estimate['boundary'], 'method': estimate['method']}
        invariants.add(signature(common))
        require(len(invariants) == 1, 'Runtime, split, panel, source or protocol changed')
        wall = stats['wall_clock_measured_duration_s']
        energy = estimate['metrics']['estimated_energy_per_image_j']
        total = estimate['metrics']['estimated_total_energy_j']
        require(all(positive(v) for v in (wall, energy, total)), 'Invalid target')
        require(math.isclose(energy * 300, total, rel_tol=1e-10), 'Energy denominator mismatch')
        require(math.isclose(300 / wall, stats['pipeline_images_per_s'], rel_tol=1e-10),
                'Pipeline duration mismatch')
        rows.append({'condition_id': f'{model}:b{batch}', 'model': model, 'family': FAMILIES[model],
                     'batch_size': batch, 'parameter_count': params, 'repeat_index': attempt['repeat_index'],
                     'round': attempt['round'], 'sequence_index': index, 'run_id': run_id,
                     'inference_run_id': inf['run_id'], 'checkpoint_sha256': identity[0],
                     **common['dataset'], 'sample_order_sha256': common['sample_order'],
                     'measured_images': 300, 'measured_batches': stats['measured_batches'],
                     'wall_clock_measured_duration_s': wall, 'estimated_total_energy_j': total,
                     'estimated_energy_per_image_j': energy, 'pipeline_ms_per_image': 1000 * wall / 300,
                     'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time',
                     'local_physical_validation': False,
                     'summary_file': str(run_path), 'inference_file': str(inf_path),
                     'estimate_file': str(est_path)})
    conditions = aggregate(rows)
    manifest = {'schema_version': '1.0', 'result_type': 'pi_prediction_dataset',
                'status': 'audited_not_fitted', 'feature_columns': FEATURES,
                'feature_transform': 'natural logarithm; training-fold standardization only',
                'target_columns': list(TARGETS), 'constant_settings': common,
                'source_hashes': sources, 'folds': folds(conditions),
                'notice': 'Exploratory single-campaign analysis. Energy targets are conditional estimator labels, not physical ground truth.'}
    return rows, conditions, manifest


def aggregate(rows: list[dict]) -> list[dict]:
    result = []
    require(len(rows) == 72, 'Expected all 72 runs')
    require(len({r['run_id'] for r in rows}) == 72, 'Duplicate run')
    for model, family in FAMILIES.items():
        for batch in (1, 2, 4):
            group = [r for r in rows if r['model'] == model and r['batch_size'] == batch]
            require(len(group) == 3 and {r['repeat_index'] for r in group} == {1, 2, 3},
                    f'Incomplete repeats: {model}/batch {batch}')
            require(len({r['parameter_count'] for r in group}) == 1, 'Parameter mismatch')
            row = {'condition_id': f'{model}:b{batch}', 'model': model, 'family': family,
                   'batch_size': batch, 'parameter_count': group[0]['parameter_count'],
                   'repeat_count': 3, 'run_ids': [r['run_id'] for r in group]}
            for target in TARGETS:
                values = [r[target] for r in group]
                require(all(positive(v) for v in values), 'Invalid target')
                row[target] = statistics.mean(values)
                row[target + '_sample_sd'] = statistics.stdev(values)
            result.append(row)
    return result


def folds(conditions: list[dict]) -> list[dict]:
    return [{'held_out_family': family,
             'train_condition_ids': [r['condition_id'] for r in conditions if r['family'] != family],
             'test_condition_ids': [r['condition_id'] for r in conditions if r['family'] == family]}
            for family in dict.fromkeys(FAMILIES.values())]


def export(summary: Path, spec: Path, output: Path) -> dict:
    require(not output.exists(), 'Output directory already exists; use a new path')
    rows, conditions, manifest = build(summary)
    manifest.update(spec_path=str(spec.resolve()), spec_sha256=digest(spec),
                    script_sha256=digest(Path(__file__)), run_count=len(rows), condition_count=len(conditions))
    output.mkdir(parents=True)
    for name, records in [('runs.csv', rows), ('conditions.csv', conditions)]:
        with (output / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()}
                             for r in records)
    manifest['output_hashes'] = {p.name: digest(p) for p in sorted(output.glob('*.csv'))}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--spec', type=Path, default=Path('docs/PI5_PREDICTION_SPEC.md'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = export(args.summary, args.spec, args.output)
    print(json.dumps({k: manifest[k] for k in ('status', 'run_count', 'condition_count', 'spec_sha256')}, indent=2))


if __name__ == '__main__':
    main()
