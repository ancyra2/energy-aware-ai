"""Descriptive bridge comparisons; no acquisition, correction or predictor fit."""
from __future__ import annotations

import math
import statistics

MODELS = ('resnet18', 'mobilenet_v3_small', 'convnext_tiny')
TARGETS = ('conditional_estimated_energy_j_per_image', 'pipeline_ms_per_image')
REVIEW_THRESHOLD = 0.10


def describe(values: list[float]) -> dict:
    if (len(values) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)):
        raise ValueError('Expected exactly three finite positive repeat values')
    mean, sd = statistics.mean(values), statistics.stdev(values)
    return {'values': list(values), 'mean': mean, 'sample_stddev': sd, 'cv_percent': 100 * sd / mean}


def conditions_from_runs(runs: list[dict]) -> list[dict]:
    """Wall ms/image is derived per run before averaging; all repeats retained."""
    expected = {(model, batch, repeat) for model in MODELS for batch in (1, 2, 4) for repeat in (1, 2, 3)}
    if (any(type(r['batch_size']) is not int or type(r['repeat_index']) is not int
            or not isinstance(r['run_id'], str) or not r['run_id'] for r in runs)
            or len(runs) != 27 or {(r['model'], r['batch_size'], r['repeat_index']) for r in runs} != expected
            or len({r['run_id'] for r in runs}) != 27):
        raise ValueError('Expected 27 unique registered bridge-control runs')
    rows = []
    for model in MODELS:
        for batch in (1, 2, 4):
            selected = sorted((r for r in runs if r['model'] == model and r['batch_size'] == batch),
                              key=lambda r: r['repeat_index'])
            if (any(type(r['measured_images']) is not int or r['measured_images'] != 300 for r in selected)
                    or len({r['checkpoint_sha256'] for r in selected}) != 1):
                raise ValueError('Bridge workload or checkpoint identity differs')
            rows.append({'condition_id': f'{model}:batch={batch}', 'model': model, 'batch_size': batch,
                         'checkpoint_sha256': selected[0]['checkpoint_sha256'], 'repeat_count': 3,
                         'run_ids': [r['run_id'] for r in selected],
                         TARGETS[0]: describe([r['estimated_energy_per_image_j'] for r in selected]),
                         TARGETS[1]: describe([1000 * r['wall_clock_measured_duration_s'] / r['measured_images']
                                              for r in selected])})
    return rows


def compare_conditions(historical: list[dict], current: list[dict]) -> dict:
    """Inclusive 10% workflow flag; never an equivalence or significance test."""
    expected = {f'{model}:batch={batch}' for model in MODELS for batch in (1, 2, 4)}
    def indexed(rows):
        if len(rows) != 9 or {r['condition_id'] for r in rows} != expected:
            raise ValueError('All nine matched bridge conditions are required')
        result = {}
        for row in rows:
            if (type(row['batch_size']) is not int or row['model'] not in MODELS or row['batch_size'] not in (1, 2, 4)
                    or row['condition_id'] != f"{row['model']}:batch={row['batch_size']}"
                    or type(row['repeat_count']) is not int or row['repeat_count'] != 3
                    or len(row['run_ids']) != 3 or len(set(row['run_ids'])) != 3
                    or any(not isinstance(v, str) or not v for v in row['run_ids'])):
                raise ValueError('Invalid matched condition identity/repeats')
            for target in TARGETS:
                recomputed = describe(row[target]['values'])
                if row[target] != recomputed:
                    raise ValueError('Published condition statistics differ from repeat values')
            result[row['condition_id']] = row
        return result
    old, new = indexed(historical), indexed(current)
    compared = []
    for identity in sorted(expected):
        before, after = old[identity], new[identity]
        if before['checkpoint_sha256'] != after['checkpoint_sha256']:
            raise ValueError('Bridge must use the identical old checkpoint')
        for target in TARGETS:
            previous, now = before[target]['mean'], after[target]['mean']
            signed = now - previous
            relative = abs(signed) / previous
            compared.append({'condition_id': identity, 'model': before['model'], 'batch_size': before['batch_size'],
                             'target': target, 'unit': 'conditional estimated J/image' if target == TARGETS[0] else 'pipeline ms/image',
                             'historical': before[target], 'current': after[target],
                             'historical_run_ids': before['run_ids'], 'current_run_ids': after['run_ids'],
                             'signed_difference': signed, 'absolute_difference': abs(signed),
                             'current_to_historical_ratio': now / previous,
                             'absolute_relative_difference': relative,
                             'review_flag': relative >= REVIEW_THRESHOLD})
    return {'schema_version': '1.0', 'result_type': 'pi_v4_bridge_descriptive_comparison',
            'status': 'review_required' if any(r['review_flag'] for r in compared) else 'no_threshold_flag',
            'review_threshold': REVIEW_THRESHOLD, 'comparisons': compared,
            'automatic_pooling_authorized': False, 'correction_or_rescaling_performed': False,
            'note': 'The threshold is a descriptive workflow flag, not an equivalence, causal or significance test. '
                    'Retain repeat variability and review before development collection.'}
