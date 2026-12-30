"""Pure saved-record calculations; no inference, sensor access or fitting."""
from __future__ import annotations

from dataclasses import asdict
import math
import re
import statistics

from energy_benchmark.benchmark.statistics import summarize

TARGETS = ('conditional_estimated_energy_j_per_image', 'pipeline_ms_per_image')


def describe(values: list[float]) -> dict:
    if len(values) != 3 or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('Three finite positive repeat values are required')
    mean, sd = statistics.mean(values), statistics.stdev(values)
    return {'values': list(values), 'mean': mean, 'sample_stddev': sd, 'cv_percent': 100 * sd / mean}


def condition_means(runs: list[dict], models: tuple[str, ...]) -> list[dict]:
    """Per-run wall ms/image first, then equal-repeat arithmetic means."""
    if not models or len(set(models)) != len(models):
        raise ValueError('Expected unique registered models')
    expected = {(m, b, r) for m in models for b in (1, 2, 4) for r in (1, 2, 3)}
    if len(runs) != len(expected) or {(r['model'], r['batch_size'], r['repeat_index']) for r in runs} != expected:
        raise ValueError('Missing/extra/duplicate model-batch-repeat coverage')
    ids = []
    for row in runs:
        if any(type(row[key]) is not int for key in ('batch_size', 'repeat_index', 'measured_images')) or row['measured_images'] != 300:
            raise ValueError('Invalid actual image/batch/repeat denominator')
        if not isinstance(row['run_id'], str) or not re.fullmatch(r'[0-9a-f]{32}', row['run_id']):
            raise ValueError('Invalid saved run identity')
        if not isinstance(row['checkpoint_sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', row['checkpoint_sha256']):
            raise ValueError('Invalid checkpoint identity')
        if type(row['wall_clock_measured_duration_s']) not in (int, float):
            raise ValueError('Invalid saved wall duration')
        ids.append(row['run_id'])
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate saved run identity')
    result = []
    for model in models:
        for batch in (1, 2, 4):
            group = sorted((r for r in runs if r['model'] == model and r['batch_size'] == batch), key=lambda r: r['repeat_index'])
            if len({r['checkpoint_sha256'] for r in group}) != 1:
                raise ValueError('Checkpoint changed between repeats')
            result.append({'condition_id': f'{model}:batch={batch}', 'model': model, 'batch_size': batch,
                'checkpoint_sha256': group[0]['checkpoint_sha256'], 'repeat_count': 3,
                'run_ids': [r['run_id'] for r in group],
                TARGETS[0]: describe([r['estimated_energy_per_image_j'] for r in group]),
                TARGETS[1]: describe([1000 * r['wall_clock_measured_duration_s'] / r['measured_images'] for r in group])})
    return result


def inference_statistics(batches: list[dict], window: dict, batch_size: int) -> dict:
    """Reconstruct the existing result schema using recorded integer clocks."""
    if type(batch_size) is not int or batch_size not in (1, 2, 4) or len(batches) != 300 // batch_size:
        raise ValueError('Invalid full-batch workload')
    if any(type(window[key]) is not int for key in ('window_start_ns', 'window_end_ns', 'measured_images', 'measured_batches')):
        raise ValueError('Window fields must retain integer types')
    if window['window_start_ns'] < 0 or window['measured_images'] != 300 or window['measured_batches'] != len(batches):
        raise ValueError('Window/image denominator mismatch')
    for row in batches:
        if type(row['batch_size_actual']) is not int or row['batch_size_actual'] != batch_size or len(row['sample_ids']) != batch_size:
            raise ValueError('Actual batch size mismatch')
        if any(type(row[key]) is not int or row[key] < 0 for key in ('preparation_ns', 'transfer_ns')):
            raise ValueError('Invalid preparation/transfer nanoseconds')
    stats = asdict(summarize(tuple(r['forward_latency_ns'] for r in batches),
                            window['window_end_ns'] - window['window_start_ns'], 1))
    stats.pop('throughput_inferences_per_s')
    stats.pop('throughput_samples_per_s')
    wall, forward = stats['wall_clock_measured_duration_s'], stats['summed_inference_duration_s']
    stats.update(measured_images=300, measured_batches=len(batches),
        pipeline_batches_per_s=len(batches) / wall, pipeline_images_per_s=300 / wall,
        forward_batches_per_s=len(batches) / forward, forward_images_per_s=300 / forward,
        preparation_duration_s=sum(r['preparation_ns'] for r in batches) / 1e9,
        transfer_duration_s=sum(r['transfer_ns'] for r in batches) / 1e9)
    return stats
