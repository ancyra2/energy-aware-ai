"""Lossless, offline analysis exports. No execution, estimator change or fitting."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

ENERGY = 'conditional_estimated_energy_j_per_image'
TIME = 'pipeline_ms_per_image'


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


class SourceStore:
    """Verify original bytes and record portable repository-relative identities."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.hashes: dict[str, str] = {}
        self.payload_paths: set[str] = set()

    def path(self, value: str | Path) -> Path:
        path = (self.root / value).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError('Source escapes repository: ' + str(value))
        return path

    def read(self, value: str | Path, expected: str | None = None, *, payload: bool = True) -> bytes:
        path = self.path(value)
        content = path.read_bytes()
        checksum = hashlib.sha256(content).hexdigest()
        key = path.relative_to(self.root).as_posix()
        if (expected is not None and checksum != expected) or (key in self.hashes and self.hashes[key] != checksum):
            raise ValueError('Source hash changed: ' + key)
        self.hashes[key] = checksum
        if payload:
            self.payload_paths.add(key)
        return content

    def json(self, value: str | Path, expected: str | None = None) -> Any:
        def reject(token: str) -> None:
            raise ValueError('Nonfinite JSON: ' + token)
        return json.loads(self.read(value, expected), parse_constant=reject)

    def csv(self, value: str | Path) -> list[dict[str, str]]:
        return list(csv.DictReader(self.read(value).decode('utf-8').splitlines()))

    def verify_map(self, hashes: dict[str, str]) -> None:
        # Large checkpoints/images are hash-verified, not duplicated in the archive.
        for path, checksum in hashes.items():
            resolved = self.path(path)
            if digest(resolved) != checksum:
                raise ValueError('Sealed source changed: ' + path)
            self.hashes[resolved.relative_to(self.root).as_posix()] = checksum

    def archive(self, path: Path) -> int:
        """One JSONL row per original UTF-8 file, retaining exact original bytes."""
        with path.open('xb') as binary, gzip.GzipFile(fileobj=binary, mode='wb', filename='', mtime=0) as stream:
            for relative in sorted(self.payload_paths):
                data = self.read(relative, self.hashes[relative], payload=False)
                record = {'source_path': relative, 'sha256': self.hashes[relative], 'encoding': 'utf-8',
                          'original_text': data.decode('utf-8')}
                stream.write((json_text(record) + '\n').encode('utf-8'))
        return len(self.payload_paths)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        raise ValueError('Empty export: ' + str(path))
    fields = sorted({key for row in rows for key in row})
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fields, lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json_text(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
    return fields


def timestamp_ns(text: str) -> int:
    """UTC source CSV write-time location; never an internal sample boundary."""
    value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    if value.utcoffset() != timezone.utc.utcoffset(value):
        raise ValueError('Expected recorded UTC source')
    delta = value - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1000


def export_run(store: SourceStore, ledger: dict[str, str], static: dict[str, Any],
               campaign: str, *, diagnostic: bool = False) -> tuple[dict, list[dict], list[dict], list[dict]]:
    path = store.path(ledger['summary_file'])
    summary = store.json(path)
    raw = {key: store.json(p, summary['file_hashes'][key]) if key.endswith('_json')
           else store.read(p, summary['file_hashes'][key]) for key, p in summary['files'].items()}
    inference, observer, estimate = (raw[key] for key in ('inference_json', 'observer_json', 'estimate_json'))
    if any(value['run_id'] != ledger['run_id'] for value in (summary, inference, observer, estimate)):
        raise ValueError('Raw run identity mismatch')
    if (summary['status'] != 'completed' or summary['local_physical_validation'] is not False
            or summary['source_kind'] != 'model_estimate' or summary['timing_mode'] != 'nominal_write_time'):
        raise ValueError('Expected completed conditional-estimate record')
    window = store.json(path.parent / 'window.json')
    if window['run_id'] != ledger['run_id']:
        raise ValueError('Measured-window run identity mismatch')
    for info in observer['raw_files'].values():
        store.read(info['path'], info['sha256'])
    for sibling in ('plan.json',):
        if (path.parent / sibling).exists(): store.json(path.parent / sibling)
    for sibling in ('job.json', 'outcome.json', 'bridge_environment.json', 'development_environment.json', 'prospective_environment.json'):
        if (path.parent.parent / sibling).exists(): store.json(path.parent.parent / sibling)
    meta = inference['runtime_metadata']
    if meta['checkpoint_sha256'] != static['checkpoint_sha256'] or meta['model_name'] != ledger['model']:
        raise ValueError('Checkpoint/model mismatch')
    batch = int(ledger['batch_size'])
    role = 'diagnostic_bridge_only' if diagnostic else static['prediction_role']
    identity = {'run_id': ledger['run_id'], 'model': ledger['model'], 'batch_size': batch,
                'source_campaign': campaign, 'v4_role': role,
                'condition_id': f"{ledger['model']}:batch={batch}",
                'family_group_v4': static['family_group']}
    stats = inference['statistics']
    if sum(row['batch_size_actual'] for row in inference['batches']) != stats['measured_images']:
        raise ValueError('Image denominator mismatch')
    if sum(row['forward_latency_ns'] for row in inference['batches']) / 1e9 != stats['summed_inference_duration_s']:
        raise ValueError('Forward-duration sum mismatch')
    if not math.isclose(window['window_end_ns'] - window['window_start_ns'], stats['wall_clock_measured_duration_s'] * 1e9, abs_tol=.01):
        raise ValueError('Measured window differs from stored statistics')
    flat = {**identity, 'repeat_index': int(ledger['repeat_index']), 'round': int(ledger['round']),
            'sequence_index_within_campaign': int(ledger['sequence_index']), 'started_at_utc': inference['started_at_utc'],
            'checkpoint_sha256': meta['checkpoint_sha256'], 'parameter_count': meta['parameter_count'],
            'dtype': meta['dtype'], 'device': meta['device'], 'torch_num_threads': meta['torch_num_threads'],
            'torch_num_interop_threads': meta.get('torch_num_interop_threads'),
            'torch_version': meta['torch_version'], 'torchvision_version': meta['torchvision_version'],
            'input_shape_requested': meta['input_shape_requested'], 'warmup_images': summary['config']['warmup_images'],
            'config_json': summary['config'], 'runtime_metadata_json': meta,
            'training_metadata_json': inference.get('training_metadata'), 'dataset_json': inference['dataset'],
            'preprocessing_json': inference['preprocessing'], 'cooldown_json': summary.get('cooldown_admission'),
            'source_kind': summary['source_kind'], 'timing_mode': summary['timing_mode'],
            'timing_uncertainty_s': summary['timing_uncertainty_s'], 'local_physical_validation': False,
            'summary_file': path.relative_to(store.root).as_posix(),
            'inference_file': store.path(summary['files']['inference_json']).relative_to(store.root).as_posix(),
            'power_csv_file': store.path(observer['raw_files']['raw.csv']['path']).relative_to(store.root).as_posix(),
            'estimate_file': store.path(summary['files']['estimate_json']).relative_to(store.root).as_posix(),
            'window_start_monotonic_ns': window['window_start_ns'], 'window_end_monotonic_ns': window['window_end_ns'],
            'window_start_utc_epoch_ns_nominal': estimate['window']['start_ns'],
            'window_end_utc_epoch_ns_nominal': estimate['window']['end_ns'],
            'clock_alignment_json': estimate['adapter'], **meta['system'], **stats,
            ENERGY: summary['metrics']['estimated_energy_per_image_j'],
            'estimated_total_energy_j': summary['metrics']['estimated_total_energy_j'],
            'estimated_average_power_w': summary['metrics']['estimated_average_power_w'],
            TIME: 1000 * stats['wall_clock_measured_duration_s'] / stats['measured_images'],
            'amortized_forward_ms_per_image': 1000 * stats['summed_inference_duration_s'] / stats['measured_images']}
    batches = [{**identity, **row, 'source_json_path': f'batches[{index}]',
                'absolute_forward_start_ns': None, 'absolute_forward_end_ns': None,
                'absolute_timestamp_unavailable_reason': 'Only elapsed per-batch forward time was recorded'}
               for index, row in enumerate(inference['batches'])]
    power = []
    previous = None
    for index, source in enumerate(store.csv(observer['raw_files']['raw.csv']['path'])):
        location = timestamp_ns(source['Date'])
        if previous is not None and location <= previous:
            raise ValueError('Power source timestamps are not strictly increasing')
        if not math.isfinite(float(source['CPU Power'])):
            raise ValueError('Nonfinite source power')
        power.append({**identity, 'sample_index': index + 1, 'timestamp_csv_utc': source['Date'],
                      'timestamp_utc_epoch_ns_nominal': location, 'csv_timestamp_resolution_s': 1.0,
                      'in_measured_interval_nominal': estimate['window']['start_ns'] <= location <= estimate['window']['end_ns'],
                      'gap_since_previous_sample_s': None if previous is None else (location - previous) / 1e9,
                      'source_cpu_power_w': source['CPU Power'], 'source_total_power_w': source.get('Total Power'),
                      'source_gpu_power_w': source.get('GPU Power'), 'source_cpu_utilization_native': source.get('CPU Utilization'),
                      'raw_csv_row_json': source, 'source_kind': 'model_estimate', 'local_physical_validation': False})
        previous = location
    telemetry = []
    observations = [('inference.telemetry', row) for row in inference['telemetry']]
    cooldown = summary.get('cooldown_admission') or {}
    observations += [(f'summary.cooldown_admission.{key}', cooldown[key]) for key in ('before', 'final') if key in cooldown]
    post = summary.get('thermal_boundaries', {}).get('post_settling_telemetry')
    if post is not None: observations.append(('summary.thermal_boundaries.post_settling_telemetry', post))
    for index, (origin, observation) in enumerate(observations):
        telemetry.append({**identity, 'observation_index': index + 1, 'observation_origin': origin,
                          'phase': observation['phase'], **observation['snapshot'],
                          'capabilities_json': observation['capabilities'], 'observation_json': observation,
                          'is_measured_interval_time_average': False})
    return flat, batches, power, telemetry


def condition_rows(runs: list[dict], features: list[dict], models: dict[str, dict]) -> list[dict]:
    by_id = {r['condition_id']: r for r in features}
    if len(by_id) != len(features): raise ValueError('Duplicate static condition')
    result = []
    for condition_id, feature in by_id.items():
        repeats = sorted((r for r in runs if r['condition_id'] == condition_id), key=lambda r: r['repeat_index'])
        if len(repeats) != 3 or [r['repeat_index'] for r in repeats] != [1, 2, 3]:
            raise ValueError('Condition must retain three independent repeats')
        if len({r['run_id'] for r in repeats}) != 3:
            raise ValueError('Duplicate condition run identity')
        if any(r['v4_role'] == 'diagnostic_bridge_only' for r in repeats):
            raise ValueError('Bridge runs cannot enter main condition means')
        row = {**feature, 'v4_role': feature['prediction_role'], 'repeat_count': 3,
               'run_ids': [r['run_id'] for r in repeats], 'source_campaigns': sorted({r['source_campaign'] for r in repeats}),
               'kernels': sorted({r['kernel'] for r in repeats}),
               'local_accuracy': models[feature['model']]['local_accuracy'],
               'local_macro_f1': models[feature['model']]['local_macro_f1']}
        for target in (ENERGY, TIME, 'amortized_forward_ms_per_image'):
            values = [r[target] for r in repeats]
            if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError('Invalid positive condition target')
            mean = statistics.mean(values)
            row.update({target: mean, target + '_sample_sd': statistics.stdev(values),
                        target + '_cv_percent': 100 * statistics.stdev(values) / mean,
                        target + '_repeat_values': values})
        result.append(row)
    return result
