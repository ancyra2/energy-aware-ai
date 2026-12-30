#!/usr/bin/env python3
"""Paired one/four-thread diagnostic; default prints a plan without execution."""
from __future__ import annotations
import argparse
import csv
from datetime import UTC, datetime
import json
import math
from pathlib import Path
import random
import statistics as st
import subprocess
import sys
from typing import Any
from uuid import uuid4

import yaml
import run_pi_latency_characterization as baseline

ROOT = baseline.ROOT
CONFIG = ROOT / 'configs/pi_operation_thread_sensitivity.yaml'
CASES = ['case-01', 'case-02', 'case-05', 'case-07']
NOTE = ('Post-pilot thread-sensitivity diagnostic, not a V4 fit or independent prediction test. '
        'Compare newly collected paired one/four-thread runs; preserve historical results. '
        'A sensitivity does not identify a scheduler, DVFS or memory mechanism. ' + baseline.NOTE)


def load(path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = yaml.safe_load(path.read_text())
    expected = {'protocol_id', 'environment_label', 'base_config', 'base_config_sha256',
                'case_ids', 'thread_counts', 'output_directory'}
    if not isinstance(config, dict) or set(config) != expected:
        raise ValueError('Thread protocol fields do not match schema')
    if config['case_ids'] != CASES or config['thread_counts'] != [1, 4] or any(
        type(x) is not int for x in config['thread_counts']
    ):
        raise ValueError('Protocol requires the four specified cases and thread counts [1, 4]')
    base_path = ROOT / config['base_config']
    if baseline.digest(base_path) != config['base_config_sha256']:
        raise ValueError('Base configuration hash mismatch')
    base, panel = baseline.load_config(base_path)
    if base['repeats'] != 3:
        raise ValueError('Thread diagnostic requires three paired rounds')
    return config, base, panel


def schedule(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    order = []
    for round_index in range(1, 4):
        cases = CASES.copy()
        rng.shuffle(cases)
        for case in cases:
            # Two AB and two BA pairs each round; flip each case in the next.
            threads = [1, 4] if (CASES.index(case) + round_index) % 2 else [4, 1]
            for pair_position, count in enumerate(threads, 1):
                order.append(dict(case_id=case, threads=count, round=round_index,
                                  repeat_index=round_index, sequence_index=len(order) + 1,
                                  pair_id=f'{case}-r{round_index}', pair_position=pair_position))
    return order


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    conditions = []
    pairs = []
    for case in CASES:
        for threads in (1, 4):
            runs = [r for r in results if r['case_id'] == case and r['threads'] == threads and r['status'] == 'completed']
            means = [r['statistics']['mean_latency_us'] for r in runs]
            conditions.append(dict(case_id=case, threads=threads, completed_repeat_count=len(means),
                                   repeat_mean_latency_us=means, mean_latency_us=st.mean(means) if means else None,
                                   sample_cv_percent=100 * st.stdev(means) / st.mean(means) if len(means) > 1 else None))
        for round_index in range(1, 4):
            runs = {r['threads']: r for r in results if r['case_id'] == case and r['round'] == round_index and r['status'] == 'completed'}
            ready = set(runs) == {1, 4}
            pairs.append(dict(case_id=case, round=round_index, complete=ready,
                              latency_ratio_1_thread_over_4_threads=(
                                  runs[1]['statistics']['mean_latency_us'] / runs[4]['statistics']['mean_latency_us']
                                  if ready else None)))
    return dict(conditions=conditions, paired_comparisons=pairs)


def campaign(path: Path, config: dict[str, Any], base: dict[str, Any], panel: dict[str, Any]) -> Path:
    directory = ROOT / config['output_directory'] / (datetime.now(UTC).strftime('%Y%m%dT%H%M%S') + '_' + uuid4().hex)
    directory.mkdir(parents=True, exist_ok=False)
    order = [{**a, 'run_id': uuid4().hex} for a in schedule(base['order_seed'])]
    sources = baseline.CODE_PATHS + [str(Path(__file__).relative_to(ROOT)), base['panel_path']]
    hashes = {p: baseline.digest(ROOT / p) for p in sources}
    hashes[str(path.resolve())] = baseline.digest(path)
    hashes[config['base_config']] = baseline.digest(ROOT / config['base_config'])
    manifest = dict(schema_version='1.0', result_type='operation_thread_sensitivity_manifest',
                    config=config, base_config=base, source_hashes=hashes, execution_order=order,
                    panel=panel, note=NOTE, started_at_utc=datetime.now(UTC).isoformat())
    baseline.save(directory / 'manifest.json', manifest)
    parent_hash = baseline.digest(directory / 'manifest.json')
    results: list[dict[str, Any]] = []

    def publish(status: str) -> None:
        summary = dict(schema_version='1.0', result_type='operation_thread_sensitivity_summary',
                       status=status, manifest_sha256=parent_hash, note=NOTE,
                       completed_run_count=sum(r['status'] == 'completed' for r in results),
                       aborted_run_count=sum(r['status'] == 'aborted' for r in results),
                       not_run_count=len(order) - len(results), **aggregate(results))
        summary['execution_order'] = [{**a, 'status': results[i]['status'] if i < len(results) else 'not_run',
                                       'reason': results[i].get('reason') if i < len(results) else None,
                                       'result_file': f"{a['run_id']}/{a['run_id']}.json" if i < len(results) else None}
                                      for i, a in enumerate(order)]
        baseline.save(directory / 'summary.json', summary)
        with (directory / 'summary.csv').open('w', newline='') as stream:
            fields = ['case_id', 'threads', 'completed_repeat_count', 'mean_latency_us', 'sample_cv_percent']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in summary['conditions']:
                writer.writerow({k: row[k] for k in fields})

    publish('running')
    timeout = base['cooldown_timeout_seconds'] + base['timing']['measured_wall_timeout_s'] + base['worker_grace_seconds']
    for attempt in order:
        run_dir = directory / attempt['run_id']
        run_dir.mkdir()
        runtime_config = {**base, 'threads': attempt['threads'], 'protocol_id': config['protocol_id'],
                          'environment_label': config['environment_label'], 'output_directory': config['output_directory']}
        child = dict(schema_version='1.0', result_type='operation_latency_manifest', config=runtime_config,
                     source_hashes=hashes, panel=panel, execution_order=[attempt],
                     parent_manifest_sha256=parent_hash, note=NOTE)
        child_path = run_dir / 'manifest.json'
        baseline.save(child_path, child)
        result_path = run_dir / f"{attempt['run_id']}.json"
        failure = None
        print(f"Thread diagnostic {attempt['sequence_index']}/24: {attempt['case_id']} "
              f"threads={attempt['threads']} round={attempt['round']}", file=sys.stderr, flush=True)
        try:
            with (run_dir / 'worker.log').open('w') as log:
                completed = subprocess.run([sys.executable, str(ROOT / 'scripts/run_pi_latency_characterization.py'),
                                            '--worker-manifest', str(child_path), '--sequence', '1'],
                                           stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
            if completed.returncode:
                failure = f'Worker exited with status {completed.returncode}'
        except (subprocess.TimeoutExpired, KeyboardInterrupt, OSError) as exc:
            failure = f'{type(exc).__name__}: {exc}'
        try:
            result = json.loads(result_path.read_text())
            if any(result[k] != v for k, v in attempt.items()):
                raise ValueError('Worker identity mismatch')
            if result['manifest_sha256'] != baseline.digest(child_path) or result['config'] != runtime_config:
                raise ValueError('Worker provenance/configuration mismatch')
            if result['status'] == 'completed' and result['runtime_metadata']['torch_num_threads'] != attempt['threads']:
                raise ValueError('Actual torch thread count differs from assigned condition')
            if result['status'] not in ('completed', 'aborted'):
                raise ValueError('Unexpected worker status')
            if result['status'] == 'completed':
                mean = result['statistics']['mean_latency_us']
                if type(mean) not in (int, float) or not math.isfinite(mean) or mean <= 0:
                    raise ValueError('Invalid worker mean latency')
                if failure:
                    raise ValueError(failure)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Preserve any malformed worker publication separately for inspection.
            if result_path.exists():
                result_path.rename(run_dir / 'invalid_worker_result.json')
            result = dict(schema_version='1.0', result_type='operation_latency_run', **attempt,
                          status='aborted', reason=failure or f'{type(exc).__name__}: {exc}')
            baseline.save(result_path, result)
        results.append(result)
        publish('running' if result['status'] == 'completed' else 'aborted')
        if result['status'] != 'completed':
            break
    publish('completed' if len(results) == len(order) and all(r['status'] == 'completed' for r in results) else 'aborted')
    return directory / 'summary.json'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    try:
        config, base, panel = load(args.config)
        if not args.run:
            print(json.dumps(dict(status='plan_only', config=config, base_config=base,
                                  execution_order=schedule(base['order_seed']), note=NOTE), indent=2))
            return 0
        path = campaign(args.config, config, base, panel)
        summary = json.loads(path.read_text())
        print(json.dumps(dict(summary_file=str(path), **{k: summary[k] for k in (
            'status', 'completed_run_count', 'aborted_run_count', 'not_run_count')}), indent=2))
        return 0 if summary['status'] == 'completed' else 1
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
