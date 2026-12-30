"""Audit and close the completed thread diagnostic without running benchmarks."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from energy_benchmark.benchmark.operation_latency import latency_statistics
from analyze_operation_latency import describe
from run_pi_operation_thread_sensitivity import aggregate, schedule


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_run(run: dict[str, Any], planned: dict[str, Any], child: dict[str, Any],
              child_hash: str, parent_hash: str) -> dict[str, Any]:
    if any(run[k] != v for k, v in planned.items()):
        raise ValueError('Run identity mismatch')
    if child['parent_manifest_sha256'] != parent_hash or run['manifest_sha256'] != child_hash:
        raise ValueError('Manifest linkage mismatch')
    if run['status'] != 'completed' or run['config'] != child['config']:
        raise ValueError('Incomplete run or configuration mismatch')
    if run['runtime_metadata']['torch_num_threads'] != planned['threads']:
        raise ValueError('Actual thread count mismatch')
    stats = latency_statistics(run['latency_ns'])
    for key, value in stats.items():
        if abs(value - run['statistics'][key]) > 1e-8:
            raise ValueError('Raw latency/statistics mismatch: ' + key)
    if stats['summed_timed_duration_s'] < run['config']['timing']['target_timed_s']:
        raise ValueError('Accumulated timing target not reached')
    phases = {item['phase']: item['snapshot'] for item in run['telemetry']}
    temperature = phases['before_warmup']['cpu_temperature_c']
    if (run['cooldown']['cooldown_threshold_met'] is not True or temperature is None
            or temperature > run['config']['start_temp_max']):
        raise ValueError('Temperature gate failed')
    d = describe(run['latency_ns'])
    return dict(**planned, mean_us=d['mean_us'], median_us=d['median_us'], p95_us=d['p95_us'],
                call_count=d['call_count'], slow_percent=d['slow_percent'],
                first_decile_mean_us=d['first_decile_mean_us'], last_decile_mean_us=d['last_decile_mean_us'],
                temperature_before_warmup_c=temperature,
                temperature_after_measured_c=phases['after_measured']['cpu_temperature_c'],
                cooldown_duration_s=run['cooldown']['cooldown_duration_actual_s'])


def csv_file(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(source: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Output exists; preserve previous analysis')
    manifest_path, summary_path = source / 'manifest.json', source / 'summary.json'
    manifest, summary = [json.loads(p.read_text()) for p in (manifest_path, summary_path)]
    parent_hash = digest(manifest_path)
    if summary['manifest_sha256'] != parent_hash or summary['status'] != 'completed':
        raise ValueError('Incomplete campaign or manifest mismatch')
    hashes = {str(p.resolve()): digest(p) for p in (manifest_path, summary_path)}
    for filename, expected in manifest['source_hashes'].items():
        if digest(ROOT / filename) != expected:
            raise ValueError('Recorded implementation changed: ' + filename)
        hashes[str((ROOT / filename).resolve())] = expected
    order = schedule(manifest['base_config']['order_seed'])
    if len(manifest['execution_order']) != 24 or len(summary['execution_order']) != 24:
        raise ValueError('Expected all 24 attempts')
    runs, rows = [], []
    for expected, planned, attempt in zip(order, manifest['execution_order'], summary['execution_order'], strict=True):
        if any(planned[k] != v or attempt[k] != v for k, v in expected.items()) or attempt['run_id'] != planned['run_id']:
            raise ValueError('Schedule mismatch')
        run_path = source / attempt['result_file']
        child_path = run_path.parent / 'manifest.json'
        run, child = [json.loads(p.read_text()) for p in (run_path, child_path)]
        for key, value in manifest['base_config'].items():
            if key not in ('threads', 'protocol_id', 'environment_label', 'output_directory') and child['config'][key] != value:
                raise ValueError('Base settings changed: ' + key)
        rows.append(audit_run(run, planned, child, digest(child_path), parent_hash))
        runs.append(run)
        hashes.update({str(p.resolve()): digest(p) for p in (run_path, child_path)})
    recomputed = aggregate(runs)
    if any(recomputed[key] != summary[key] for key in recomputed):
        raise ValueError('Summary aggregate mismatch')
    conditions = [{k: v for k, v in row.items() if k != 'repeat_mean_latency_us'} for row in recomputed['conditions']]
    comparisons = []
    for case in ('case-01', 'case-02', 'case-05', 'case-07'):
        one, four = [next(r for r in conditions if r['case_id'] == case and r['threads'] == t) for t in (1, 4)]
        ratios = [r['latency_ratio_1_thread_over_4_threads'] for r in recomputed['paired_comparisons'] if r['case_id'] == case]
        comparisons.append(dict(case_id=case, mean_latency_1_thread_us=one['mean_latency_us'],
                                mean_latency_4_threads_us=four['mean_latency_us'],
                                cv_1_thread_percent=one['sample_cv_percent'], cv_4_threads_percent=four['sample_cv_percent'],
                                ratio_of_condition_means_1_over_4=one['mean_latency_us'] / four['mean_latency_us'],
                                paired_ratio_round_1=ratios[0], paired_ratio_round_2=ratios[1], paired_ratio_round_3=ratios[2]))
    output.mkdir(parents=True)
    csv_file(output / 'run_diagnostics.csv', rows)
    csv_file(output / 'conditions.csv', conditions)
    csv_file(output / 'paired_comparisons.csv', recomputed['paired_comparisons'])
    csv_file(output / 'comparison.csv', comparisons)
    record = dict(schema_version='1.0', result_type='operation_thread_sensitivity_closeout',
                  status='diagnostic_closed', source_hashes=hashes,
                  analysis_code_hashes={str(p.resolve()): digest(p) for p in (
                      Path(__file__), ROOT / 'scripts/analyze_operation_latency.py')},
                  run_count=len(rows), starting_temperature_min_c=min(r['temperature_before_warmup_c'] for r in rows),
                  starting_temperature_max_c=max(r['temperature_before_warmup_c'] for r in rows),
                  total_cooldown_s=sum(r['cooldown_duration_s'] for r in rows),
                  comparisons=comparisons,
                  decision='No larger operation dataset or V4 training at this stage. Preserve all historical results.',
                  limitations=['Three paired repeats per case; one shape per operation; synthetic isolated CPU calls.',
                               'Pair order balanced globally but 2:1 within each case.',
                               'Boundary telemetry cannot identify scheduler, DVFS or memory causes.',
                               'No energy inference, exclusions, optimal thread claim or CNN-protocol change.'],
                  outputs={p.name: digest(p) for p in output.iterdir()})
    (output / 'closeout.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    analyze(args.source, args.output)
