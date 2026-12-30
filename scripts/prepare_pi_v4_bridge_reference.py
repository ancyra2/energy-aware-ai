"""Audit retained control runs and register historical means; never run hardware."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from energy_benchmark.benchmark.bridge_comparison import MODELS, conditions_from_runs
from prepare_pi_v4_design import digest, require, verify_protected_v3, write_new_or_identical

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = Path('artifacts/results/20261005T102251487029_energy_campaign_120245bc621b4ec9967678aa1114ffd9/summary.json')
SUMMARY_SHA256 = 'fca3b303d8e4165f440634f50b9375436201fef37af4e3cf0e5c2687cbfc8403'
PROVENANCE = Path('docs/analysis/nominal-energy-campaign-20261005/figure_provenance.json')
OUTPUT = Path('docs/analysis/pi5-v4-bridge-plan-20261014/baseline_reference.json')


def build_reference(repo: Path = ROOT) -> dict:
    from energy_benchmark.benchmark.bridge_comparison import __file__ as comparison_source
    repo = repo.resolve()
    protected = verify_protected_v3(repo)
    sources = {}
    def checked(path: Path, expected: str | None = None):
        path = path.resolve(strict=True)
        require(path.is_relative_to(repo), 'Source outside repository')
        checksum = digest(path)
        require(expected is None or checksum == expected, 'Historical input changed: ' + str(path))
        sources[str(path)] = checksum
        return json.loads(path.read_text())
    provenance = checked(repo / PROVENANCE)
    require(provenance['source_hashes'][str(SUMMARY)] == SUMMARY_SHA256, 'Unknown historical campaign')
    summary = checked(repo / SUMMARY, SUMMARY_SHA256)
    plan = checked((repo / SUMMARY).parent / 'plan.json')
    require(summary['status'] == 'completed' and summary['completed_run_count'] == 72
            and all(summary[k] == 0 for k in ('aborted_run_count', 'unavailable_estimate_count', 'not_run_count')),
            'Historical campaign is incomplete')
    require(summary['schedule'] == plan['schedule'] and summary['config'] == plan['config']
            and len(summary['attempts']) == 72, 'Historical schedule differs')
    binding = checked(Path(plan['base_plan']['paths']['binding']))
    manifest = checked(Path(plan['base_plan']['paths']['manifest']))
    require(digest(Path(plan['base_plan']['paths']['manifest'])) == binding['manifest_sha256'], 'Bound manifest differs')
    panel = [r['sample_id'] for r in sorted((r for r in manifest['samples'] if r['split'] == 'test'),
                                           key=lambda r: r['split_position'])[:100]]
    checkpoints = checked(Path(plan['base_plan']['paths']['checkpoint_audit']))
    checkpoint_hashes = {r['training_metadata']['model_name']: r['sha256'] for r in checkpoints['checkpoints']}
    runs = []
    for scheduled, attempt in zip(summary['schedule'], summary['attempts'], strict=True):
        require(all(attempt[k] == v for k, v in scheduled.items()) and attempt['status'] == 'completed',
                'Historical attempt differs from schedule')
        if attempt['model'] not in MODELS:
            continue
        path = Path(attempt['summary_file']).resolve()
        relative = str(path.relative_to(repo))
        detail = checked(path, provenance['source_hashes'][relative])
        raw = {}
        for name, source in detail['files'].items():
            source = Path(source).resolve()
            require(source.is_relative_to(repo) and digest(source) == detail['file_hashes'][name], 'Historical raw artifact differs')
            sources[str(source)] = detail['file_hashes'][name]
            if name.endswith('_json'):
                raw[name] = json.loads(source.read_text())
        inference, estimate, observer = (raw[k] for k in ('inference_json', 'estimate_json', 'observer_json'))
        window = checked(path.parent / 'window.json')
        for value in observer['raw_files'].values():
            source = Path(value['path']).resolve()
            require(source.is_relative_to(repo) and digest(source) == value['sha256'], 'Historical observer raw file changed')
            sources[str(source)] = value['sha256']
        require(attempt['run_id'] == detail['run_id'] == inference['run_id'] == estimate['run_id'] == observer['run_id'] == window['run_id'],
                'Historical run identity differs')
        require(detail['status'] == observer['status'] == window['status'] == 'completed'
                and estimate['status'] == 'estimated_under_assumptions'
                and estimate['source_kind'] == 'model_estimate' and estimate['local_physical_validation'] is False
                and estimate['policy']['timing_mode'] == 'nominal_write_time', 'Historical estimator boundary differs')
        require(detail['metrics'] == attempt['metrics'] == estimate['metrics']
                and detail['statistics'] == attempt['statistics'] == inference['statistics'], 'Historical summary/raw values differ')
        runtime, data, stats = inference['runtime_metadata'], inference['dataset'], inference['statistics']
        model, batch = attempt['model'], attempt['batch_size']
        require(runtime['model_name'] == model and runtime['checkpoint_sha256'] == checkpoint_hashes[model]
                and runtime['device'] == 'cpu' and runtime['dtype'] == 'float32' and runtime['autocast'] is False
                and runtime['torch_num_threads'] == 4 and runtime['system']['kernel'] == '7.0.0-1017-raspi',
                'Historical fixed-model/runtime boundary differs')
        require(runtime['config'] == {'batch_size': batch, 'warmup': 40//batch, 'iterations': 300//batch,
                'threads': 4, 'device': 'cpu', 'environment_label': summary['config']['environment_label']}, 'Historical workload differs')
        require(all(data[k] == binding[k] for k in ('manifest_sha256', 'assignment_sha256', 'split_sha256'))
                and data['panel_sample_ids'] == panel and stats['measured_images'] == 300
                and stats['measured_batches'] == 300//batch
                and [identity for b in inference['batches'] for identity in b['sample_ids']] == panel*3
                and all(b['batch_size_actual'] == batch and len(b['sample_ids']) == batch for b in inference['batches']),
                'Historical panel coverage differs')
        require(math.isclose((window['window_end_ns']-window['window_start_ns'])/1e9,
                             stats['wall_clock_measured_duration_s'], rel_tol=1e-12), 'Historical measured window differs')
        require(math.isclose(estimate['metrics']['estimated_total_energy_j']/300,
                            estimate['metrics']['estimated_energy_per_image_j'], rel_tol=1e-12), 'Historical energy denominator differs')
        runs.append({'model': model, 'batch_size': batch, 'repeat_index': attempt['repeat_index'], 'run_id': attempt['run_id'],
                     'checkpoint_sha256': runtime['checkpoint_sha256'], 'measured_images': 300,
                     'estimated_energy_per_image_j': estimate['metrics']['estimated_energy_per_image_j'],
                     'wall_clock_measured_duration_s': stats['wall_clock_measured_duration_s'],
                     'kernel': runtime['system']['kernel'], 'summary_file': str(path)})
    conditions = conditions_from_runs(runs)
    for source in (repo / 'scripts/prepare_pi_v4_bridge_reference.py', Path(comparison_source).resolve()):
        sources[str(source)] = digest(source)
    for name, expected in sources.items():
        require(digest(Path(name)) == expected, 'Historical source changed during reference preparation')
    require(verify_protected_v3(repo) == protected, 'Protected V3 changed')
    return {'schema_version': '1.0', 'result_type': 'pi_v4_environment_bridge_baseline', 'status': 'verified',
            'models': list(MODELS), 'source_campaign_summary': str(repo / SUMMARY), 'source_summary_sha256': SUMMARY_SHA256,
            'historical_kernel': '7.0.0-1017-raspi', 'conditions': conditions, 'runs': runs,
            'source_hashes': sources, 'protected_v3_source_hashes': protected,
            'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time', 'local_physical_validation': False,
            'new_cost_acquisition_performed': False,
            'notes': ['Only the 27 retained old-model control runs are summarized; all three repeats are retained.',
                      'Pipeline ms/image is mean(1000*per-run wall seconds/300), not inverse mean throughput.',
                      'The future 10% flag is descriptive, not causal, equivalence or significance evidence.',
                      'Bridge controls are diagnostic; never add them as new training rows or rescale historical targets.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args()
    reference = build_reference()
    write_new_or_identical(args.output, reference)
    print(json.dumps({'status': 'verified_historical_reference_only', 'conditions': 9, 'retained_runs': 27,
                      'reference_file': str(args.output.resolve())}, indent=2))


if __name__ == '__main__':
    main()
