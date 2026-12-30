"""Consolidate accepted Pi records without execution, fitting or seal changes."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

from energy_benchmark.results.reusable import (
    SourceStore, ENERGY, TIME, condition_rows, digest, export_run, json_text, write_csv,
)

ROOT = Path(__file__).resolve().parents[1]
TABLES = Path('docs/analysis/pi5-reusable-dataset-20261014')
DETAILS = Path('artifacts/analysis/pi5-reusable-dataset-v1')
MAIN = [
    ('original8', 'docs/analysis/pi5-prediction-dataset-20261005/runs.csv', 72),
    ('v3_additional3', 'docs/analysis/pi5-unseen-validation-20261012/runs.csv', 27),
    ('v4_development6', 'docs/analysis/pi5-v4-development-20261014/runs.csv', 54),
    ('v4_prospective3', 'docs/analysis/pi5-v4-prospective-20261014/runs.csv', 27),
]
STATIC = 'docs/analysis/pi5-v4-static-features-20261013/audit.json'
DEVELOPMENT = 'docs/analysis/pi5-v4-development-20261014/analysis.json'
PROSPECTIVE = 'docs/analysis/pi5-v4-prospective-20261014/evaluation.json'
SEALS = ['docs/analysis/pi5-prediction-v4-20261014/seal.json',
         'docs/analysis/pi5-v4-prospective-20261014/seal.json']
PRIOR = [
    'docs/analysis/pi5-prediction-evaluation-20261005',
    'docs/analysis/pi5-prediction-v2-20261006',
    'docs/analysis/pi5-prediction-v3-20261006',
    'docs/analysis/pi5-final-predictor-lock-20261012',
    'docs/analysis/pi5-unseen-predictions-20261012',
    'docs/analysis/pi5-unseen-validation-20261012',
    'docs/analysis/pi5-prediction-v4-20261014',
    'docs/analysis/pi5-v4-prospective-20261014',
]


def model_rows(store: SourceStore, static: dict) -> list[dict]:
    paths = {}
    old = store.json('docs/analysis/pi5-local-accuracy-pareto-20261007/results/summary.json')
    unseen = store.json('docs/analysis/pi5-unseen-local-accuracy-20261012/summary.json')
    new = store.json('docs/analysis/pi5-v4-local-accuracy-20261013/analysis.json')
    for source in (old, unseen, new): store.verify_map(source['source_hashes'])
    for row in old['rows']: paths[row['model']] = row['accuracy_file']
    for row in unseen['rows']: paths[row['model']] = row['source']
    for row in new['models']: paths[row['model']] = row['result_file']
    if set(paths) != {r['model'] for r in static['models']}: raise ValueError('Accuracy model coverage differs')
    result = []
    for s in static['models']:
        raw = store.json(paths[s['model']]); meta = raw['runtime_metadata']
        if meta['checkpoint_sha256'] != s['checkpoint_sha256'] or raw['metrics']['evaluated_images'] != 4050:
            raise ValueError('Accuracy/checkpoint mismatch')
        sibling = store.path(paths[s['model']]).with_suffix('.csv')
        if sibling.exists(): store.read(sibling)
        result.append({**s, 'v4_role': s['prediction_role'], 'local_accuracy': raw['metrics']['accuracy'],
                       'local_macro_f1': raw['metrics']['macro_f1'],
                       'accuracy_evaluated_images': raw['metrics']['evaluated_images'],
                       'accuracy_file': store.path(paths[s['model']]).relative_to(store.root).as_posix(),
                       'accuracy_run_id': raw['run_id'], 'accuracy_metrics_json': raw['metrics'],
                       'accuracy_runtime_metadata_json': meta, 'colab_comparison_json': raw['colab_comparison']})
    return result


def field_definition(name: str, table: str) -> dict:
    """Availability labels describe stored evidence, not an approved feature set."""
    unit, role, note = 'source-defined/context', 'provenance_or_configuration', ''
    if name.startswith(('ln_', 'ln1p_', 'depthwise_', 'other_grouped_', 'conv_', 'linear_', 'other_tensor_',
                        'activation_io_', 'graph_call_', 'fp32_parameter_', 'batch_is_')) or name in ('parameter_count','categories','category_counts','module_config','inputs','outputs','graph_kind','module_type','category'):
        role = 'static_descriptor_available_without_numeric_inference'
        unit = 'dimensionless' if name.startswith(('ln_', 'ln1p_')) or 'fraction' in name or name.startswith('batch_is_') else 'count/source-defined'
        note = 'Stored descriptor only; extra archived counts are not added to frozen V3/V4. IO/visits are logical elements, not physical traffic.'
        if 'mac' in name and 'fraction' not in name and not name.startswith('ln_'): unit = 'MAC/image at batch one'
        if name in ('activation_io_elements_per_image','other_tensor_visits'): unit = 'logical tensor elements per image at batch one'
        if name == 'fp32_parameter_storage_bytes': unit = 'bytes of parameter tensors; not peak RAM'
        if name == 'fp32_parameter_storage_mib': unit = 'MiB (2^20 bytes) of parameter tensors; not peak RAM'
    if name in (ENERGY, 'estimated_total_energy_j', 'estimated_average_power_w') or name.startswith(ENERGY + '_'):
        role, unit = 'energy_target_or_target_derived', 'conditional estimated J/image'
        if name == 'estimated_total_energy_j': unit = 'conditional estimated J'
        if name == 'estimated_average_power_w': unit = 'conditional estimated W'
        if name.endswith('_cv_percent'): unit = '%'
        note = 'PowerJoular nominal-write-time estimate; calibration/timing uncertainty unknown. Not a static energy predictor input.'
    if name.startswith('source_') and ('power' in name or 'utilization' in name):
        role = 'estimator_signal_not_independent_static_feature'
        unit = 'conditional estimated W' if 'power' in name else 'source-native numeric string; no conversion'
        note = 'Exact source text retained. CPU Power alone is the accepted signal; overlapping Total/GPU columns are never summed. Source utilization is not silently equated with telemetry percent.'
    if name == TIME or name.startswith(TIME + '_'):
        role, unit = 'measured_pipeline_time_target', 'ms/image'
        if name.endswith('_cv_percent'): unit = '%'
        note = 'Per-run wall time × 1000 / actual images, then equal-repeat arithmetic mean. Not forward-only time or reciprocal mean throughput.'
    if name in ('forward_latency_ns', 'preparation_ns', 'transfer_ns'):
        role, unit = 'post_execution_observation', 'ns per actual batch'
        note = 'Elapsed duration, not an absolute timestamp. Batch size >1 contains amortized shared work.'
    if name in ('local_accuracy','local_macro_f1') or name.startswith(('accuracy_', 'colab_')):
        role, unit = 'task_quality_context_not_static_cost_feature', 'source-defined; accuracy/F1 fractions'
        note = 'Full-test classification evidence; no accuracy screening or cost-model feature authorization.'
    if table.endswith('telemetry_snapshots.csv'):
        role = 'boundary_observation_not_interval_average'
        note = 'Origins may repeat a snapshot from different source envelopes; do not treat duplicate observations as independent samples. Missing values stay null/blank with capabilities/reasons.'
        if name.endswith('_c'): unit = 'degrees Celsius'
        if name.endswith('_hz'): unit = 'Hz'
        if name.endswith('_bytes'): unit = 'bytes'
        if name.endswith('_percent'): unit = '%'
    if name in ('mean_latency_ms','median_latency_ms','min_latency_ms','max_latency_ms','stddev_latency_ms','p95_latency_ms'):
        role, unit = 'post_execution_observation', 'ms per batch'
    if name.endswith('_duration_s') or name in ('wall_clock_measured_duration_s','summed_inference_duration_s','gap_since_previous_sample_s'):
        role, unit = 'post_execution_observation', 's'
    if name.endswith('_per_s'):
        role, unit = 'post_execution_observation', 'batches/s' if 'batches' in name else 'images/s'
    if name.startswith('amortized_forward_ms_per_image'):
        role, unit = 'post_execution_observation', 'ms/image, amortized batch forward duration'
        if name.endswith('_cv_percent'): unit = '%'
    if name == 'overhead_percentage':
        role, unit, note = 'post_execution_observation', '%', '(Wall − summed forward) / wall × 100; pipeline remainder, not isolated observer overhead.'
    if name == 'local_physical_validation':
        role, unit, note = 'source_qualification', 'boolean', 'False for the current conditional software energy estimates; never a task-accuracy variable.'
    if name == 'timestamp_monotonic_s': unit = 's on the recorded monotonic clock'
    if name in ('timestamp_utc','started_at_utc'): unit = 'UTC ISO-8601 timestamp'
    if name == 'csv_timestamp_resolution_s':
        role, unit, note = 'source_qualification', 's', 'CSV timestamp quantization; not a bound on all sampling/write-delay uncertainty.'
    if name.endswith('_ns') and 'latency' not in name:
        if 'epoch' in name: unit = 'ns since UTC epoch; nominal CSV write-time alignment'
        elif 'monotonic' in name: unit = 'perf_counter_ns clock location'
        if name.startswith('absolute_forward'):
            role, unit, note = 'unavailable', 'ns', 'Per-forward absolute endpoints were not recorded; never reconstruct exact timestamps from accumulated durations.'
    if name == 'in_measured_interval_nominal':
        role, unit, note = 'nominal_timing_label', 'boolean', 'Inclusive UTC window membership; interpolation may use bracketing samples outside the window. Not proof of internal sampling overlap.'
    if name in ('run_id','model','condition_id','family_group_v4','family_group','v4_role','prediction_role','source_campaign','kernels','kernel','round','repeat_index','sequence_index_within_campaign'):
        role = 'grouping_or_provenance_not_static_feature'
        note = 'Preserve architecture groups, dataset role and mixed-campaign/kernel context. No random split of related repeats/batches; bridge rows are diagnostic only.'
    return {'unit': unit, 'availability_role': role, 'note': note,
            'missing_encoding': 'empty CSV cell = null/unavailable, never numeric zero',
            'nested_encoding': 'JSON text in CSV for arrays/dictionaries; original bytes also in sources.jsonl.gz'}


def build(root: Path, tables: Path, details: Path) -> dict:
    root = root.resolve(); tables = (root / tables).resolve(); details = (root / details).resolve()
    if tables.exists() or details.exists(): raise ValueError('Choose fresh output directories; never overwrite accepted archives')
    if not tables.is_relative_to(root / 'docs/analysis') or not details.is_relative_to(root / 'artifacts/analysis'):
        raise ValueError('Expected separate derived analysis and ignored detail directories')
    store = SourceStore(root)
    for path in SEALS:
        seal = store.json(path); store.verify_map(seal['source_hashes']); store.verify_map(seal['files'])
    sys.path.insert(0, str(root / 'scripts'))
    from prepare_pi_v4_design import verify_protected_v3
    protected_before = verify_protected_v3(root)
    static = store.json(STATIC); store.verify_map(static['source_hashes'])
    graph = store.json(static['graph_artifact']['path'], static['graph_artifact']['sha256'])
    models = model_rows(store, static); by_model = {r['model']: r for r in models}
    runs, batches, power, telemetry = [], [], [], []
    for label, ledger_path, expected_count in MAIN:
        ledger = store.csv(ledger_path)
        if len(ledger) != expected_count: raise ValueError('Campaign count differs')
        for row in ledger:
            flat, b, p, t = export_run(store, row, by_model[row['model']], label)
            runs.append(flat); batches.extend(b); power.extend(p); telemetry.extend(t)
    if len(runs) != 180 or len({r['run_id'] for r in runs}) != 180: raise ValueError('Main run coverage differs')
    conditions = condition_rows(runs, static['features'], by_model)
    if len(conditions) != 60 or len(models) != 20: raise ValueError('Main architecture/condition coverage differs')
    development, test = store.json(DEVELOPMENT), store.json(PROSPECTIVE)
    expected = {r['condition_id']: r for r in development['development_rows']}
    expected.update({r['condition_id']: r for r in test['conditions']})
    for row in conditions:
        saved = expected[row['condition_id']]
        if set(row['run_ids']) != set(saved['run_ids']): raise ValueError('Source repeat identities differ')
        for target in (ENERGY, TIME):
            target_value = saved[target]['mean'] if isinstance(saved[target], dict) else saved[target]
            if not math.isclose(row[target], target_value, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Condition target differs from accepted source')
    bridge_runs, bridge_batches, bridge_power, bridge_telemetry = [], [], [], []
    bridge_ledger = store.csv('docs/analysis/pi5-v4-bridge-20261014/runs.csv')
    if len(bridge_ledger) != 27: raise ValueError('Bridge count differs')
    for row in bridge_ledger:
        flat, b, p, t = export_run(store, row, by_model[row['model']], 'v4_environment_bridge', diagnostic=True)
        bridge_runs.append(flat); bridge_batches.extend(b); bridge_power.extend(p); bridge_telemetry.extend(t)
    if {r['run_id'] for r in bridge_runs} & {r['run_id'] for r in runs}: raise ValueError('Bridge/main identity overlap')
    nodes = [{ 'model': m['model'], 'v4_role': by_model[m['model']]['v4_role'],
               'family_group_v4': by_model[m['model']]['family_group'], 'graph_node_index': index + 1, **node}
             for m in graph['models'] for index, node in enumerate(m['graph']['nodes'])]
    prior = []
    for directory in PRIOR:
        for path in sorted((root / directory).iterdir()):
            if path.suffix in ('.json', '.csv', '.md'):
                store.read(path); prior.append(path.relative_to(root).as_posix())
    tables.mkdir(parents=True); details.mkdir(parents=True)
    collections = {
        tables / 'models.csv': models, tables / 'conditions.csv': conditions, tables / 'runs.csv': runs,
        tables / 'bridge_runs.csv': bridge_runs,
        details / 'forward_batches.csv': batches, details / 'power_samples.csv': power,
        details / 'telemetry_snapshots.csv': telemetry, details / 'operation_nodes.csv': nodes,
        details / 'bridge_forward_batches.csv': bridge_batches, details / 'bridge_power_samples.csv': bridge_power,
        details / 'bridge_telemetry_snapshots.csv': bridge_telemetry,
    }
    dictionary = {'schema_version': '1.0', 'tables': {},
                  'scope': 'Data preservation only; no newly authorized predictor, feature selection or fit.'}
    file_counts = {}
    for path, rows in collections.items():
        fields = write_csv(path, rows); relative = path.relative_to(root).as_posix(); file_counts[relative] = len(rows)
        dictionary['tables'][relative] = {'row_unit': 'original record at its stated level', 'join_keys': ['model','run_id/condition_id where present'],
                                        'columns': {f: field_definition(f, path.name) for f in fields}}
    with (tables / 'data_dictionary.json').open('x') as f: f.write(json.dumps(dictionary, indent=2) + '\n')
    with (tables / 'dataset.json').open('x') as f:
        f.write(json.dumps({'schema_version': '1.0', 'models': models, 'conditions': conditions, 'runs': runs,
                            'diagnostic_bridge_runs': bridge_runs, 'detail_csv_row_counts': file_counts,
                            'source_kind': 'model_estimate', 'local_physical_validation': False,
                            'refitting_performed': False}, indent=2, allow_nan=False) + '\n')
    with (tables / 'prior_analysis_index.json').open('x') as f:
        f.write(json.dumps({'prediction_versions': ['V1','V2','V3','V4'], 'files': {p: store.hashes[p] for p in prior},
                            'note': 'Historical definitions/folds stay separate; no re-scoring or new fit.'}, indent=2) + '\n')
    payload_count = store.archive(details / 'sources.jsonl.gz')
    # Independent round trip of every lossless original UTF-8 payload.
    restored_count = 0
    with gzip.open(details / 'sources.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line); content = item['original_text'].encode(item['encoding'])
            if hashlib.sha256(content).hexdigest() != item['sha256']: raise ValueError('Archive round trip differs')
            restored_count += 1
    if payload_count != restored_count: raise ValueError('Archive coverage differs')
    if protected_before != verify_protected_v3(root): raise ValueError('Frozen V3 changed')
    for seal_path in SEALS:
        seal = store.json(seal_path); store.verify_map(seal['files'])
    counts = {'architectures': len(models), 'conditions': len(conditions), 'main_runs': len(runs),
              'development_conditions': sum(r['v4_role'] == 'development' for r in conditions),
              'prospective_conditions': sum(r['v4_role'] == 'prospective_test' for r in conditions),
              'forward_batch_records': len(batches), 'power_source_rows_whole_observer_lifecycle': len(power),
              'boundary_observations_with_source_duplicates_preserved': len(telemetry),
              'static_graph_nodes': len(nodes), 'bridge_runs_separate': len(bridge_runs),
              'lossless_source_payloads': payload_count, 'source_hashes_verified': len(store.hashes)}
    manifest = {'schema_version': '1.0', 'result_type': 'pi_reusable_analysis_dataset', 'status': 'verified_saved_records',
                'counts': counts, 'source_hashes': dict(sorted(store.hashes.items())),
                'output_hashes': {p.relative_to(root).as_posix(): digest(p) for folder in (tables,details) for p in sorted(folder.iterdir())},
                'source_kind': 'model_estimate', 'local_physical_validation': False, 'refitting_performed': False,
                'acquisition_performed': False, 'absolute_per_forward_timestamps_available': False,
                'checkpoint_and_image_payloads_copied': False, 'frozen_v3_file_count_verified': len(protected_before),
                'code_hashes': {str(Path(__file__).relative_to(root)): digest(Path(__file__)),
                               'src/energy_benchmark/results/reusable.py': digest(root/'src/energy_benchmark/results/reusable.py')},
                'file_row_counts': file_counts,
                'qualifications': ['Power is software-estimated; nominal CSV write-time resolution is one second, internal windows/delay and physical calibration unknown.',
                                   'Full observer lifecycle preserved; in-window flag is nominal only. CPU Power is the retained signal, not summed overlapping columns.',
                                   'Batch durations have no absolute per-forward endpoints. No exact energy attribution to a batch, layer or image.',
                                   'Boundary snapshots are not interval averages. Origins may duplicate one observation; retain source paths rather than averaging.',
                                   '51 known development and 9 previously prospective conditions remain labelled. Test labels are now observed; a future fitted version needs new untouched evaluation.',
                                   '20 architectures, not 180 independent architectures or 31500 independent cost training examples. Keep related batches/repeats grouped.',
                                   'Same-window energy/power/duration/utilization can reconstruct or emulate the estimator target; they are not zero-run static features.',
                                   'Historical pilots and isolated-operation diagnostics are outside the main architecture pool. Bridge rows remain diagnostic only.',
                                   'Bulk archive is under ignored artifacts/analysis; preserve an external backup as well as the Git-tracked manifests/tables.']}
    with (tables / 'manifest.json').open('x') as f: f.write(json.dumps(manifest,indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--tables', type=Path, default=TABLES)
    parser.add_argument('--details', type=Path, default=DETAILS)
    args = parser.parse_args(); value = build(ROOT, args.tables, args.details)
    print(json.dumps({'tables': str((ROOT/args.tables).resolve()), 'details': str((ROOT/args.details).resolve()),
                      'status': value['status'], 'counts': value['counts']}, indent=2))
