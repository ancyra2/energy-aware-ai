"""Independent scalar forecast checks and complete prospective coverage audit.

Read-only unless --write-report is explicitly supplied before package sealing.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

if sys.flags.optimize:
    raise RuntimeError('Run this verifier without Python optimization; assertions are required')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src')]
from energy_benchmark.models.static_v6 import architecture_features, batch_features
from energy_benchmark.models.v6_candidates import predict_candidate


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def scalar_prediction(state, features):
    p = state['physics'] if 'physics' in state else None
    baseline = None
    if p is not None:
        m = math.exp(features['ln_total_macs']) / p['medians'][0]
        q = math.exp(features['ln_amortized_proxy_bytes']) / p['medians'][1]
        shape = max(p['rate']*m, q) if p['shape'] == 'max' else p['rate']*m + q
        baseline = p['coefficients'][0] + p['coefficients'][1]*shape
        if p['inverse_overhead']:
            baseline += p['coefficients'][2] * features['inverse_batch']
    if state['candidate']['method'] == 'physics_proxy':
        return baseline
    assert state['candidate']['method'] in ('hybrid', 'ridge', 'v5_procedure')
    values = [features[k] for k in state['columns']]
    z = [(v-m)/s for v,m,s in zip(values,state['means'],state['scales'])]
    y = math.exp(state['intercept'] + sum(a*b for a,b in zip(z,state['coefficients'])))
    return y*baseline if baseline is not None else y


def verify(out, protected=True):
    reg = read(out/'registration.json')
    for n,h in {**reg['sources'], **reg['timm_source_hashes']}.items():
        assert sha(ROOT/n) == h, n
    closure = out/'completion-code-hashes.json'
    if closure.exists():
        for n,h in read(closure)['files'].items():
            assert sha(ROOT/n) == h, 'Completion source changed: '+n
    bundle = out/'frozen-v6-bundle'
    index = read(bundle/'bundle.json')
    assert sha(bundle/'bundle.json') == reg['bundle_sha256']
    models = read(out/'model-identities.json')['models']
    names = {m['model'] for m in models}
    hashes = {m['checkpoint_sha256'] for m in models}
    assert len(names) == len(hashes) == 6
    training = read(bundle/'descriptor-catalog.json')['rows']
    assert names.isdisjoint(r['model'] for r in training)
    assert hashes.isdisjoint(r['checkpoint_sha256'] for r in training)
    for record in index['models']:
        state = read(bundle/record['path'])
        assert sha(bundle/record['path']) == record['sha256']
        assert not any(any('::'+n+':' in s for n in names) for s in state['training_condition_ids'])
    descriptors = read(out/'batch-features.json')['rows']
    bykey = {r['feature_key']: r for r in descriptors}
    assert len(bykey) == len(descriptors) == 42
    architectures = read(out/'architecture-features.json')['models']
    assert {a['model'] for a in architectures} == names
    graph_nodes = 0
    for a in architectures:
        graph = read(out/'graphs'/f"{a['model']}.json")['graph']
        recalculated = architecture_features(graph, a['features']['parameter_count'], a['features']['fp32_weight_storage_bytes'])
        assert recalculated == {k:v for k,v in a.items() if k not in ('model','checkpoint_sha256')}
        graph_nodes += len(graph['nodes'])
        for b in (1,2,4,8,16,32,64):
            assert batch_features(recalculated,b) == bykey[f"{a['model']}:batch={b}"]['features']
    predictions = read(out/'predictions.json')['rows']
    assert len({r['prediction_id'] for r in predictions}) == len(predictions) == 528
    expected = {(n,ds,b,t,v) for n in names for ds,bs in index['allowed_batches'].items()
                for b in bs for t in index['targets'] for v,p in index['variants'].items()
                if any(e['dataset']==ds and e['target']==t and e['procedure']==p for e in index['models'])}
    assert {(r['model'],r['dataset'],r['batch_size'],r['target'],r['variant']) for r in predictions} == expected
    max_delta = 0.
    for r in predictions:
        assert all(r[k] is None for k in ('actual_ms_per_image','actual_ms_per_batch','actual_energy_j','actual_run_ids'))
        d = bykey[r['feature_key']]
        prediction = predict_candidate(bundle, r['dataset'], r['target'], d, r['variant'])
        assert all(r[k] == v for k,v in prediction.items())
        e = next(e for e in index['models'] if e['dataset']==r['dataset'] and e['target']==r['target'] and e['procedure']==r['procedure'])
        state = read(bundle/e['path'])
        f = dict(d['features'], batch_is_2=int(r['batch_size']==2), batch_is_4=int(r['batch_size']==4))
        independent = scalar_prediction(state,f)
        delta = abs(independent-r['predicted_ms_per_image'])
        assert math.isclose(independent,r['predicted_ms_per_image'],rel_tol=1e-12,abs_tol=1e-10)
        max_delta = max(max_delta,delta)
        assert r['predicted_ms_per_batch'] == r['predicted_ms_per_image']*r['batch_size']
        assert r['is_primary'] == (r['procedure']==index['primary_procedures'][r['dataset']])
        violations = [k for k,lo,hi in zip(state['columns'],state['raw_min'],state['raw_max']) if not lo<=f[k]<=hi]
        assert violations == r['range_violations']
    protected_count = 0
    protection = out/'protection-before.json'
    if protected and protection.exists():
        for n,h in read(protection)['files'].items():
            assert sha(ROOT/n) == h, 'Previously existing file changed: '+n
            protected_count += 1
    seal = out/'seal.json'
    if seal.exists():
        sealed = read(seal)['files']
        actual = {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}
        assert actual == set(sealed) | {'seal.json'}, 'Sealed payload file inventory differs'
        for n,h in sealed.items():
            p = (out/n).resolve()
            assert p.is_relative_to(out.resolve()) and sha(p)==h, 'Sealed payload differs: '+n
    return {'status':'passed_static_preparation_not_hardware_validation', 'models':6,
            'graph_nodes_recounted':graph_nodes, 'architecture_features':6, 'batch_descriptors':42,
            'primary_forecasts':sum(r['is_primary'] for r in predictions), 'all_frozen_forecasts':len(predictions),
            'independent_scalar_predictions':len(predictions), 'max_absolute_scalar_delta_ms_per_image':max_delta,
            'primary_forecasts_outside_training_feature_ranges':sum(r['is_primary'] and bool(r['range_violations']) for r in predictions),
            'new_models_disjoint_from_training_names_and_checkpoint_hashes':True,
            'original_v6_training_states_unchanged':True, 'actual_fields_all_null':True,
            'fitting_performed':False, 'real_cost_measurement_performed':False,
            'protected_existing_files_checked':protected_count,
            'limitation':'Leakage checks cover recorded training membership and feature inputs; no measured prospective accuracy exists yet.'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,default=ROOT/'artifacts/analysis/v6-prospective-preparation-v1-20261104')
    parser.add_argument('--write-report',action='store_true')
    args=parser.parse_args()
    result=verify(args.directory)
    if args.write_report:
        assert not (args.directory/'seal.json').exists(), 'Sealed package is read-only'
        with (args.directory/'verification.json').open('x') as f:
            json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
