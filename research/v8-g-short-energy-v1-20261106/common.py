"""Saved new-G SHORT records, no hardware access or framework import."""
from pathlib import Path
import gzip
import hashlib
import importlib.util
import json
import math
import statistics as st
import numpy as np
from energy_benchmark.benchmark import v6_timing as timing
from energy_benchmark.benchmark import v7_energy as metric_helpers

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT/'artifacts/analysis/v8-g-short-energy-v1-20261106'
FEATURE = ROOT/'artifacts/analysis/v8-operator-aware-v1-20261105'
DATASET = 'gpu_g_short'
BATCHES = (1, 2, 4)
ENERGY = 'gpu_device_counter_j_per_image'
TIME = 'pipeline_ms_per_image'
Q = 'counter_quotient_j_per_s'
TIME_ROUTE = 'physics_proxy_4'

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

feature_math = load_module('saved_v8_graph_math', ROOT/'research/v8-operator-aware-v1-20261105/modeling.py')

def read(path):
    return json.loads(path.read_text())

def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def verify_hashes(mapping):
    for name, digest in mapping.items():
        if sha(ROOT/name) != digest:
            raise ValueError('Changed protected input: '+name)

def pool():
    return {(r['model'], r['batch_size']): r for r in read(FEATURE/'model-batch.json')}

def features_for(cohort):
    role = 'development20' if cohort == 'historical20' else 'known_transfer6'
    rows = []
    for f in pool().values():
        if f['role'] != role or f['batch_size'] not in BATCHES:
            continue
        rows.append({**f, 'cohort': cohort, 'dataset_id': DATASET,
            'condition_id': f"{DATASET}::{f['model']}:batch={f['batch_size']}", 'features': f['v6_features'],
            'energy_fit_eligible': cohort == 'historical20'})
    assert len(rows) == (60 if cohort == 'historical20' else 18)
    return sorted(rows, key=lambda r: r['condition_id'])

def review_path(cohort):
    name = 'twenty' if cohort == 'historical20' else 'six'
    return ROOT/f'artifacts/analysis/gpu-g-short-{name}-review-v1-20261106'

def raw_dir(cohort):
    name = 'twenty' if cohort == 'historical20' else 'six'
    return ROOT/f'artifacts/diagnostics/gpu-g-short-{name}-v1-20261106'

def joined(cohort):
    rows = features_for(cohort)
    runs = read(review_path(cohort)/'runs.json')
    for row in rows:
        matches = [r for r in runs if r['job']['entry']['model'] == row['model'] and r['job']['entry']['batch_size'] == row['batch_size']]
        assert len(matches) == 3 and {r['job']['entry']['repeat_index'] for r in matches} == {1, 2, 3}
        energy, times = [], []
        for r in matches:
            outcome = read(raw_dir(cohort)/r['job']['id']/'outcome.json')
            raw = read(Path(outcome['inference_json']))
            assert raw['runtime_metadata']['checkpoint_sha256'] == row['checkpoint_sha256']
            assert raw['statistics']['measured_images'] == 300
            assert raw['runtime_metadata']['config']['batch_size'] == row['batch_size']
            energy.append(r['energy_j']/300)
            times.append(r['pipeline_s']*1000/300)
        row.update(repeat_run_ids=[r['job']['id'] for r in matches],
            targets={ENERGY: dict(values=energy, mean=st.mean(energy)), TIME: dict(values=times, mean=st.mean(times)),
                     Q: dict(mean=st.mean(energy)/(st.mean(times)/1000))},
            energy_cv_percent=100*st.stdev(energy)/st.mean(energy))
    return rows

def train_guard(rows, y):
    if not rows or len(rows) != len(y):
        raise ValueError('Empty/mismatched training rows')
    if any(r['role'] != 'development20' or r['cohort'] != 'historical20' or not r['energy_fit_eligible'] for r in rows):
        raise ValueError('Reserved/ineligible training')
    if {r['dataset_id'] for r in rows} != {DATASET} or any(r['batch_size'] not in BATCHES for r in rows):
        raise ValueError('Only new G short1/2/4; no protocol pooling')
    if not np.isfinite(y).all() or np.any(np.asarray(y) <= 0):
        raise ValueError('Positive finite target required')

def split_guard(train, test):
    for key in ('condition_id', 'model', 'family_group'):
        if {r[key] for r in train} & {r[key] for r in test}:
            raise ValueError('Split leakage: '+key)
    if {i for r in train for i in r.get('repeat_run_ids', [])} & {i for r in test for i in r.get('repeat_run_ids', [])}:
        raise ValueError('Repeat leakage')

def architecture_vector(row, group):
    values = feature_math.vector(row, group)
    if group == 'F0':
        return values[:-2]
    if group in ('F1', 'F2', 'F3'):
        return values[:2]+values[4:]
    return values[:-1]

def ood_records(train, test, group):
    features = pool()
    signatures = read(FEATURE/'operator-configurations.json')
    names = sorted({r['model'] for r in train})
    ref = feature_math.ood_reference([architecture_vector(features[n, 1], group) for n in names], [s for n in names for s in signatures[n]])
    return {r['condition_id']: dict(**feature_math.ood_check(ref, architecture_vector(features[r['model'], 1], group), signatures[r['model']]),
        batch_out_of_support=r['batch_size'] not in {t['batch_size'] for t in train}) for r in test}

def metrics(predictions):
    return metric_helpers.scoped_metrics(predictions)
