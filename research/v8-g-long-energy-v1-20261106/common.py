"""File-only, strict new-G adapters. No hardware or framework imports."""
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
OUT = ROOT/'artifacts/analysis/v8-g-long-energy-v1-20261106'
FEATURE = ROOT/'artifacts/analysis/v8-operator-aware-v1-20261105'
BASE = ROOT/'artifacts/analysis/gpu-g-modeling-v1-20261105'
BASE_ENERGY = BASE/'gpu_g_large/gpu_device_counter_j_per_image'
PRODUCT = ROOT/'artifacts/analysis/gpu-g-product-modeling-v1-20261105'
TRANSFER = ROOT/'artifacts/analysis/gpu-g-six-transfer-evaluation-v1-20261105'
REVIEW = ROOT/'artifacts/analysis/gpu-g-six-transfer-review-v1-20261105'
ENERGY = 'gpu_device_counter_j_per_image'
DATASET = 'gpu_g_large'
BATCHES = (8, 16, 32, 64)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

feature_math = load_module('v8_graph_math', ROOT/'research/v8-operator-aware-v1-20261105/modeling.py')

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

def join_features(row, role):
    f = pool()[row['model'], row['batch_size']]
    if f['role'] != role or f['checkpoint_sha256'] != row['checkpoint_sha256']:
        raise ValueError('Checkpoint/cohort mismatch')
    if any(row['features'][k] != v for k, v in f['v6_features'].items()):
        raise ValueError('Static feature mismatch')
    # Family spellings in all G tables are topology labels; fail if they differ.
    if f['family_group'] != row['family_group']:
        raise ValueError('Family identity mismatch')
    if row['batch_size'] not in BATCHES:
        raise ValueError('Only G large-batch long is eligible')
    return {**f, **row}

def historical_rows():
    rows = []
    for r in read(BASE/'rows.json'):
        if r['dataset_id'] != DATASET:
            raise ValueError('Wrong source protocol')
        rows.append({**join_features(r, 'development20'), 'cohort': 'historical20',
                     'energy_fit_eligible': True, 'repeat_run_ids': r['repeat_job_ids']})
    assert len(rows) == 80 and len({r['model'] for r in rows}) == 20
    return sorted(rows, key=lambda r: r['condition_id'])

def transfer_features():
    result = []
    for r in read(ROOT/'research/gpu-g-six-transfer-v1-20261105/test-features.json'):
        result.append({**join_features(r, 'known_transfer6'), 'cohort': 'additional6_retrospective',
                       'dataset_id': 'gpu_g_six', 'energy_fit_eligible': False})
    assert len(result) == 24 and len({r['model'] for r in result}) == 6
    return sorted(result, key=lambda r: r['condition_id'])

def transfer_rows():
    rows = transfer_features()
    runs = read(REVIEW/'runs.json')
    for r in rows:
        matches = [s for s in runs if s['job']['entry']['model'] == r['model'] and s['job']['entry']['batch_size'] == r['batch_size']]
        assert len(matches) == 3
        values = [s['energy_j']/12288 for s in matches]
        r.update(repeat_run_ids=[s['job']['id'] for s in matches], targets={ENERGY: dict(values=values, mean=st.mean(values))})
    return rows

def train_guard(rows, y):
    if not rows or len(rows) != len(y):
        raise ValueError('Empty/mismatched training')
    if any(r['role'] != 'development20' or r['cohort'] != 'historical20' or not r['energy_fit_eligible'] for r in rows):
        raise ValueError('Reserved/ineligible training')
    if {r['dataset_id'] for r in rows} != {DATASET}:
        raise ValueError('Only new G long training allowed; no source pooling')
    if any(r['batch_size'] not in BATCHES for r in rows):
        raise ValueError('Wrong batch protocol')
    if not np.isfinite(y).all() or np.any(np.array(y) <= 0):
        raise ValueError('Positive finite energy required')

def split_guard(train, test):
    for key in ('condition_id', 'model', 'family_group'):
        if {r[key] for r in train} & {r[key] for r in test}:
            raise ValueError('Split leakage: '+key)
    if {i for r in train for i in r['repeat_run_ids']} & {i for r in test for i in r.get('repeat_run_ids', [])}:
        raise ValueError('Repeat leakage')

class Archive:
    def __init__(self):
        self.states = {}
        with gzip.open(BASE_ENERGY/'fits.jsonl.gz', 'rt') as stream:
            for line in stream:
                s = json.loads(line)
                self.states[s['candidate']['id'], tuple(sorted(s['training_condition_ids']))] = s

    def get(self, rows, candidate):
        return self.states[candidate, tuple(sorted(r['condition_id'] for r in rows))]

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
    x = [architecture_vector(features[name, 1], group) for name in names]
    ref = feature_math.ood_reference(x, [s for name in names for s in signatures[name]])
    return {r['condition_id']: dict(**feature_math.ood_check(ref, architecture_vector(features[r['model'], 1], group), signatures[r['model']]),
        batch_out_of_support=r['batch_size'] not in {t['batch_size'] for t in train}) for r in test}

def metrics(predictions):
    return metric_helpers.scoped_metrics(predictions)
