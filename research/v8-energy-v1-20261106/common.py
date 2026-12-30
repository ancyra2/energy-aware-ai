"""File-only V8 energy study support; no torch, sensor or device imports."""
from pathlib import Path
import gzip
import hashlib
import importlib.util
import json
import math
import statistics as st
import numpy as np
from energy_benchmark.benchmark import v6_timing as timing
from energy_benchmark.benchmark import v7_energy as v7

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/analysis/v8-energy-v1-20261106'
FEATURE = ROOT / 'artifacts/analysis/v8-operator-aware-v1-20261105'
OLD = ROOT / 'artifacts/analysis/v7-energy-v1-20261104'
DATASETS = ('gpu_short', 'gpu_long')
ENERGY = v7.ENERGY
spec = importlib.util.spec_from_file_location('v8_feature_math', ROOT/'research/v8-operator-aware-v1-20261105/modeling.py')
feature_math = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feature_math)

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

def joined(cohort):
    features = pool()
    result = []
    for r in read(OLD/'conditions.json'):
        if r['dataset_id'] not in DATASETS or r['cohort'] != cohort:
            continue
        f = features[r['model'], r['batch_size']]
        assert f['checkpoint_sha256'] == r['checkpoint_sha256']
        assert f['family_group'] == r['family_group']
        assert all(r['features'][k] == value for k, value in f['v6_features'].items())
        assert r['energy_fit_eligible'] and r['batch_size'] in (1, 2, 4)
        result.append({**f, **r})
    return sorted(result, key=lambda r: r['condition_id'])

def split_guard(train, test):
    for key in ('condition_id', 'model', 'family_group'):
        if {r[key] for r in train} & {r[key] for r in test}:
            raise ValueError('Split leakage: '+key)
    if {i for r in train for i in r['repeat_run_ids']} & {i for r in test for i in r['repeat_run_ids']}:
        raise ValueError('Repeat leakage')

def train_guard(rows, y):
    if not rows or len(rows) != len(y):
        raise ValueError('Empty/mismatched training rows')
    if any(r['role'] != 'development20' or r['cohort'] != 'historical20' or not r['energy_fit_eligible'] for r in rows):
        raise ValueError('Ineligible training cohort')
    if len({r['dataset_id'] for r in rows}) != 1 or rows[0]['dataset_id'] not in DATASETS:
        raise ValueError('Invalid/pooled protocol')
    if any(r['batch_size'] not in (1, 2, 4) for r in rows):
        raise ValueError('Ineligible batch')
    if not np.isfinite(y).all() or np.any(np.array(y) <= 0):
        raise ValueError('Invalid energy targets')

class Archive:
    def __init__(self, dataset):
        self.states = {}
        with gzip.open(OLD/dataset/'fits.jsonl.gz', 'rt') as stream:
            for line in stream:
                state = json.loads(line)
                key = (state['target'], state['candidate']['id'], tuple(sorted(state['training_condition_ids'])))
                assert key not in self.states
                self.states[key] = state

    def get(self, rows, candidate, target=ENERGY):
        return self.states[target, candidate, tuple(sorted(r['condition_id'] for r in rows))]

def metrics(predictions):
    return v7.scoped_metrics(predictions)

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
    records = {}
    for r in test:
        result = feature_math.ood_check(ref, architecture_vector(features[r['model'], 1], group), signatures[r['model']])
        result['batch_out_of_support'] = r['batch_size'] not in {t['batch_size'] for t in train}
        records[r['condition_id']] = result
    return records
