#!/usr/bin/env python3
"""Intel/Pi adaptation of the immutable GPU runner; original estimators reused."""
import argparse
import importlib.util
import json
import platform
import traceback
import warnings
import numpy as np
import evaluate_v6_gpu_timing as parent

ROOT=parent.ROOT
OUT=ROOT/'artifacts/analysis/v6-cpu-timing-v1-20261103'
PUBLIC=ROOT/'docs/analysis/v6-cpu-timing-v1-20261103'
DATASETS=('intel','pi')
PARENT=ROOT/'artifacts/analysis/v6-gpu-timing-v1-20261103'
read,save,sha,now=parent.read,parent.save,parent.sha,parent.now


def config():
    c=parent.config()
    c.update(protocol='v6-cpu-timing-bounded-v1',datasets=DATASETS,
             fit_budget=dict(primary_logical=8176,primary_unique=4144,v5_logical=1168,v5_unique=592,
                             total_unique=4736,physics_rate_nnls_subfits=20128),
             parent_registration_sha256=sha(PARENT/'registration.json'),
             scope='Four separately fitted Intel/Pi forward/pipeline tasks; no GPU-to-CPU coefficient transfer')
    return c


def load_rows():
    features={r['feature_key']:r for r in read(parent.STAGE/'batch_features.json')['rows']};rows=[]
    for c in read(parent.STAGE/'condition_targets.json')['conditions']:
        if c['dataset_id'] not in DATASETS:continue
        f=features[c['feature_key']]
        if f['checkpoint_sha256']!=c['checkpoint_sha256']:raise ValueError('Checkpoint mismatch')
        c=dict(c,features=dict(f['features']));c['features'].update(batch_is_2=int(c['batch_size']==2),batch_is_4=int(c['batch_size']==4))
        rows.append(c)
    for ds in DATASETS:
        rr=[r for r in rows if r['dataset_id']==ds]
        if len(rr)!=60 or len({r['model'] for r in rr})!=20 or {r['batch_size'] for r in rr}!={1,2,4}:raise ValueError('Dataset scope mismatch')
    return sorted(rows,key=lambda r:r['condition_id'])


def prepare():
    registration=read(PARENT/'registration.json');completion=read(PARENT/'completion.json')
    protected={**registration['protected_hashes'],**registration['sources'],**completion['files']}
    for n in ('registration.json','completion.json'):protected[str((PARENT/n).relative_to(ROOT))]=sha(PARENT/n)
    parent.verify_hashes(protected)
    if any(importlib.util.find_spec(n) is not None for n in ('sklearn','xgboost','catboost')):
        raise RuntimeError('Unavailable boosting-library assumption differs')
    c=config()
    for field in ('candidates','v5_presets','feature_sets','spline_base','hybrid_base','physics_rate_grid','selection','ties','batch_tie_tolerance'):
        if json.dumps(c[field],sort_keys=True)!=json.dumps(registration['config'][field],sort_keys=True):raise ValueError('Method definition differs: '+field)
    # Versioned verifier copy changes only output directory and expected count.
    old=(ROOT/'scripts/verify_v6_gpu_timing.py').read_text()
    expected=old.replace("OUT=ROOT/'artifacts/analysis/v6-gpu-timing-v1-20261103'","OUT=ROOT/'artifacts/analysis/v6-cpu-timing-v1-20261103'").replace('assert nstates==6808','assert nstates==4736')
    if (ROOT/'scripts/verify_v6_cpu_timing.py').read_text()!=expected:raise ValueError('Independent verifier has unregistered changes')
    load_rows() # device-free scope validation, no fitting
    sources=['scripts/evaluate_v6_cpu_timing.py','scripts/verify_v6_cpu_timing.py','tests/test_v6_cpu_timing.py','docs/V6_CPU_TIMING_V1.md']
    sources += [str((parent.STAGE/(n+'.json')).relative_to(ROOT)) for n in ('condition_targets','batch_features','folds')]
    OUT.mkdir(exist_ok=False);PUBLIC.mkdir(exist_ok=False);save(OUT/'matrix.json',c)
    sources.append(str((OUT/'matrix.json').relative_to(ROOT)))
    save(OUT/'registration.json',dict(created_at_utc=now(),config=c,protected_hashes=protected,sources={n:sha(ROOT/n) for n in sources},
        environment=dict(python=platform.python_version(),numpy=np.__version__,numeric_threads=1,no_new_packages=True),
        fixture_log_sha256=sha(ROOT/'artifacts/analysis/v6-cpu-timing-prefit-tests.log')))
    print(json.dumps(dict(status='sealed_before_first_cpu_fit',registration=str(OUT/'registration.json'),sha256=sha(OUT/'registration.json'))),flush=True)


def run():
    warnings.simplefilter('error');reg=read(OUT/'registration.json')
    parent.verify_hashes(reg['sources']);parent.verify_hashes(reg['protected_hashes'])
    if json.dumps(reg['config'],sort_keys=True)!=json.dumps(config(),sort_keys=True):raise ValueError('Sealed configuration changed')
    with (OUT/'run-claim.json').open('x') as f:json.dump(dict(started_at_utc=now(),registration_sha256=sha(OUT/'registration.json')),f)
    studies=[]
    try:
        rows=load_rows();manifests=read(parent.STAGE/'folds.json')['primary_datasets']
        # Redirect only publication path in the reused module; no estimator globals change.
        parent.OUT=OUT
        for ds in DATASETS:
            for target in parent.v.TARGETS:
                studies.append(parent.run_study(ds,target,rows,manifests[ds]));save(OUT/'progress.json',studies)
        parent.verify_hashes(reg['sources']);parent.verify_hashes(reg['protected_hashes'])
        save(OUT/'summary.json',dict(status='fits_complete_independent_verification_pending',studies=studies,
            total_unique_fits=sum(s['counts']['unique_fits'] for s in studies),total_logical_fits=sum(s['counts']['logical_fits'] for s in studies),
            no_energy_fits=True,no_device_access=True,software_installed=False,finished_at_utc=now()))
        print(json.dumps(dict(status='fits_complete',summary=str(OUT/'summary.json'))),flush=True)
    except BaseException:
        save(OUT/'failure.json',dict(at_utc=now(),traceback=traceback.format_exc(),completed_studies=len(studies),no_automatic_retry=True));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.prepare==a.run:p.error('Choose exactly --prepare or --run')
    prepare() if a.prepare else run()
