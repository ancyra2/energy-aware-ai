"""Registered file-only new-G static modeling using immutable V6 estimators."""
import argparse
import copy
import hashlib
import json
import statistics as st
import sys
import traceback
from pathlib import Path
from types import FunctionType,SimpleNamespace
import numpy as np
import evaluate_v6_gpu_timing as legacy
from energy_benchmark.benchmark import v6_timing as v
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/analysis/gpu-g-modeling-v1-20261105'
DS='gpu_g_large';TARGETS=['gpu_device_counter_j_per_image','forward_ms_per_image','pipeline_ms_per_image']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    with p.open('x') as f:json.dump(d,f,indent=2,allow_nan=False);f.write('\n')
def verify(hashes):
    for n,h in hashes.items():assert sha(ROOT/n)==h,n

def prepare():
    OUT.mkdir(exist_ok=False)
    review=ROOT/'research/gpu-g-large-batch-review-v1-20261105/seal.json';receipt=read(review);verify(receipt['files'])
    stage=ROOT/'artifacts/analysis/v6-static-features-v1-20261103'
    verify(read(stage/'completion.json')['files'])
    features={x['feature_key']:x for x in read(stage/'batch_features.json')['rows']}
    old={ (x['model'],x['batch_size']):x for x in read(stage/'condition_targets.json')['conditions'] if x['dataset_id']=='gpu_large'}
    records=read(ROOT/'artifacts/analysis/gpu-g-large-batch-review-v1-20261105/runs.json')
    pins={str(review.relative_to(ROOT)):sha(review),**receipt['files']}
    rows=[]
    for (model,batch),template in sorted(old.items()):
        group=[x for x in records if x['job']['entry']['model']==model and x['job']['entry']['batch_size']==batch]
        assert len(group)==3
        f=features[template['feature_key']];assert f['checkpoint_sha256']==template['checkpoint_sha256']
        targets={k:[] for k in TARGETS};jobs=[]
        for x in group:
            path=ROOT/'artifacts/diagnostics/gpu-g-large-batch-v1-20261105'/x['job']['id']/'outcome.json';o=read(path)
            rawpath=Path(o['inference_json']);raw=read(rawpath)
            for p in [path,rawpath]:pins[str(p.relative_to(ROOT))]=sha(p)
            assert raw['runtime_metadata']['checkpoint_sha256']==f['checkpoint_sha256']
            assert raw['statistics']['measured_images']==12288
            targets[TARGETS[0]].append(x['energy_j']/12288)
            targets[TARGETS[1]].append(raw['statistics']['summed_inference_duration_s']*1000/12288)
            targets[TARGETS[2]].append(x['pipeline_s']*1000/12288);jobs.append(x['job']['id'])
        row=dict(condition_id=f'{DS}::{model}:batch={batch}',dataset_id=DS,model=model,batch_size=batch,
            family_group=template['family_group'],checkpoint_sha256=f['checkpoint_sha256'],features=f['features'],
            repeat_job_ids=jobs,targets={k:dict(values=vv,mean=st.mean(vv)) for k,vv in targets.items()},
            energy_scope='NVML counter labels only; not physically validated')
        rows.append(row)
    assert len(rows)==80 and len({r['family_group'] for r in rows})==8
    folds=[]
    for g,tr,te in v.folds(rows):
        inner=[dict(held_out_family=ig,training_condition_ids=[r['condition_id'] for r in itr],validation_condition_ids=[r['condition_id'] for r in ite]) for ig,itr,ite in v.folds(tr)]
        folds.append(dict(held_out_family=g,training_condition_ids=[r['condition_id'] for r in tr],held_out_condition_ids=[r['condition_id'] for r in te],inner=inner))
    save(OUT/'rows.json',rows);save(OUT/'folds.json',folds)
    paths=[HERE/'study.py',HERE/'SPEC.md',ROOT/'scripts/evaluate_v6_gpu_timing.py',stage/'batch_features.json',stage/'condition_targets.json',OUT/'rows.json',OUT/'folds.json',ROOT/'src/energy_benchmark/benchmark/v6_timing.py',ROOT/'src/energy_benchmark/benchmark/v6_reproduction.py',ROOT/'src/energy_benchmark/benchmark/method_comparison.py',ROOT/'src/energy_benchmark/models/static_v6.py']
    pins.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    save(OUT/'registration.json',dict(sources=pins,candidates=v.matrix(),targets=TARGETS,unique_fit_budget=3108,physical_validation=False,numpy=np.__version__))
    print('Registered80 conditions;3108 unique fits; no GPU work',flush=True)

def run():
    reg=read(OUT/'registration.json');verify(reg['sources'])
    save(OUT/'run-claim.json',{'registration_sha256':sha(OUT/'registration.json')})
    # Keep original functions/code untouched. Large-batch V5 encoding is unavailable.
    proxy=SimpleNamespace(**{k:getattr(v,k) for k in dir(v) if not k.startswith('__')});proxy.reference_matrix=lambda:[]
    study=FunctionType(legacy.run_study.__code__,{**legacy.run_study.__globals__,'OUT':OUT,'v':proxy},'run_study')
    rows=read(OUT/'rows.json');folds=read(OUT/'folds.json');results=[]
    try:
        for target in TARGETS:
            results.append(study(DS,target,rows,folds))
        verify(reg['sources'])
        assert sum(x['counts']['unique_fits'] for x in results)==3108
        save(OUT/'summary.json',{'studies':results,'new_GPU_runs':0,'physical_validation':False,'verification':'pending'})
    except BaseException:
        save(OUT/'failure.json',{'traceback':traceback.format_exc(),'completed_targets':len(results)});raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.prepare==a.run:p.error('Choose prepare or run')
    prepare() if a.prepare else run()
