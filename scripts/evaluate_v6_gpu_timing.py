#!/usr/bin/env python3
"""Prepare seal, then run exactly the bounded offline V6 GPU timing study."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import traceback
import warnings
import numpy as np
from energy_benchmark.benchmark import v6_timing as v

ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'artifacts/analysis/v6-static-features-v1-20261103'
OUT=ROOT/'artifacts/analysis/v6-gpu-timing-v1-20261103'
PUBLIC=ROOT/'docs/analysis/v6-gpu-timing-v1-20261103'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def now():return datetime.now(timezone.utc).isoformat()


def config():
    return dict(protocol='v6-gpu-timing-bounded-v1',datasets=v.DATASETS,targets=v.TARGETS,candidates=v.matrix(),
        references=['training_median','nested_v5_procedure_small_batches_only'],v5_presets=v.reference_matrix(),
        feature_sets={k:list(x) for k,x in v.FEATURE_SETS.items()},spline_base=v.SPLINE_BASE,hybrid_base=v.HYBRID_BASE,
        physics_rate_grid=v.RATES,selection='original-unit equal-family MAE',
        ties='candidate registration order; V5 larger alpha; batch ties retained, largest executes',
        batch_tie_tolerance='absolute difference <=1e-12*max(1,abs(minimum))',
        fit_budget=dict(primary_logical=12264,primary_unique=6216,v5_logical=1168,v5_unique=592,
                        total_unique=6808,physics_rate_nnls_subfits=30192),
        cache='same candidate + exact training condition IDs within a separate dataset/target only',
        no_post_score_expansion=True,all_labels_previously_known=True,physical_energy_or_device_execution=False)


def verify_hashes(hashes):
    for name,h in hashes.items():
        if sha(ROOT/name)!=h:raise ValueError('Hash mismatch: '+name)


def prepare():
    protected=read(ROOT/'artifacts/analysis/v6-stage12-20261103/registration.json')['protected_hashes'].copy()
    for d in ('v6-stage12-20261103','v6-static-features-v1-20261103'):
        p=ROOT/'artifacts/analysis'/d/'completion.json'
        protected.update(read(p)['files']);protected[str(p.relative_to(ROOT))]=sha(p)
    verify_hashes(protected)
    if any(importlib.util.find_spec(n) is not None for n in ('sklearn','xgboost','catboost')):
        raise RuntimeError('Dependency availability differs from sealed unavailable-method assumption')
    sources=['scripts/evaluate_v6_gpu_timing.py','scripts/verify_v6_gpu_timing.py',
             'src/energy_benchmark/benchmark/v6_timing.py','tests/test_v6_timing.py','docs/V6_GPU_TIMING_V1.md',
             'artifacts/analysis/v6-static-features-v1-20261103/condition_targets.json',
             'artifacts/analysis/v6-static-features-v1-20261103/batch_features.json',
             'artifacts/analysis/v6-static-features-v1-20261103/folds.json',
             'src/energy_benchmark/benchmark/method_comparison.py','src/energy_benchmark/benchmark/v6_reproduction.py',
             'src/energy_benchmark/models/static_v6.py']
    OUT.mkdir(exist_ok=False);PUBLIC.mkdir(exist_ok=False)
    cfg=config();save(OUT/'matrix.json',cfg)
    sources.append(str((OUT/'matrix.json').relative_to(ROOT)))
    save(OUT/'registration.json',dict(created_at_utc=now(),config=cfg,protected_hashes=protected,
         sources={n:sha(ROOT/n) for n in sources},environment=dict(python=platform.python_version(),numpy=np.__version__,
         optional_boosting_libraries='unavailable',numeric_threads='caller sets OPENBLAS/OMP/MKL=1'),
         fixture_log_sha256=sha(ROOT/'artifacts/analysis/v6-timing-prefit-tests.log')))
    print(json.dumps(dict(status='sealed_before_first_fit',path=str(OUT/'registration.json'),sha256=sha(OUT/'registration.json'))),flush=True)


def load_rows():
    features={r['feature_key']:r for r in read(STAGE/'batch_features.json')['rows']};rows=[]
    for c in read(STAGE/'condition_targets.json')['conditions']:
        if c['dataset_id'] not in v.DATASETS:continue
        f=features[c['feature_key']]
        if f['checkpoint_sha256']!=c['checkpoint_sha256']:raise ValueError('Checkpoint mismatch')
        c=dict(c,features=dict(f['features']));c['features'].update(batch_is_2=int(c['batch_size']==2),batch_is_4=int(c['batch_size']==4))
        rows.append(c)
    return sorted(rows,key=lambda r:r['condition_id'])


def metric_rows(predictions):
    out=[]
    for method in sorted({p['method'] for p in predictions}):
        pp=[p for p in predictions if p['method']==method]
        scopes=[('pooled','pooled',pp)]
        scopes += [('family',g,[p for p in pp if p['family_group']==g]) for g in sorted({p['family_group'] for p in pp})]
        scopes += [('model',m,[p for p in pp if p['model']==m]) for m in sorted({p['model'] for p in pp})]
        for scope,name,rr in scopes:
            intervals=[p for p in rr if p['interval90'] is not None]
            out.append(dict(method=method,scope=scope,group=name,**v.scores(rr),
                range_violation_rows=sum(bool(p['range_violations']) for p in rr),
                interval90_coverage=float(np.mean([p['interval90'][0]<=p['actual']<=p['interval90'][1] for p in intervals])) if intervals else None,
                interval90_mean_width=float(np.mean([p['interval90'][1]-p['interval90'][0] for p in intervals])) if intervals else None,
                interval_rows=len(intervals)))
    return out


def run_study(dataset,target,allrows,manifest):
    rows=[r for r in allrows if r['dataset_id']==dataset];lookup={r['condition_id']:r for r in rows}
    directory=OUT/dataset/target;directory.mkdir(parents=True)
    active=[c for c in v.matrix() if c['status']=='available'];refs=v.reference_matrix() if dataset!='gpu_large' else []
    candidates=active+refs;cache={};fit_calls=0;hit_calls=0;predictions=[];outer=[];regrets=[]
    log=gzip.open(directory/'fits.jsonl.gz','wt');state_by_id={}
    def obtain(train,c):
        nonlocal fit_calls,hit_calls
        key=(c['id'],tuple(sorted(r['condition_id'] for r in train)));fit_calls+=1
        if key in cache:hit_calls+=1;return cache[key]
        state=v.fit(train,c,target);fid=f'fit-{len(cache)+1:05d}';state['fit_id']=fid
        log.write(json.dumps(state,allow_nan=False)+'\n');log.flush();cache[key]=state;state_by_id[fid]=state
        return state
    def tune(train,registered_inner=None):
        trials={}
        for c in candidates:
            evidence=[]
            for g,tr,te in v.folds(train):
                if registered_inner is not None:
                    expected=next(x for x in registered_inner if x['held_out_family']==g)
                    if set(expected['training_condition_ids'])!={r['condition_id'] for r in tr} or set(expected['validation_condition_ids'])!={r['condition_id'] for r in te}:
                        raise ValueError('Inner manifest mismatch')
                state=obtain(tr,c);pr=v.predict(state,te)
                mae=float(np.mean([abs(p-r['targets'][target]['mean']) for p,r in zip(pr['values'],te)]))
                evidence.append(dict(held_out_family=g,fit_id=state['fit_id'],validation_condition_ids=[r['condition_id'] for r in te],
                                     predicted=pr['values'],mae=mae))
            trials[c['id']]=dict(equal_family_mae=float(np.mean([e['mae'] for e in evidence])),inner=evidence)
        return trials
    def choices(trials):
        chosen={'nested_joint':v.select(trials,active)}
        for method in sorted({c['method'] for c in active}):chosen['nested_'+method]=v.select(trials,[c for c in active if c['method']==method])
        if refs:chosen['nested_v5_procedure']=v.select(trials,refs)
        return chosen
    try:
        for g,train,test in v.folds(rows):
            expected=next(f for f in manifest if f['held_out_family']==g)
            if set(expected['training_condition_ids'])!={r['condition_id'] for r in train} or set(expected['held_out_condition_ids'])!={r['condition_id'] for r in test}:
                raise ValueError('Outer manifest mismatch')
            trials=tune(train,expected['inner']);chosen=choices(trials)
            states={c['id']:obtain(train,c) for c in candidates}
            aliases={c['id']:c for c in active};aliases.update(chosen)
            group_predictions=[]
            for method,c in aliases.items():
                state=states[c['id']];pr=v.predict(state,test)
                for i,r in enumerate(test):
                    group_predictions.append(dict(condition_id=r['condition_id'],model=r['model'],family_group=g,batch_size=r['batch_size'],
                        method=method,candidate_id=c['id'],fit_id=state['fit_id'],actual=r['targets'][target]['mean'],predicted=pr['values'][i],
                        range_violations=pr['range_violations'][i],interval90=pr['interval90'][i] if pr['interval90'] else None,
                        gp_variance_roundoff=pr['gp_variance_roundoff']))
            median=float(np.median([r['targets'][target]['mean'] for r in train]))
            for r in test:group_predictions.append(dict(condition_id=r['condition_id'],model=r['model'],family_group=g,batch_size=r['batch_size'],method='training_median',candidate_id=None,fit_id=None,
                actual=r['targets'][target]['mean'],predicted=median,range_violations=[],interval90=None,gp_variance_roundoff=0))
            for method in sorted({p['method'] for p in group_predictions}):
                for entry in v.regret([p for p in group_predictions if p['method']==method],train,target):regrets.append(dict(method=method,**entry))
            predictions.extend(group_predictions)
            outer.append(dict(held_out_family=g,training_condition_ids=[r['condition_id'] for r in train],
                held_out_condition_ids=[r['condition_id'] for r in test],trials=trials,
                selected={m:c['id'] for m,c in chosen.items()},outer_candidate_fit_ids={c:st['fit_id'] for c,st in states.items()}))
            print(f'{dataset} {target}: outer family {g} complete ({len(cache)} unique fits)',flush=True)
        # Final all-known-label models are separately labelled, never used in OOF metrics.
        final_trials=tune(rows);final_choices=choices(final_trials)
        final_states={c['id']:obtain(rows,c)['fit_id'] for c in candidates}
        save(directory/'final.json',dict(scope='all-known-label exploratory deployment fits; not held-out evidence',trials=final_trials,
            selected={m:c['id'] for m,c in final_choices.items()},candidate_fit_ids=final_states,
            v5_reference_status='available new target-procedure reference; only pipeline has historical V5' if refs else 'unavailable: original V5 encoding only1/2/4'))
        save(directory/'outer.json',outer);save(directory/'predictions.json',predictions);save(directory/'regret.json',regrets)
        metrics=metric_rows(predictions);save(directory/'metrics.json',metrics)
        expected_unique=37*len(candidates);expected_logical=73*len(candidates)
        if len(cache)!=expected_unique or fit_calls!=expected_logical:raise ValueError('Fit budget/context mismatch')
        counts=dict(logical_fits=fit_calls,unique_fits=len(cache),cache_hits=hit_calls,conditions=len(rows),architectures=len({r['model'] for r in rows}),
                    outer_prediction_rows=len(predictions),candidate_count=len(active),unavailable_candidates=4)
        save(directory/'counts.json',counts)
        return dict(dataset=dataset,target=target,counts=counts,pooled_metrics=[m for m in metrics if m['scope']=='pooled'],
                    final_selected={m:c['id'] for m,c in final_choices.items()})
    finally:log.close()


def run():
    warnings.simplefilter('error')
    reg=read(OUT/'registration.json');verify_hashes(reg['sources']);verify_hashes(reg['protected_hashes'])
    if json.dumps(reg['config'],sort_keys=True)!=json.dumps(config(),sort_keys=True):raise ValueError('Configuration differs from seal')
    with (OUT/'run-claim.json').open('x') as f:json.dump(dict(started_at_utc=now(),registration_sha256=sha(OUT/'registration.json')),f)
    studies=[]
    try:
        rows=load_rows();folds=read(STAGE/'folds.json')['primary_datasets']
        for dataset in v.DATASETS:
            for target in v.TARGETS:
                studies.append(run_study(dataset,target,rows,folds[dataset]));save(OUT/'progress.json',studies)
        verify_hashes(reg['protected_hashes']);verify_hashes(reg['sources'])
        save(OUT/'summary.json',dict(status='fits_complete_independent_verification_pending',studies=studies,
            total_unique_fits=sum(s['counts']['unique_fits'] for s in studies),total_logical_fits=sum(s['counts']['logical_fits'] for s in studies),
            no_energy_fits=True,no_device_access=True,software_installed=False,finished_at_utc=now()))
        print(json.dumps(dict(status='fits_complete',summary=str(OUT/'summary.json'))),flush=True)
    except BaseException:
        save(OUT/'failure.json',dict(at_utc=now(),traceback=traceback.format_exc(),completed_studies=len(studies),no_automatic_retry=True))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');a=parser.parse_args()
    if a.prepare==a.run:parser.error('Choose exactly --prepare or --run')
    prepare() if a.prepare else run()
