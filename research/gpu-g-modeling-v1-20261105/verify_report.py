"""Saved-state prediction replay, isolation/selection checks and scalar metrics."""
import gzip
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path
import numpy as np
import study as s
from energy_benchmark.benchmark import v6_timing as v

def close(a,b):assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11),(a,b)
reg=s.read(s.OUT/'registration.json');s.verify(reg['sources'])
rows=s.read(s.OUT/'rows.json');by={r['condition_id']:r for r in rows};report=[];counts=Counter();batch=[]
active=[c for c in v.matrix() if c['status']=='available'];candidate={c['id']:c for c in active}
for target in s.TARGETS:
    folder=s.OUT/s.DS/target
    with gzip.open(folder/'fits.jsonl.gz','rt') as f:states={x['fit_id']:x for x in map(json.loads,f)}
    assert len(states)==1036;counts['states']+=len(states)
    preds=s.read(folder/'predictions.json');outer=s.read(folder/'outer.json')
    for fold in outer:
        train=fold['training_condition_ids'];test=fold['held_out_condition_ids']
        assert not set(train)&set(test)
        assert not {by[i]['model'] for i in train}&{by[i]['model'] for i in test}
        assert not {by[i]['family_group'] for i in train}&{by[i]['family_group'] for i in test}
        for cid,trial in fold['trials'].items():
            maes=[]
            for inner in trial['inner']:
                state=states[inner['fit_id']];ids=inner['validation_condition_ids'];tr=state['training_condition_ids']
                assert set(tr)|set(ids)==set(train) and not set(tr)&set(ids)
                assert not {by[i]['family_group'] for i in tr}&{by[i]['family_group'] for i in ids}
                values=v.predict(state,[by[i] for i in ids])['values']
                for a,b in zip(values,inner['predicted'],strict=True):close(a,b);counts['inner_predictions']+=1
                mae=st.mean(abs(a-by[i]['targets'][target]['mean']) for a,i in zip(values,ids,strict=True));close(mae,inner['mae']);maes.append(mae)
            close(st.mean(maes),trial['equal_family_mae'])
        for alias,cid in fold['selected'].items():
            eligible=active if alias=='nested_joint' else [c for c in active if c['method']==alias.removeprefix('nested_')]
            chosen=min(eligible,key=lambda c:(fold['trials'][c['id']]['equal_family_mae'],eligible.index(c)))
            assert chosen['id']==cid;counts['selections']+=1
        pp=[p for p in preds if p['family_group']==fold['held_out_family']]
        for p in pp:
            close(p['actual'],by[p['condition_id']]['targets'][target]['mean'])
            if p['fit_id'] is None:close(p['predicted'],st.median(by[i]['targets'][target]['mean'] for i in train))
            else:
                state=states[p['fit_id']];assert set(state['training_condition_ids'])==set(train)
                close(p['predicted'],v.predict(state,[by[p['condition_id']]])['values'][0])
            counts['outer_predictions']+=1
    metrics=s.read(folder/'metrics.json')
    for m in metrics:
        group=[p for p in preds if p['method']==m['method'] and (m['scope']=='pooled' or p['family_group' if m['scope']=='family' else 'model']==m['group'])]
        actual=[p['actual'] for p in group];err=[p['predicted']-p['actual'] for p in group];mean=st.mean(actual)
        close(m['mae'],st.mean(abs(e) for e in err));close(m['rmse'],math.sqrt(st.mean(e*e for e in err)))
        close(m['mape_percent'],100*st.mean(abs(e)/a for e,a in zip(err,actual)))
        den=sum((a-mean)**2 for a in actual)
        if den:close(m['r2'],1-sum(e*e for e in err)/den)
        counts['metric_rows']+=1
        if m['scope']=='pooled':report.append(dict(target=target,**m))
    regrets=s.read(folder/'regret.json')
    for method in ['nested_joint','nested_elastic_net','nested_physics_proxy','nested_hybrid']:
        rr=[r for r in regrets if r['method']==method];assert len(rr)==20
        for policy in ['predicted','always_smallest','always_largest','training_policy']:
            values=[];hits=0
            for r in rr:
                group=[p for p in preds if p['method']==method and p['model']==r['model']]
                actual={p['batch_size']:p['actual'] for p in group};chosen=r['choices'][policy];best=min(actual.values())
                regret=actual[chosen]/best-1;close(regret,r['regret'][policy]);values.append(regret*100)
                hits+=math.isclose(actual[chosen],best,rel_tol=1e-12,abs_tol=1e-12)
            batch.append(dict(target=target,method=method,policy=policy,mean_regret_percent=st.mean(values),max_regret_percent=max(values),optimal_choices=hits,total=20))
assert counts['states']==3108
s.save(s.OUT/'verification.json',{'status':'passed','checks':dict(counts),'new_GPU_runs':0,'physical_validation':False,'limits':'Saved-state replay uses existing prediction implementation; scalar metrics are independently recomputed. Not an independent solver refit.'})
s.save(s.OUT/'batch-comparison.json',batch)
lines=['# New G campaign modeling — completed offline study','','The pre-fit specification and input/source hashes were sealed before fitting. Three separate targets,28 fixed presets,80 conditions from20 architectures, eight outer family holdouts and inner family selection. All3108 unique fits completed;9 existing estimator fixtures passed. Saved-state replay checked inner/outer predictions, family/model disjointness, inner selections, scalar metrics and batch regret. No GPU work, physical calibration or historical model overwrite.','', '## Held-out pooled results','','Units: counter J/image; forward and pipeline ms/image. These are outer predictions, not training scores. Joint is the preregistered inner-selected procedure; per-method rows independently tune that family inside each fold.','', '| Target | Procedure | R² | MAE | RMSE | MAPE % | Worst-family MAPE % |','|---|---|---:|---:|---:|---:|---:|']
for m in report:
    if m['method'].startswith('nested_') or m['method']=='training_median':lines.append(f"| {m['target']} | {m['method']} | {m['r2']:.6f} | {m['mae']:.6f} | {m['rmse']:.6f} | {m['mape_percent']:.3f} | {m['worst_family_mape_percent']:.3f} |")
lines+=['','## Interpretation','','The registered joint procedure reaches energy R²0.932108 / MAPE11.7923%, forward R²0.973143 / MAPE9.57294%, pipeline R²0.934076 / MAPE10.2534%. Energy Elastic Net yields R²0.960280 / MAPE10.0764% in its separate fixed-family assessment. It must not replace the primary procedure solely because its outer score is better; such a choice is exploratory and needs new validation. Physics and hybrid energy R² are0.904724 and0.857913.','', 'Old large-batch V6 joint forward/pipeline R² were0.973396/0.938247. New timing results are comparable in scale, not improved across the board; protocols and labels differ. No valid old large-batch energy model existed in V7 because old labels were excluded. There is therefore no old-to-new same-target energy R² improvement claim.','', 'The20 architectures and their outcomes were already known. Family-held-out validation limits training leakage within this study but is not an untouched prospective architecture test. Old six-model cohort measurements are under a different protocol and are not pooled or relabelled as G validation. Static features only are used; measured energy, timing, power and telemetry are not predictors.','', 'Prediction of a repeatable NVML counter label is not prediction of physically calibrated energy. Counter/integral discrepancy up to56.38% remains. R² is not percent accuracy, and pooled R² can hide poor family transfer. All presets and family/model metrics remain in the artifact directory, including poor results and feature-range warnings. Final all-known states are deployment research artifacts, never used for held-out scores.','', '## Batch choice,20 held-out architectures','','Regret is excess observed target cost relative to that architecture’s best observed batch. All choices and always-largest baselines are retained.','', '| Target | Method | Policy | Mean regret % | Max regret % | Optimal /20 |','|---|---|---|---:|---:|---:|']
for b in batch:
    if b['method'] in ['nested_joint','nested_elastic_net'] and b['policy'] in ['predicted','always_largest']:
        lines.append(f"| {b['target']} | {b['method']} | {b['policy']} | {b['mean_regret_percent']:.3f} | {b['max_regret_percent']:.3f} | {b['optimal_choices']} |")
lines+=['','## Evidence','','artifacts/analysis/gpu-g-modeling-v1-20261105 contains registration, rows, folds, complete fit archives, all predictions/metrics/selections, final states, regret and verification. Direct quotient×time modeling was not included in this first extension. No new model/grid follows outer results under this version.']
(s.HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
(s.HERE/'COMPARISON.json').write_text(json.dumps(report,indent=2)+'\n')
files={str(p.relative_to(s.ROOT)):s.sha(p) for p in list(s.HERE.glob('*'))+list(s.OUT.rglob('*')) if p.is_file() and p.name!='seal.json'}
s.save(s.HERE/'seal.json',{'status':'modeling_and_saved_state_verification_complete','files':files,'physical_validation':False})
print(json.dumps({'checks':dict(counts),'batch_joint':[b for b in batch if b['method']=='nested_joint' and b['policy'] in ['predicted','always_largest']]},indent=2))
