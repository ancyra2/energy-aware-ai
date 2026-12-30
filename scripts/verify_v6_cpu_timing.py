#!/usr/bin/env python3
"""Independent saved-fit replay: no imports from V6 fitter, predictor or metrics.

Uses augmented least squares, independent kernel distances/direct solves,
orthant KKT checks and standalone formulas to test published evidence.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/analysis/v6-cpu-timing-v1-20261103'
STAGE=ROOT/'artifacts/analysis/v6-static-features-v1-20261103'


def read(p):return json.loads(p.read_text())
def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-8,atol=2e-9)
def raw(rows,names):return np.array([[r['features'][k] for k in names] for r in rows])
def design(rows,p,rate):
    a=np.exp(raw(rows,['ln_total_macs','ln_amortized_proxy_bytes']))/p['medians']
    shape=np.maximum(rate*a[:,0],a[:,1]) if p['shape']=='max' else rate*a[:,0]+a[:,1]
    cols=[np.ones(len(rows)),shape]
    if p['inverse_overhead']:cols.append(raw(rows,['inverse_batch'])[:,0])
    return np.column_stack(cols)
def base(rows,p):return design(rows,p,p['rate'])@p['coefficients']
def transform(s,rows):
    x=raw(rows,s['columns'])
    if s['candidate']['method']=='additive_spline':x=np.c_[x,np.maximum(x[:,:3]-s['knots'],0)]
    return (x-s['means'])/s['scales']
def rbf(x,z,g):
    return np.array([[math.exp(-g*float((a-b)@(a-b))) for b in z] for a in x])


def audit_state(s,lookup):
    rows=[lookup[i] for i in s['training_condition_ids']];c=s['candidate'];method=c['method'];p=c['parameters']
    y=np.array([r['targets'][s['target']]['mean'] for r in rows]);x=raw(rows,s['columns'])
    close(x.min(0),s['raw_min']);close(x.max(0),s['raw_max'])
    if 'physics' in s:
        phys=s['physics'];close(np.median(np.exp(raw(rows,['ln_total_macs','ln_amortized_proxy_bytes'])),axis=0),phys['medians'])
        assert [t['rate'] for t in phys['rate_trials']]==[2.**k for k in range(-8,9)]
        for trial in phys['rate_trials']:
            a=design(rows,phys,trial['rate']);b=np.array(trial['coefficients']);e=a@b-y;grad=a.T@e
            assert np.all(b>=0)
            tol=1e-7*max(1.,float(np.linalg.norm(a)*np.linalg.norm(y)))
            assert np.max(abs(grad[b>0]),initial=0)<=tol
            assert np.min(grad[b==0],initial=0)>=-tol
            close(e@e,trial['sse'])
        best=min(phys['rate_trials'],key=lambda t:t['sse']);assert best['rate']==phys['rate'];close(best['coefficients'],phys['coefficients'])
        if method=='physics_proxy':return
        logy=np.log(y/base(rows,phys))
    else:logy=np.log(y)
    if method=='additive_spline':
        close(np.quantile(x[:,:3],p['quantile'],axis=0),s['knots']);x=np.c_[x,np.maximum(x[:,:3]-s['knots'],0)]
    close(x.mean(0),s['means']);sd=x.std(0);sd[sd==0]=1;close(sd,s['scales'])
    close(logy.mean(),s['intercept']);z=(x-x.mean(0))/sd;yc=logy-logy.mean();b=np.array(s['coefficients'])
    if method=='elastic_net':
        grad=z.T@(z@b-yc)/len(y)+p['alpha']*(1-p['l1_ratio'])*b;l1=p['alpha']*p['l1_ratio']
        kkt=np.where(b!=0,abs(grad+l1*np.sign(b)),np.maximum(abs(grad)-l1,0))
        assert max(kkt)<=1.01e-9;close(max(kkt),s['diagnostics']['kkt_max'])
    elif method in ('kernel_ridge','gaussian_process'):
        close(s['gamma'],p['gamma_factor']/len(s['columns']) if method=='kernel_ridge' else .5/(p['length_factor']**2*len(s['columns'])))
        close(z,s['z_train']);k=rbf(z,z,s['gamma'])
        if method=='kernel_ridge':
            close(k.mean(0),s['kernel_column_means']);close(k.mean(),s['kernel_grand_mean']);k=k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()
        a=k+np.eye(len(y))*p.get('alpha',p.get('noise_variance'))
        close(a@b,yc);close(np.array(s['chol'])@np.array(s['chol']).T,a)
    else:
        expected=np.linalg.lstsq(np.r_[z,np.eye(z.shape[1])*math.sqrt(p['alpha'])],np.r_[yc,np.zeros(z.shape[1])],rcond=None)[0]
        close(b,expected)


def predict(s,rows):
    method=s['candidate']['method'];interval=None
    if method=='physics_proxy':return base(rows,s['physics']),None
    z=transform(s,rows)
    if method in ('kernel_ridge','gaussian_process'):
        cross=rbf(z,np.array(s['z_train']),s['gamma'])
        if method=='kernel_ridge':cross=cross-np.array(s['kernel_column_means'])[None,:]-cross.mean(1)[:,None]+s['kernel_grand_mean']
        else:
            zz=np.array(s['z_train']);a=rbf(zz,zz,s['gamma'])+np.eye(len(zz))*s['candidate']['parameters']['noise_variance']
            variance=1-np.einsum('ij,ji->i',cross,np.linalg.solve(a,cross.T))
            assert variance.min()>=-1e-9
            variance=np.maximum(variance,0)+s['candidate']['parameters']['noise_variance']
        logs=s['intercept']+cross@s['coefficients']
    else:logs=s['intercept']+z@s['coefficients']
    values=np.exp(logs)
    if method=='hybrid':values*=base(rows,s['physics'])
    if method=='gaussian_process':interval=np.c_[np.exp(logs-1.6448536269514722*np.sqrt(variance)),np.exp(logs+1.6448536269514722*np.sqrt(variance))]
    return values,interval


def main():
    reg=read(OUT/'registration.json')
    for name,h in {**reg['sources'],**reg['protected_hashes']}.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    feature={r['feature_key']:r['features'] for r in read(STAGE/'batch_features.json')['rows']};allrows={}
    for r in read(STAGE/'condition_targets.json')['conditions']:
        r=dict(r,features=dict(feature[r['feature_key']]));r['features'].update(batch_is_2=int(r['batch_size']==2),batch_is_4=int(r['batch_size']==4));allrows[r['condition_id']]=r
    nstates=nvalues=nselections=nmetrics=nregrets=0;max_delta=0.;findings=[]
    for study in read(OUT/'summary.json')['studies']:
        ds,t=study['dataset'],study['target'];directory=OUT/ds/t
        states={s['fit_id']:s for s in map(json.loads,gzip.open(directory/'fits.jsonl.gz','rt'))}
        for s in states.values():audit_state(s,allrows);nstates+=1
        contexts=read(directory/'outer.json')+[dict(held_out_family=None,**read(directory/'final.json'))]
        for context in contexts:
            trials=context['trials']
            for cid,tr in trials.items():
                maes=[]
                for inner in tr['inner']:
                    s=states[inner['fit_id']];rr=[allrows[i] for i in inner['validation_condition_ids']]
                    assert set(s['training_condition_ids']).isdisjoint(inner['validation_condition_ids'])
                    assert {r['model'] for r in rr}.isdisjoint(allrows[i]['model'] for i in s['training_condition_ids'])
                    if context['held_out_family']:
                        assert all(allrows[i]['family_group']!=context['held_out_family'] for i in s['training_condition_ids']+inner['validation_condition_ids'])
                    pp,_=predict(s,rr);close(pp,inner['predicted']);nvalues+=len(pp)
                    max_delta=max(max_delta,float(np.max(abs(pp-inner['predicted']))))
                    mae=float(np.mean(abs(pp-np.array([r['targets'][t]['mean'] for r in rr]))));close(mae,inner['mae']);maes.append(mae)
                close(np.mean(maes),tr['equal_family_mae'])
            for method,cid in context['selected'].items():
                if method=='nested_v5_procedure':cs=reg['config']['v5_presets']
                elif method=='nested_joint':cs=[c for c in reg['config']['candidates'] if c['status']=='available']
                else:cs=[c for c in reg['config']['candidates'] if c['method']==method.removeprefix('nested_') and c['status']=='available']
                assert min(cs,key=lambda c:(trials[c['id']]['equal_family_mae'],cs.index(c)))['id']==cid;nselections+=1
        preds=read(directory/'predictions.json')
        for fid in sorted({p['fit_id'] for p in preds if p['fit_id']}):
            pp=[p for p in preds if p['fit_id']==fid];s=states[fid];rr=[allrows[p['condition_id']] for p in pp]
            assert set(s['training_condition_ids']).isdisjoint(p['condition_id'] for p in pp)
            assert {r['model'] for r in rr}.isdisjoint(allrows[i]['model'] for i in s['training_condition_ids'])
            vals,interval=predict(s,rr);close(vals,[p['predicted'] for p in pp]);nvalues+=len(vals)
            if interval is not None:close(interval,[p['interval90'] for p in pp])
            x=raw(rr,s['columns']);flags=(x<s['raw_min'])|(x>s['raw_max'])
            assert [[name for name,b in zip(s['columns'],f) if b] for f in flags]==[p['range_violations'] for p in pp]
        for p in preds:
            close(p['actual'],allrows[p['condition_id']]['targets'][t]['mean']);assert p['predicted']>0
            if p['method']=='training_median':close(p['predicted'],np.median([r['targets'][t]['mean'] for r in allrows.values() if r['dataset_id']==ds and r['family_group']!=p['family_group']]))
        for m in read(directory/'metrics.json'):
            pp=[p for p in preds if p['method']==m['method'] and (m['scope']=='pooled' or p['family_group' if m['scope']=='family' else 'model']==m['group'])]
            y=np.array([p['actual'] for p in pp]);yp=np.array([p['predicted'] for p in pp]);e=abs(yp-y);ape=100*e/y
            checks=dict(mae=e.mean(),rmse=np.sqrt(np.mean(e**2)),mape_percent=ape.mean(),median_ape_percent=np.median(ape),p90_ape_percent=np.quantile(ape,.9))
            if np.sum((y-y.mean())**2)>0:checks['r2']=1-np.sum(e**2)/np.sum((y-y.mean())**2)
            fm=[np.mean([abs(p['predicted']-p['actual']) for p in pp if p['family_group']==g]) for g in {p['family_group'] for p in pp}]
            fa=[np.mean([100*abs(p['predicted']-p['actual'])/p['actual'] for p in pp if p['family_group']==g]) for g in {p['family_group'] for p in pp}]
            checks.update(equal_family_mae=np.mean(fm),worst_family_mae=max(fm),worst_family_mape_percent=max(fa))
            for k,val in checks.items():close(val,m[k])
            ip=[p for p in pp if p['interval90'] is not None]
            if ip:
                close(np.mean([p['interval90'][0]<=p['actual']<=p['interval90'][1] for p in ip]),m['interval90_coverage'])
                close(np.mean([p['interval90'][1]-p['interval90'][0] for p in ip]),m['interval90_mean_width'])
            assert m['range_violation_rows']==sum(bool(p['range_violations']) for p in pp);nmetrics+=1
        for r in read(directory/'regret.json'):
            pp=[p for p in preds if p['model']==r['model'] and p['method']==r['method']];opt=min(p['actual'] for p in pp)
            for policy,b in r['choices'].items():close(next(p['actual'] for p in pp if p['batch_size']==b)/opt-1,r['regret'][policy])
            train=[a for a in allrows.values() if a['dataset_id']==ds and a['family_group']!=r['family_group']]
            scores={}
            for b in {a['batch_size'] for a in train}:
                family=[]
                for g in {a['family_group'] for a in train}:
                    ratios=[]
                    for model in {a['model'] for a in train if a['family_group']==g}:
                        rr=[a for a in train if a['model']==model];ratios.append(next(a['targets'][t]['mean'] for a in rr if a['batch_size']==b)/min(a['targets'][t]['mean'] for a in rr))
                    family.append(np.mean(ratios))
                scores[b]=np.mean(family);close(scores[b],r['training_policy_scores'][str(b)])
            assert min(scores,key=lambda b:(scores[b],-b))==r['choices']['training_policy'];nregrets+=1
        findings.append(dict(dataset=ds,target=t,fits=len(states),metrics_verified=len(read(directory/'metrics.json'))))
        print(f'Independent checks: {ds} {t} pass',flush=True)
    assert nstates==4736
    result=dict(status='passed',fit_states=nstates,replayed_prediction_values=nvalues,selections=nselections,metric_rows=nmetrics,
        regret_rows=nregrets,max_prediction_absolute_difference=max_delta,studies=findings,
        checks='train-only scalers/knots/physics profiles/EN KKT/Ridge augmented least squares/GP and KRR direct systems; architecture disjointness; inner choices; metrics; regrets; source hashes')
    (OUT/'independent-verification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
