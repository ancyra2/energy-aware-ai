#!/usr/bin/env python3
"""Independent read-only metric and synthesis checks; no estimator imports."""
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/analysis/v6-timing-synthesis-v1-20261103'
PUB=ROOT/'docs/analysis/v6-timing-synthesis-v1-20261103'
def read(p):return json.loads(p.read_text())
def close(a,b):
    if isinstance(a,str) or isinstance(b,str):
        assert a==b;return
    if a is None or b is None:assert a is b;return
    assert math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-9),(a,b)
def percentile(values,q):
    values=sorted(values);p=(len(values)-1)*q;i=math.floor(p);j=math.ceil(p)
    return values[i]+(values[j]-values[i])*(p-i)


def metrics(rows):
    y=[p['actual'] for p in rows];e=[p['predicted']-p['actual'] for p in rows];ape=[100*abs(a)/b for a,b in zip(e,y)]
    fam={g:[p for p in rows if p['family_group']==g] for g in {p['family_group'] for p in rows}}
    fm=[st.mean(abs(p['predicted']-p['actual']) for p in pp) for pp in fam.values()]
    fa=[st.mean(100*abs(p['predicted']-p['actual'])/p['actual'] for p in pp) for pp in fam.values()]
    var=math.fsum((v-st.mean(y))**2 for v in y)
    ip=[p for p in rows if p['interval90'] is not None]
    return dict(mae=st.mean(abs(x) for x in e),rmse=math.sqrt(st.mean(x*x for x in e)),r2=1-math.fsum(x*x for x in e)/var if var else None,
        mape_percent=st.mean(ape),median_ape_percent=st.median(ape),p90_ape_percent=percentile(ape,.9),equal_family_mae=st.mean(fm),
        worst_family_mae=max(fm),worst_family_mape_percent=max(fa),range_violation_rows=sum(bool(p['range_violations']) for p in rows),
        nonpositive_predictions=sum(p['predicted']<=0 for p in rows),
        interval90_coverage=st.mean(p['interval90'][0]<=p['actual']<=p['interval90'][1] for p in ip) if ip else None,
        interval90_mean_width=st.mean(p['interval90'][1]-p['interval90'][0] for p in ip) if ip else None)


def main():
    reg=read(OUT/'registration.json')
    for n,h in {**reg['protected_hashes'],**reg['sources']}.items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
    d=read(OUT/'summary.json');assert d==read(PUB/'summary.json')
    assert len(d['tasks'])==10 and len({(t['dataset'],t['target']) for t in d['tasks']})==10
    assert len(d['all_pooled'])==378
    source_metrics=policy_checks=family_checks=summary_checks=0;matrix=[]
    for task in d['tasks']:
        ds,t=task['dataset'],task['target'];base=ROOT/'artifacts/analysis'/task['source_study']/ds/t
        predictions=read(base/'predictions.json');mm=read(base/'metrics.json');rr=read(base/'regret.json')
        groups={}
        for p in predictions:
            assert p['predicted']>0 and math.isfinite(p['predicted'])
            for scope,name in (('pooled','pooled'),('family',p['family_group']),('model',p['model'])):
                groups.setdefault((p['method'],scope,name),[]).append(p)
        for m in mm:
            calc=metrics(groups[(m['method'],m['scope'],m['group'])])
            for k,v in calc.items():close(v,m[k])
            source_metrics+=1
            if m['scope']=='pooled':
                extract=next(x for x in d['all_pooled'] if x['dataset']==ds and x['target']==t and x['method']==m['method'])
                for k in m:assert extract[k]==m[k]
        for m in task['methods']:
            original=next(x for x in mm if x['method']==m['method'] and x['scope']=='pooled')
            for k in original:
                if k in m:close(original[k],m[k])
            v5=next((x for x in mm if x['scope']=='pooled' and x['method']=='nested_v5_procedure'),None)
            for k,out in (('mae','mae_change_vs_v5_percent'),('equal_family_mae','equal_family_mae_change_vs_v5_percent')):
                close((m[k]-v5[k])/v5[k]*100 if v5 else None,m[out])
            count=0
            for f in [x for x in mm if x['scope']=='family' and x['method']==m['method']]:
                extract=next(x for x in d['family_metrics'] if x['dataset']==ds and x['target']==t and x['method']==m['method'] and x['family']==f['group'])
                for k in ('mae','r2','mape_percent','n'):close(extract[k],f[k])
                if v5:
                    ref=next(x for x in mm if x['scope']=='family' and x['method']=='nested_v5_procedure' and x['group']==f['group'])
                    count+=f['mae']<ref['mae']
                family_checks+=1
            assert m['families_with_strictly_lower_mae_vs_v5']==(count if v5 else None)
            selected=[r for r in rr if r['method']==m['method']]
            pp=[p for p in predictions if p['method']==m['method']]
            for r in selected:
                row=[p for p in pp if p['model']==r['model']];opt=min(p['actual'] for p in row)
                for policy,b in r['choices'].items():close(next(p['actual'] for p in row if p['batch_size']==b)/opt-1,r['regret'][policy])
            for policy in ('predicted','always_smallest','always_largest','training_policy'):
                ex=next(x for x in d['batch_policies'] if x['dataset']==ds and x['target']==t and x['method']==m['method'] and x['policy']==policy)
                vals=[r['regret'][policy]*100 for r in selected]
                close(st.mean(vals),ex['mean_percent']);close(st.median(vals),ex['median_percent']);close(max(vals),ex['max_percent'])
                close(st.mean(vals)-st.mean(100*r['regret']['always_largest'] for r in selected),ex['mean_difference_from_always_largest_percentage_points'])
                policy_checks+=1
            final=read(base/'final.json');sel=next(x for x in d['selection_records'] if x['dataset']==ds and x['target']==t and x['method']==m['method'])
            assert sel['final_all_label_preset']==final['selected'][m['method']]
            summary_checks+=1
        j=next(x for x in task['methods'] if x['method']=='nested_joint');p=next(x for x in task['methods'] if x['method']=='nested_physics_proxy');h=next(x for x in task['methods'] if x['method']=='nested_hybrid')
        v=next((x for x in task['methods'] if x['method']=='nested_v5_procedure'),None)
        matrix.append(dict(dataset=ds,target=t,joint_better_than_v5=j['mae']<v['mae'] if v else None,
            physics_better_than_v5=p['mae']<v['mae'] if v else None,hybrid_better_than_physics=h['mae']<p['mae'],
            hybrid_equal_family_better_than_physics=h['equal_family_mae']<p['equal_family_mae']))
    assert sum(r['joint_better_than_v5'] is True for r in matrix)==4
    assert sum(r['joint_better_than_v5'] is False for r in matrix)==4
    assert sum(r['physics_better_than_v5'] is True for r in matrix)==8
    assert sum(r['hybrid_better_than_physics'] is True for r in matrix)==2
    result=dict(status='passed',tasks=10,source_metric_rows_recomputed=source_metrics,pooled_rows=378,
        highlighted_method_tasks=summary_checks,family_rows=family_checks,batch_policy_aggregates=policy_checks,
        narrative_comparison_counts_verified=matrix,new_fits=0,new_device_runs=0,previous_hashes_verified=len(reg['protected_hashes']))
    for n,h in reg['protected_hashes'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
    for p in (OUT/'verification.json',PUB/'verification.json'):p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
