"""Score frozen20-train/6-test forecasts only after all72 audited G runs."""
import json,statistics as st
from pathlib import Path
import isolation as m
from energy_benchmark.benchmark.v6_reproduction import scores
from energy_benchmark.benchmark import v6_timing as v

def main():
    plan=m.check();m.verify_protection()
    A=m.ROOT/'artifacts/analysis/gpu-g-six-transfer-review-v1-20261105'
    runs=m.read(A/'runs.json');assert len(runs)==72
    for n,h in m.read(A/'source-hashes.json').items():assert m.sha(m.ROOT/n)==h
    forecasts=m.read(m.HERE/'frozen-predictions.json');seal=m.read(m.HERE/'forecast-seal.json')
    assert m.sha(m.HERE/'forecast-seal.json')==plan['forecast_seal_sha256']
    for n,h in {**seal['files'],**seal['model_archives']}.items():assert m.sha(m.ROOT/n)==h
    features={r['condition_id']:r for r in m.read(m.HERE/'test-features.json')};targets={}
    for cid,row in features.items():
        g=[r for r in runs if r['job']['entry']['model']==row['model'] and r['job']['entry']['batch_size']==row['batch_size']];assert len(g)==3
        forward=[]
        for r in g:
            o=m.read(m.RESULTS/r['job']['id']/'outcome.json');forward.append(o['statistics']['summed_inference_duration_s']*1000/12288)
        targets[cid]={'gpu_device_counter_j_per_image':st.mean(r['energy_j']/12288 for r in g),
            'pipeline_ms_per_image':st.mean(r['pipeline_s']*1000/12288 for r in g),'forward_ms_per_image':st.mean(forward)}
    predictions=[]
    for p in forecasts:
        assert p['actual'] is None
        predictions.append({**p,'actual':targets[p['condition_id']][p['target']], 'family_group':features[p['condition_id']]['family_group']})
    train=m.read(m.ROOT/'artifacts/analysis/gpu-g-modeling-v1-20261105/rows.json')
    for target in seal['targets']:
        median=st.median(r['targets'][target]['mean'] for r in train)
        for cid,row in features.items():predictions.append(dict(target=target,method='training_median',condition_id=cid,model=row['model'],family_group=row['family_group'],batch_size=row['batch_size'],actual=targets[cid][target],predicted=median))
    metrics=[];regrets=[]
    for target in seal['targets']:
        for method in sorted({p['method'] for p in predictions}):
            pp=[p for p in predictions if p['target']==target and p['method']==method];assert len(pp)==24
            for scope,key in [('pooled',None),('model','model'),('batch','batch_size')]:
                for group in ['pooled'] if key is None else sorted({p[key] for p in pp}):
                    rr=pp if key is None else [p for p in pp if p[key]==group]
                    metrics.append(dict(target=target,method=method,scope=scope,group=group,**scores(rr)))
            regrets.extend(dict(target=target,method=method,**r) for r in v.regret(pp,train,target))
    out=m.ROOT/'artifacts/analysis/gpu-g-six-transfer-evaluation-v1-20261105';out.mkdir(exist_ok=False)
    m.save(out/'predictions.json',predictions);m.save(out/'metrics.json',metrics);m.save(out/'regret.json',regrets)
    m.save(out/'scope.json',dict(train_architectures=20,test_architectures=6,test_conditions=24,test_runs=72,refit=False,test_driven_selection=False,physical_validation=False,qualification=seal['qualification'],forecast_seal_sha256=m.sha(m.HERE/'forecast-seal.json')))
    print(out)
if __name__=='__main__':main()
