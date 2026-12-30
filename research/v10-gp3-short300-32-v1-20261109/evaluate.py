"""Replay the fixed Pi three-input GP on the saved GPU SHORT300 split."""
from pathlib import Path
import math
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/v9-g-short300-dev32-modeling-v1-20261107'))
import core as c
import study
import verify
import verify_v6_gpu_timing as replay

A = ROOT/'artifacts/analysis'
OUT = A/HERE.name
PI = A/'v10-pi-feature-ablation32-v1-20261109'
EVAL = A/'v9-local-blind8-evaluation-v1-20261107'
LOCK = ROOT/'artifacts/registrations/v9-local-blind8-short300-v1-20261107/forecast-lock.json'
FROZEN = A/'v9-local-blind8-short300-v1-20261107/predictions.json'
AUDIT = A/'v9-local-blind8-gpu-test-v1-20261107/g_short'
FIELDS = ('ln_total_macs', 'ln_amortized_proxy_bytes', 'ln_batch')


def key(r):
    return r['model'],r['batch_size']


def score(rows):
    result=study.scalar_metrics(rows)
    for name,value in verify.independent_scores(rows).items():
        c.require(math.isclose(result[name],value,rel_tol=1e-10,abs_tol=1e-12), f'Score mismatch: {name}')
    return dict(result, overpredicted=sum(r['predicted']>r['actual'] for r in rows),
                median_predicted_to_actual=statistics.median(r['predicted']/r['actual'] for r in rows))


def main():
    study.check()
    for folder in (AUDIT,EVAL):
        c.verify_hashes(c.read(folder/'seal.json')['files'])
    c.require(c.sha(FROZEN)==c.read(LOCK)['predictions_sha256'], 'Frozen local forecasts differ')
    for name,h in c.read(PI/'forecast-seal.json')['files'].items():
        c.require(c.sha(PI/name)==h,'Pi GP reference changed')
    reference=c.read(PI/'final-models.json')['direct::base_3::gaussian_process_1']
    candidate=reference['candidate']
    c.require(tuple(reference['columns'])==FIELDS and candidate['method']=='gaussian_process'
              and candidate['parameters']=={'length_factor':1.0,'noise_variance':0.01},
              'Use the exact Pi GP configuration')
    frozen={key(r):r for r in c.read(FROZEN) if r['dataset']=='g_short'}
    statics={key(r):r for r in c.read(c.FEATURE/'holdout-static-model-batch.json')}
    dev=c.read(c.REG/'rows.json')
    lookup={r['condition_id']:r for r in dev}
    names={r['model'] for r in dev}
    held_names={m for m,_ in frozen}
    batches=(1,2,4)
    c.require(len(dev)==len(lookup)==96 and len(names)==32 and len(held_names)==8 and not names & held_names and
              {key(r) for r in dev}=={(m,b) for m in names for b in batches} and
              set(frozen)=={(m,b) for m in held_names for b in batches} and
              len({r['family_group'] for r in dev})==18,'V9 32 plus 8 grid mismatch')
    test=[]
    for condition,f in frozen.items():
        s=statics[condition]
        c.require(s['checkpoint_sha256']==f['checkpoint_sha256'] and f['workload']['measured_images']==300,
                  'SHORT300 test identity differs')
        test.append(dict(model=s['model'],batch_size=s['batch_size'],family_group=s['family_group'],
                         condition_id=f['condition_id'],features=s['v6_features']))
    OUT.mkdir(parents=True,exist_ok=False)
    sources=(c.REG/'seal.json',PI/'forecast-seal.json',EVAL/'seal.json',AUDIT/'seal.json',
             LOCK,c.FEATURE/'holdout-static-model-batch.json',Path(__file__))
    c.save(OUT/'registration.json',dict(fields=FIELDS,candidate=candidate,hardware_runs=0,
        protocol='GPU SHORT300',test_costs_known=True,
        source_sha256={str(p.relative_to(ROOT)):c.sha(p) for p in sources}))
    fit=c.bind(c.timing.fit,columns=lambda _:FIELDS)
    states={}
    def predict(train,held,label):
        c.train_guard(train,[r['targets'][c.ENERGY]['mean'] for r in train])
        state=fit(train,candidate,c.ENERGY)
        c.require(set(state['training_condition_ids'])=={r['condition_id'] for r in train} and
                  not {r['model'] for r in train}&{r['model'] for r in held},'Training leakage')
        values=c.timing.predict(state,held)['values']
        replay.audit_state(state,lookup)
        replay.close(values,replay.predict(state,held)[0])
        states[label]=state
        return [dict(model=r['model'],batch_size=r['batch_size'],family_group=r['family_group'],
                     condition_id=r['condition_id'],predicted=p)
                for r,p in zip(held,values,strict=True)]

    oof=[]
    for family,train,held in c.folds(dev):
        c.split_guard(train,held)
        oof.extend(dict(p,actual=r['targets'][c.ENERGY]['mean'])
                   for p,r in zip(predict(train,held,family),held,strict=True))
    held=predict(dev,test,'full32')
    c.require(len(oof)==len({key(r) for r in oof})==96 and len(held)==24 and len(states)==19,
              'Incomplete predictions')
    c.save(OUT/'model-states.json',states)
    c.save(OUT/'forecasts.json',held)
    c.save(OUT/'forecast-seal.json',dict(test_costs_known=True,files={
        n:c.sha(OUT/n) for n in ('registration.json','model-states.json','forecasts.json')}))
    audit=c.read(AUDIT/'audit.json')
    actual={key(r):r['mean_j_per_image'] for r in audit['condition_means']}
    c.require(audit['forecast_lock_sha256']==c.sha(LOCK) and actual.keys()==frozen.keys(),
              'Test target identity mismatch')
    tested=[dict(r,actual=actual[key(r)]) for r in held]
    baselines=c.read(EVAL/'metrics.json')
    dev_baselines=c.read(c.OUT/'metrics.json')
    result={'three_input_gp':dict(development=score(oof),test=score(tested))}
    for alias in ('V8_joint','preset_B_F4_0'):
        result[alias]=dict(
            development=next(r for r in dev_baselines if r['scope']=='pooled' and r['method']==alias),
            test=next(r for r in baselines if r['dataset']=='g_short' and r['scope']=='pooled' and r['method']==alias))
    c.save(OUT/'predictions-vs-actuals.json',dict(development=oof,retrospective_test=tested))
    c.save(OUT/'metrics.json',result)
    for model,s in result.items():
        print(model,{phase:{k:x[k] for k in ('n','r2','mae','mape_percent')} for phase,x in s.items()})
    print('GP bias',result['three_input_gp']['test']['overpredicted'],
          result['three_input_gp']['test']['median_predicted_to_actual'])


if __name__=='__main__':
    main()
