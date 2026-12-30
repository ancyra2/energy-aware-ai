"""Replay the Pi three-input GP separately on the saved Intel and GPU LONG splits."""
from pathlib import Path
import math
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/v9-dev32-intel-g-long-v1-20261107'))
import core as c
import study
import verify_v6_gpu_timing as replay

OUT = ROOT/'artifacts/analysis'/HERE.name
PI = ROOT/'artifacts/analysis/v10-pi-feature-ablation32-v1-20261109'
EVAL = ROOT/'artifacts/analysis/v9-local-blind8-evaluation-v1-20261107'
LOCK = ROOT/'artifacts/registrations/v9-local-blind8-short300-v1-20261107/forecast-lock.json'
FORECASTS = ROOT/'artifacts/analysis/v9-local-blind8-short300-v1-20261107/predictions.json'
AUDITS = {
    'intel': ROOT/'artifacts/analysis/v9-local-blind8-intel-test-v1-20261107',
    'g_long': ROOT/'artifacts/analysis/v9-local-blind8-gpu-test-v1-20261107/g_long',
}
BATCHES = {'intel': (1,2,4), 'g_long': (8,16,32,64)}
FIELDS = ('ln_total_macs', 'ln_amortized_proxy_bytes', 'ln_batch')


def key(row):
    return row['model'], row['batch_size']


def checked_score(rows):
    result = study.scalar_metrics(rows)
    actual = [r['actual'] for r in rows]
    errors = [r['predicted'] - r['actual'] for r in rows]
    mean = math.fsum(actual) / len(actual)
    sse = math.fsum(e*e for e in errors)
    sst = math.fsum((y-mean)**2 for y in actual)
    check = dict(r2=1-sse/sst, mae=math.fsum(map(abs,errors))/len(errors),
                 rmse=math.sqrt(sse/len(errors)),
                 mape_percent=math.fsum(100*abs(e)/y for e,y in zip(errors,actual,strict=True))/len(errors))
    for name,value in check.items():
        c.require(math.isclose(result[name],value,rel_tol=1e-12,abs_tol=1e-12), f'Score mismatch {name}')
    return result


def main():
    study.check()
    c.verify_hashes(c.read(EVAL/'seal.json')['files'])
    c.require(c.sha(FORECASTS)==c.read(LOCK)['predictions_sha256'], 'Frozen local predictions changed')
    for folder in AUDITS.values():
        c.verify_hashes(c.read(folder/'seal.json')['files'])
    for name,sha in c.read(PI/'forecast-seal.json')['files'].items():
        c.require(c.sha(PI/name)==sha, 'Pi feature-ablation reference changed')
    ref = c.read(PI/'final-models.json')['direct::base_3::gaussian_process_1']
    candidate = ref['candidate']
    c.require(tuple(ref['columns'])==FIELDS and candidate['method']=='gaussian_process'
              and candidate['parameters']=={'length_factor':1.0,'noise_variance':0.01},
              'Exact Pi GP settings required')
    fit = c.bind(c.timing.fit, columns=lambda _:FIELDS)
    dev = c.read(c.REG/'rows.json')
    static = {key(r):r for r in c.read(c.FEATURE/'holdout-static-model-batch.json')}
    old_forecasts = c.read(FORECASTS)
    OUT.mkdir(parents=True,exist_ok=False)
    sources = [c.REG/'seal.json', EVAL/'seal.json', LOCK, PI/'forecast-seal.json',
               c.FEATURE/'holdout-static-model-batch.json', Path(__file__)]
    sources.extend(folder/'seal.json' for folder in AUDITS.values())
    c.save(OUT/'registration.json',dict(fields=FIELDS,candidate=candidate,
        source_sha256={str(p.relative_to(ROOT)):c.sha(p) for p in sources},
        datasets=list(AUDITS),test_costs_known=True,hardware_runs=0))
    states, grouped, forecasts = {}, {}, {}
    for dataset,batches in BATCHES.items():
        train=[r for r in dev if r['dataset_id']==dataset]
        frozen={key(r):r for r in old_forecasts if r['dataset']==dataset}
        names={r['model'] for r in train}
        held_names={m for m,_ in frozen}
        c.require(len(names)==32 and len(held_names)==8 and not names & held_names and
                  {key(r) for r in train}=={(m,b) for m in names for b in batches} and
                  set(frozen)=={(m,b) for m in held_names for b in batches} and
                  len({r['family_group'] for r in train})==18,
                  'Expected V9 32 plus 8 architecture grid')
        held=[]
        for condition,f in frozen.items():
            s=static[condition]
            c.require(s['checkpoint_sha256']==f['checkpoint_sha256'], 'Test checkpoint mismatch')
            held.append(dict(model=s['model'],batch_size=s['batch_size'],family_group=s['family_group'],
                             features=s['v6_features'],condition_id=f['condition_id']))
        lookup={r['condition_id']:r for r in train}
        states[dataset]={}
        grouped[dataset]=[]

        def predict(fit_rows, eval_rows, split):
            c.train_guard(fit_rows,[r['targets'][c.ENERGY]['mean'] for r in fit_rows])
            state=fit(fit_rows,candidate,c.ENERGY)
            c.require(set(state['training_condition_ids'])=={r['condition_id'] for r in fit_rows} and
                      not set(state['training_condition_ids']) & {r['condition_id'] for r in eval_rows},
                      'GP training membership differs')
            values=c.timing.predict(state,eval_rows)['values']
            replay.audit_state(state,lookup)
            replay.close(values,replay.predict(state,eval_rows)[0])
            states[dataset][split]=state
            return [dict(model=r['model'],batch_size=r['batch_size'],family_group=r['family_group'],
                         condition_id=r['condition_id'],predicted=p)
                    for r,p in zip(eval_rows,values,strict=True)]

        for family,tr,te in c.folds(train):
            c.split_guard(tr,te)
            predictions=predict(tr,te,family)
            grouped[dataset].extend(dict(p,actual=r['targets'][c.ENERGY]['mean'])
                                    for p,r in zip(predictions,te,strict=True))
        forecasts[dataset]=predict(train,held,'full32')
        c.require(len(grouped[dataset])==32*len(batches) and len(forecasts[dataset])==8*len(batches),
                  'Incomplete prediction grid')
    c.save(OUT/'model-states.json',states)
    c.save(OUT/'forecasts.json',forecasts)
    c.save(OUT/'forecast-seal.json',dict(test_costs_known=True,files={
        n:c.sha(OUT/n) for n in ('registration.json','model-states.json','forecasts.json')}))
    baseline_dev=c.read(c.OUT/'metrics.json')
    baseline_test=c.read(EVAL/'metrics.json')
    tested,scores={},{}
    for dataset,folder in AUDITS.items():
        audit=c.read(folder/'audit.json')
        cells={key(r):r for r in audit['condition_means']}
        c.require(audit['forecast_lock_sha256']==c.sha(LOCK) and
                  len(cells)==len(forecasts[dataset]) and {key(r) for r in forecasts[dataset]}==cells.keys(),
                  'Saved test grid or forecast lock differs')
        tested[dataset]=[dict(r,actual=cells[key(r)]['mean_j_per_image']) for r in forecasts[dataset]]
        scores[dataset]=dict(gp_development=checked_score(grouped[dataset]),
            gp_test=checked_score(tested[dataset]),
            v9_development=next(r for r in baseline_dev if r['dataset_id']==dataset and r['scope']=='pooled' and r['method']=='V8_joint'),
            v9_independent_test=next(r for r in baseline_test if r['dataset']==dataset and r['scope']=='pooled' and r['method']=='V8_joint'))
    c.save(OUT/'predictions-vs-actuals.json',dict(development=grouped,retrospective_test=tested))
    c.save(OUT/'metrics.json',scores)
    for dataset,s in scores.items():
        print(dataset,{phase:{k:x[k] for k in ('n','r2','mae','mape_percent')} for phase,x in s.items()})


if __name__=='__main__':
    main()
