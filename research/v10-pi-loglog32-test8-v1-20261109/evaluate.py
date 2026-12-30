"""Log-log least squares for the saved Pi 5 32 + 8 energy dataset."""
from pathlib import Path
import importlib.util
import math

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELPERS = HERE.parent/'v10-pi-family-covered34-v1-20261109/evaluate.py'
spec = importlib.util.spec_from_file_location('pi_retrospective_helpers', HELPERS)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
c, study = prior.c, prior.study

OUT = ROOT/'artifacts/analysis'/HERE.name
FIELDS = ('ln_total_macs','ln_amortized_proxy_bytes','ln_batch')
MODELS = {'log_mac': FIELDS[:1], 'log_mac_memory': FIELDS[:2], 'log_mac_memory_batch': FIELDS}
REFERENCE_UNITS = (1e9,1e8,1)


def features(rows, fields):
    return np.array([[r['features'][f] for f in fields] for r in rows], dtype=np.float64)


def fit(train, fields):
    energy=[r['targets'][c.ENERGY]['mean'] for r in train]
    c.train_guard(train,energy)
    y=np.log(energy)
    x=features(train,fields)
    center=x.mean(0)
    scales=x.std(0)
    c.require((scales>0).all(),'Unexpected constant predictor')
    z=(x-center)/scales
    intercept=float(y.mean())
    beta,_,rank,singular=np.linalg.lstsq(z,y-intercept,rcond=None)
    c.require(rank==len(fields) and np.isfinite(beta).all(),'Invalid log-log design')
    replay=np.linalg.solve(z.T@z,z.T@(y-intercept))
    np.testing.assert_allclose(replay,beta,rtol=1e-10,atol=1e-12)
    exponents=beta/scales
    ref=np.log(REFERENCE_UNITS[:len(fields)])
    return dict(fields=fields,center=center.tolist(),training_ids=[r['condition_id'] for r in train],
                log_intercept_at_geometric_means=intercept,exponents=exponents.tolist(),
                energy_at_reference=float(np.exp(intercept+(ref-center)@exponents)),
                reference_units=REFERENCE_UNITS[:len(fields)],rank=int(rank),
                condition_number=float(singular[0]/singular[-1]))


def forecast(state, rows):
    x=features(rows,state['fields'])
    pred_log=state['log_intercept_at_geometric_means']+(x-state['center'])@state['exponents']
    values=np.exp(pred_log)
    ref=np.array(state['reference_units'])
    replay=state['energy_at_reference']*np.prod((np.exp(x)/ref)**state['exponents'],axis=1)
    np.testing.assert_allclose(values,replay,rtol=1e-10,atol=1e-12)
    return [dict(model=r['model'],batch_size=r['batch_size'],family_group=r['family_group'],
                 condition_id=r['condition_id'],predicted=y)
            for r,y in zip(rows,values.tolist(),strict=True)]


def score(rows):
    stats=prior.checked_score(rows)
    actual=[math.log(r['actual']) for r in rows]
    forecast_log=[math.log(r['predicted']) for r in rows]
    mean=math.fsum(actual)/len(actual)
    sst=math.fsum((y-mean)**2 for y in actual)
    sse=math.fsum((p-y)**2 for y,p in zip(actual,forecast_log,strict=True))
    return dict(stats,log_r2=1-sse/sst)


def main():
    study.check()
    c.verify_hashes(c.read(prior.AUDIT/'seal.json')['files'])
    c.verify_hashes(c.read(c.OUT/'forecast-seal.json')['files'])
    dev=c.read(c.REG/'rows.json')
    frozen={prior.condition_key(r):r for r in c.read(c.OUT/'forecasts.json')}
    test=[dict(r,features=r['v6_features'],condition_id=f'pi::{r["model"]}:batch={r["batch_size"]}')
          for r in c.read(c.FEATURE/'holdout-static-model-batch.json') if r['batch_size'] in (1,2,4)]
    c.require(len(dev)==96 and len({r['model'] for r in dev})==32
              and len({r['family_group'] for r in dev})==18 and len(test)==24
              and len({r['model'] for r in test})==8
              and not ({r['model'] for r in dev}&{r['model'] for r in test})
              and {prior.condition_key(r) for r in test}==frozen.keys()
              and all(r['checkpoint_sha256']==frozen[prior.condition_key(r)]['checkpoint_sha256'] for r in test),
              'V9 split identities differ')
    OUT.mkdir(parents=True,exist_ok=False)
    sources=(c.REG/'seal.json',c.OUT/'forecast-seal.json',prior.AUDIT/'seal.json',
             c.FEATURE/'holdout-static-model-batch.json',Path(__file__),HELPERS)
    c.save(OUT/'registration.json',dict(models=MODELS,test_costs_known=True,hardware_runs=0,
          source_sha256={str(p.relative_to(ROOT)):c.sha(p) for p in sources}))
    grouped, held, states = {}, {}, {}
    for method,fields in MODELS.items():
        grouped[method]=[]
        states[method]={}
        for family,train,evaluation in c.folds(dev):
            c.split_guard(train,evaluation)
            state=fit(train,fields)
            states[method][family]=state
            grouped[method].extend(dict(p,actual=r['targets'][c.ENERGY]['mean'])
                                    for p,r in zip(forecast(state,evaluation),evaluation,strict=True))
        states[method]['full32']=fit(dev,fields)
        held[method]=forecast(states[method]['full32'],test)
    c.save(OUT/'model-states.json',states)
    c.save(OUT/'forecasts.json',held)
    c.save(OUT/'forecast-seal.json',dict(test_costs_known=True,files={
        n:c.sha(OUT/n) for n in ('registration.json','model-states.json','forecasts.json')}))
    audit=c.read(prior.AUDIT/'audit.json')
    targets={prior.condition_key(r):r['mean_j_per_image'] for r in audit['condition_means']}
    c.require(targets.keys()==frozen.keys(),'Unexpected evaluation targets')
    scored={method:[dict(r,actual=targets[prior.condition_key(r)]) for r in rows]
            for method,rows in held.items()}
    for collection,count in ((grouped,96),(scored,24)):
        c.require(all(len(rr)==len({r['condition_id'] for r in rr})==count
                      for rr in collection.values()),'Incomplete forecast coverage')
    c.save(OUT/'predictions.json',dict(development=grouped,retrospective_test=scored))
    x=features(dev,FIELDS)
    corr=np.corrcoef(x,rowvar=False)
    stats=dict(development={k:score(v) for k,v in grouped.items()},
               retrospective_test={k:score(v) for k,v in scored.items()},
               development_feature_correlation=corr.tolist(),
               development_variance_inflation=np.diag(np.linalg.inv(corr)).tolist(),
               test_costs_known=True,hardware_runs=0)
    c.save(OUT/'metrics.json',stats)
    print(c.json.dumps(stats,indent=2))
    print(c.json.dumps(states['log_mac_memory_batch']['full32'],indent=2))


if __name__=='__main__':
    main()
