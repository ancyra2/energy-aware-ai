"""CPU-only CatBoost comparison using the saved Pi 5 energy labels."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from importlib.metadata import distributions
from pathlib import Path
import importlib.util
import itertools
import statistics

import catboost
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
TREES = (100,300)
GROUPS = list(itertools.product((2,3),(3,10)))
CANDIDATES = {f'd{d}_l2_{l2}_trees{n}':dict(depth=d,l2_leaf_reg=l2,trees=n)
              for d,l2 in GROUPS for n in TREES}
COMMON = dict(iterations=300,learning_rate=.05,loss_function='RMSE',
    boosting_type='Ordered',grow_policy='SymmetricTree',bootstrap_type='No',
    random_strength=0.,random_seed=20261109,border_count=32,task_type='CPU',
    thread_count=1,allow_writing_files=False,verbose=False)


def key(r):
    return r['model'],r['batch_size']


def features(rows):
    return np.array([[r['features'][f] for f in FIELDS] for r in rows],dtype=np.float32)


def replay_json(x, payload, count):
    """Evaluate saved numeric symmetric trees independently of CatBoost."""
    flat_index={f['feature_index']:f['flat_feature_index']
                for f in payload['features_info']['float_features']}
    out=np.zeros(len(x),dtype=np.float64)
    for t in payload['oblivious_trees'][:count]:
        leaves=np.zeros(len(x),dtype=np.int64)
        for bit,s in enumerate(t['splits'] or []):
            c.require(s['split_type']=='FloatFeature','Expected only numeric splits')
            column=x[:,flat_index[s['float_feature_index']]]
            leaves+=(column>np.float32(s['border'])).astype(np.int64)<<bit
        out+=np.asarray(t['leaf_values'])[leaves]
    scale,bias=payload['scale_and_bias']
    return scale*out+bias[0]


def main(wheels):
    c.require(catboost.__version__=='1.2.10','Exact CatBoost version required')
    wheel_hashes={p.name:c.sha(p) for p in sorted(wheels.glob('*.whl'))}
    c.require(wheel_hashes.get('catboost-1.2.10-cp314-cp314-manylinux2014_x86_64.whl')
              =='7b8cc4ea3a6ac4a8d05f3a79c8ee5454360a0a710fa12444963865ad3f0ddfec',
              'CatBoost wheel must match the official PyPI file')
    study.check()
    c.verify_hashes(c.read(prior.AUDIT/'seal.json')['files'])
    c.verify_hashes(c.read(c.OUT/'forecast-seal.json')['files'])
    dev=c.read(c.REG/'rows.json')
    by_id={r['condition_id']:r for r in dev}
    frozen={key(r):r for r in c.read(c.OUT/'forecasts.json')}
    test=[dict(r,features=r['v6_features'],condition_id=f'pi::{r["model"]}:batch={r["batch_size"]}')
          for r in c.read(c.FEATURE/'holdout-static-model-batch.json') if r['batch_size'] in (1,2,4)]
    c.require(len(dev)==len(by_id)==96 and len({r['model'] for r in dev})==32
              and len({r['family_group'] for r in dev})==18 and len(test)==24
              and len({r['model'] for r in test})==8
              and not ({r['model'] for r in dev}&{r['model'] for r in test})
              and {key(r) for r in test}==frozen.keys()
              and all(r['checkpoint_sha256']==frozen[key(r)]['checkpoint_sha256'] for r in test),
              'Original Pi architecture split changed')
    OUT.mkdir(parents=True,exist_ok=False)
    sources=(c.REG/'seal.json',c.OUT/'forecast-seal.json',prior.AUDIT/'seal.json',
             c.FEATURE/'holdout-static-model-batch.json', HERE/'SPEC.md',Path(__file__),HELPERS)
    c.save(OUT/'registration.json',dict(fields=FIELDS,candidates=CANDIDATES,common=COMMON,
        source_sha256={str(p.relative_to(ROOT)):c.sha(p) for p in sources},
        wheel_sha256=wheel_hashes,packages={d.metadata['Name']:d.version for d in distributions()},
        known_test_costs=True,hardware_runs=0))
    (OUT/'states').mkdir()
    counts=dict(model_fits=0,replayed_values=0)
    saved_membership={}

    def fit_forecasts(train, evaluation, label=None):
        energy=[r['targets'][c.ENERGY]['mean'] for r in train]
        c.train_guard(train,energy)
        c.require(not ({r['model'] for r in train}&{r['model'] for r in evaluation}),
                  'CNN leakage in CatBoost evaluation')
        x,held=features(train),features(evaluation)
        result={}
        if label is not None:
            saved_membership[label]=[r['condition_id'] for r in train]
        for depth,l2 in GROUPS:
            model=catboost.CatBoostRegressor(depth=depth,l2_leaf_reg=l2,**COMMON)
            model.fit(x,np.log(energy))
            counts['model_fits']+=1
            c.require(model.tree_count_==300,'CatBoost tree budget differs')
            if label is not None:
                state_path=OUT/'states'/f'{label}_d{depth}_l2_{l2}.json'
                model.save_model(str(state_path),format='json')
                payload=c.read(state_path)
            for n in TREES:
                values=model.predict(held,ntree_end=n,thread_count=1)
                if label is not None:
                    np.testing.assert_allclose(values,replay_json(held,payload,n),rtol=1e-10,atol=1e-10)
                    counts['replayed_values']+=len(values)
                pred=np.exp(values)
                c.require(np.isfinite(pred).all() and (pred>0).all(),'Invalid CatBoost estimate')
                result[f'd{depth}_l2_{l2}_trees{n}']=dict(zip(
                    (r['condition_id'] for r in evaluation),pred.tolist(),strict=True))
        return result

    @lru_cache(maxsize=None)
    def inner(excluded):
        train=[r for r in dev if r['family_group'] not in excluded]
        evaluation=[r for r in dev if r['family_group'] in excluded]
        c.split_guard(train,evaluation)
        return fit_forecasts(train,evaluation)

    def tune(outer=None):
        pool=[r for r in dev if r['family_group']!=outer]
        errors=defaultdict(list)
        for group in sorted({r['family_group'] for r in pool}):
            evaluation=[r for r in pool if r['family_group']==group]
            predictions=inner(tuple(sorted({outer,group}-{None})))
            for alias,pp in predictions.items():
                errors[alias].extend(abs(pp[r['condition_id']]-r['targets'][c.ENERGY]['mean'])
                                     for r in evaluation)
        c.require(all(len(v)==len(pool) for v in errors.values()),'Missing inner predictions')
        scores={k:statistics.mean(v) for k,v in errors.items()}
        return dict(scores=scores,chosen=min(CANDIDATES,key=scores.get))

    def records(rows,predictions,chosen):
        aliases={**{k:k for k in CANDIDATES},'CatBoost_selected':chosen}
        return [dict(model=r['model'],family_group=r['family_group'],batch_size=r['batch_size'],
                     condition_id=r['condition_id'],method=alias,candidate=k,
                     predicted=predictions[k][r['condition_id']])
                for alias,k in aliases.items() for r in rows]

    oof,selections=[],{}
    for family,train,evaluation in c.folds(dev):
        c.split_guard(train,evaluation)
        selections[family]=tune(family)
        result=fit_forecasts(train,evaluation,family)
        oof.extend(dict(r,actual=by_id[r['condition_id']]['targets'][c.ENERGY]['mean'])
                   for r in records(evaluation,result,selections[family]['chosen']))
        print('Completed family',family,flush=True)
    selections['full32']=tune()
    held=records(test,fit_forecasts(dev,test,'full32'),selections['full32']['chosen'])
    c.save(OUT/'training-membership.json',saved_membership)
    c.save(OUT/'selections.json',selections)
    c.save(OUT/'forecasts.json',held)
    protected=[OUT/n for n in ('registration.json','training-membership.json','selections.json','forecasts.json')]
    protected.extend(sorted((OUT/'states').glob('*.json')))
    c.save(OUT/'forecast-seal.json',dict(known_outcomes=True,files={
        str(p.relative_to(OUT)):c.sha(p) for p in protected}))
    audit=c.read(prior.AUDIT/'audit.json')
    actual={key(r):r['mean_j_per_image'] for r in audit['condition_means']}
    c.require(actual.keys()==frozen.keys(),'Unexpected test targets')
    tested=[dict(r,actual=actual[key(r)]) for r in held]
    def score(rows,n):
        output={}
        for alias in (*CANDIDATES,'CatBoost_selected'):
            rr=[r for r in rows if r['method']==alias]
            c.require(len(rr)==len({r['condition_id'] for r in rr})==n,'Incomplete score coverage')
            output[alias]=prior.checked_score(rr)
        return output
    c.save(OUT/'predictions.json',dict(development=oof,retrospective_test=tested))
    c.save(OUT/'metrics.json',dict(development=score(oof,96),retrospective_test=score(tested,24),
           selected=selections['full32']['chosen'],counts=counts,hardware_runs=0))
    print(counts,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--wheels',type=Path,required=True)
    main(parser.parse_args().wheels)
