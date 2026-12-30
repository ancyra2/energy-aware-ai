"""Compare small CPU neural regressors on the fixed Pi 5 evidence."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import importlib.util
import math
import statistics

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELPERS = HERE.parent/'v10-pi-family-covered34-v1-20261109/evaluate.py'
spec = importlib.util.spec_from_file_location('pi_retrospective_helpers', HELPERS)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
c, study = prior.c, prior.study

OUT = ROOT/'artifacts/analysis'/HERE.name
FEATURE_REFERENCE = ROOT/'artifacts/analysis/v10-pi-feature-ablation32-v1-20261109'
FIELDS = ('ln_total_macs', 'ln_amortized_proxy_bytes', 'ln_batch')
SEEDS = (17, 29, 41)
CANDIDATES = {f'mlp_{width_name}_l2_{penalty:g}':dict(widths=widths,l2=penalty)
              for width_name,widths in [('4',(4,)),('4x4',(4,4))] for penalty in (.01,.10)}
ALIASES = {
    'selected_one_hidden': [k for k,p in CANDIDATES.items() if len(p['widths'])==1],
    'selected_two_hidden': [k for k,p in CANDIDATES.items() if len(p['widths'])==2],
    'selected_joint': list(CANDIDATES),
}


def inputs(rows):
    return np.array([[r['features'][f] for f in FIELDS] for r in rows], dtype=np.float64)


def fit_one(x, log_energy, widths, l2, seed):
    torch.manual_seed(seed)
    layers = []
    dimensions = (len(FIELDS), *widths, 1)
    for i,(a,b) in enumerate(zip(dimensions[:-1],dimensions[1:],strict=True)):
        layers.append(torch.nn.Linear(a,b,dtype=torch.float64,device='cpu'))
        if i<len(widths):
            layers.append(torch.nn.Tanh())
    net = torch.nn.Sequential(*layers)
    weights = [layer.weight for layer in net if isinstance(layer,torch.nn.Linear)]
    tx = torch.from_numpy(x)
    ty = torch.from_numpy(log_energy)
    def loss():
        return ((net(tx).flatten()-ty).square().mean() + l2*sum(w.square().sum() for w in weights))
    optimizer = torch.optim.LBFGS(net.parameters(),max_iter=64,max_eval=96,tolerance_grad=1e-8,
                                  tolerance_change=1e-10,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        value=loss()
        value.backward()
        return value
    with torch.no_grad():
        initial=float(loss())
    optimizer.step(closure)
    with torch.no_grad():
        final=float(loss())
        torch_fitted=net(tx).flatten().tolist()
    state=optimizer.state[weights[0]]
    c.require(math.isfinite(final) and final<=initial+1e-12,'Neural optimizer returned invalid objective')
    return dict(seed=seed,initial_objective=initial,final_objective=final,
        iterations=state['n_iter'],evaluations=state['func_evals'],
        layers=[dict(weight=layer.weight.detach().tolist(),bias=layer.bias.detach().tolist())
                for layer in net if isinstance(layer,torch.nn.Linear)]), torch_fitted


def forward(x, layers):
    z=x
    for i,layer in enumerate(layers):
        z=z@np.array(layer['weight']).T+layer['bias']
        if i<len(layers)-1:
            z=np.tanh(z)
    return z[:,0]


def predict_state(state, rows):
    x=(inputs(rows)-state['feature_mean'])/state['feature_scale']
    values=np.array([np.exp(state['log_target_mean']+forward(x,s['layers'])) for s in state['starts']])
    c.require(np.isfinite(values).all() and (values>0).all(),'Invalid positive MLP prediction')
    return values.mean(axis=0).tolist()


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    study.check()
    c.verify_hashes(c.read(prior.AUDIT/'seal.json')['files'])
    c.verify_hashes(c.read(c.OUT/'forecast-seal.json')['files'])
    for name,h in c.read(FEATURE_REFERENCE/'seal.json')['files'].items():
        c.require(c.sha(FEATURE_REFERENCE/name)==h,'Saved feature comparison differs')
    dev=c.read(c.REG/'rows.json')
    lookup={r['condition_id']:r for r in dev}
    frozen={prior.condition_key(r):r for r in c.read(c.OUT/'forecasts.json')}
    test=[dict(r,features=r['v6_features'],condition_id=f'pi::{r["model"]}:batch={r["batch_size"]}')
          for r in c.read(c.FEATURE/'holdout-static-model-batch.json') if r['batch_size'] in (1,2,4)]
    c.require(len(dev)==len(lookup)==96 and len({r['model'] for r in dev})==32 and len(test)==24
              and len({r['model'] for r in test})==8 and len({r['family_group'] for r in dev})==18
              and not ({r['model'] for r in dev}&{r['model'] for r in test})
              and {prior.condition_key(r) for r in test}==frozen.keys()
              and all(r['checkpoint_sha256']==frozen[prior.condition_key(r)]['checkpoint_sha256'] for r in test),
              'Original Pi architecture split changed')
    OUT.mkdir(parents=True,exist_ok=False)
    sources=(c.REG/'seal.json',c.OUT/'forecast-seal.json',prior.AUDIT/'seal.json',
             FEATURE_REFERENCE/'seal.json',c.FEATURE/'holdout-static-model-batch.json',
             HERE/'SPEC.md',Path(__file__),HELPERS)
    c.save(OUT/'registration.json',dict(fields=FIELDS,seeds=SEEDS,candidates=CANDIDATES,
        source_sha256={str(p.relative_to(ROOT)):c.sha(p) for p in sources},
        torch_version=str(torch.__version__),known_test_costs=True,hardware_runs=0))
    diagnostics={'contexts':0,'initializations':0,'iteration_cap':0,'evaluation_cap':0}
    saved_states={}

    def forecasts(train, evaluation, label=None):
        energy=[r['targets'][c.ENERGY]['mean'] for r in train]
        c.train_guard(train,energy)
        x=inputs(train)
        mean=x.mean(0)
        scale=x.std(0)
        scale[scale==0]=1.
        x=(x-mean)/scale
        y=np.log(energy)
        offset=float(y.mean())
        y=y-offset
        result={}
        diagnostics['contexts']+=1
        for key,config in CANDIDATES.items():
            starts=[]
            for seed in SEEDS:
                state,torch_fitted=fit_one(x,y,seed=seed,**config)
                np.testing.assert_allclose(forward(x,state['layers']),torch_fitted,rtol=1e-10,atol=1e-10)
                starts.append(state)
                diagnostics['initializations']+=1
                diagnostics['iteration_cap']+=state['iterations']>=64
                diagnostics['evaluation_cap']+=state['evaluations']>=96
            state=dict(feature_mean=mean.tolist(),feature_scale=scale.tolist(),
                       log_target_mean=offset,starts=starts,training_condition_ids=[r['condition_id'] for r in train])
            if label is not None:
                saved_states.setdefault(label,{})[key]=state
            result[key]=dict(zip((r['condition_id'] for r in evaluation),predict_state(state,evaluation),strict=True))
        return result

    @lru_cache(maxsize=None)
    def inner(excluded):
        train=[r for r in dev if r['family_group'] not in excluded]
        evaluation=[r for r in dev if r['family_group'] in excluded]
        c.split_guard(train,evaluation)
        return forecasts(train,evaluation)

    def tune(outer=None):
        pool=[r for r in dev if r['family_group']!=outer]
        errors=defaultdict(list)
        for group in sorted({r['family_group'] for r in pool}):
            evaluation=[r for r in pool if r['family_group']==group]
            predictions=inner(tuple(sorted({outer,group}-{None})))
            for key,p in predictions.items():
                errors[key].extend(abs(p[r['condition_id']]-r['targets'][c.ENERGY]['mean']) for r in evaluation)
        c.require(all(len(v)==len(pool) for v in errors.values()),'Incomplete inner coverage')
        scores={k:statistics.mean(v) for k,v in errors.items()}
        return dict(scores=scores,chosen={alias:min(keys,key=scores.get) for alias,keys in ALIASES.items()})

    def records(rows, predictions, chosen):
        routes={**{k:k for k in CANDIDATES},**chosen}
        return [dict(model=r['model'],family_group=r['family_group'],batch_size=r['batch_size'],
                     condition_id=r['condition_id'],method=alias,candidate=k,
                     predicted=predictions[k][r['condition_id']])
                for alias,k in routes.items() for r in rows]

    oof,selections=[],{}
    for family,train,evaluation in c.folds(dev):
        c.split_guard(train,evaluation)
        selections[family]=tune(family)
        result=forecasts(train,evaluation,family)
        oof.extend(dict(r,actual=lookup[r['condition_id']]['targets'][c.ENERGY]['mean'])
                   for r in records(evaluation,result,selections[family]['chosen']))
        print('Completed family',family,flush=True)
    selections['full32']=tune()
    held=records(test,forecasts(dev,test,'full32'),selections['full32']['chosen'])
    c.save(OUT/'selections.json',selections)
    c.save(OUT/'model-states.json',saved_states)
    c.save(OUT/'forecasts.json',held)
    c.save(OUT/'forecast-seal.json',dict(known_outcomes=True,files={n:c.sha(OUT/n) for n in
           ('registration.json','selections.json','model-states.json','forecasts.json')}))
    actual={prior.condition_key(r):r['mean_j_per_image'] for r in c.read(prior.AUDIT/'audit.json')['condition_means']}
    c.require(actual.keys()==frozen.keys(),'Unexpected held target grid')
    scored=[dict(r,actual=actual[prior.condition_key(r)]) for r in held]
    def scores(rows,count):
        result={}
        for alias in (*CANDIDATES,*ALIASES):
            rr=[r for r in rows if r['method']==alias]
            c.require(len(rr)==len({r['condition_id'] for r in rr})==count,'Incomplete MLP score grid')
            result[alias]=prior.checked_score(rr)
        return result
    c.save(OUT/'predictions.json',dict(development=oof,retrospective_test=scored))
    c.save(OUT/'metrics.json',dict(development=scores(oof,96),retrospective_test=scores(scored,24),
           selected=selections['full32']['chosen'],diagnostics=diagnostics,hardware_runs=0))
    print(diagnostics,flush=True)


if __name__=='__main__':
    main()
