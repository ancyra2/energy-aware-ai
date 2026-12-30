"""Small Pi-only Ridge and Gaussian Process feature ablation on saved evidence."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import importlib.util
import math
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELPERS = HERE.parent / 'v10-pi-family-covered34-v1-20261109/evaluate.py'
spec = importlib.util.spec_from_file_location('pi_retrospective_helpers', HELPERS)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
c, study = prior.c, prior.study
import verify_v6_gpu_timing as replay

OUT = ROOT / 'artifacts/analysis' / HERE.name
BASE = ('ln_total_macs', 'ln_amortized_proxy_bytes', 'ln_batch')
OPERATOR = (*BASE, 'depthwise_mac_fraction', 'pointwise_mac_fraction', 'ln_kernel_area')
SETS = {
    'v7_operator_mix': c.timing.FEATURE_SETS['operator_mix'],
    'base_3': BASE,
    'operator_6': OPERATOR,
    'graph_9': (*OPERATOR, 'ln_path_depth', 'ln_split_concat_calls', 'ln_merge_visits'),
}
ROUTES = {'direct': c.ENERGY, 'time_x_median': c.TIME, 'quotient_x_time': c.QUOTIENT}
PRESETS = [r for r in c.timing.matrix() if r['method']=='gaussian_process']
PRESETS += [r for r in c.timing.matrix() if r['method']=='ridge' and r['representation']=='compute_batch']
CANDIDATES = {f'{route}::{group}::{p["id"]}': (route, group, p)
              for route in ROUTES for group in SETS for p in PRESETS}
ALIASES = {f'{route}::{group}::{method}': [
           k for k, (r, g, p) in CANDIDATES.items() if r==route and
           (g==group or group=='joint') and p['method']==method]
           for route in ROUTES for group in (*SETS, 'joint') for method in ('gaussian_process','ridge')}


def adapt(row, features):
    n = row['new_features']
    return dict(row, features=dict(features,
        ln_kernel_area=math.log1p(n['conv_kernel_area_mac_weighted']),
        ln_path_depth=math.log1p(n['tensor_path_call_depth']),
        ln_split_concat_calls=math.log1p(n['split_calls'] + n['concatenation_calls']),
        ln_merge_visits=math.log1p(n['addition_logical_visits_per_image'] +
                                  n['concatenation_logical_visits_per_image'])))


def main():
    study.check()
    c.verify_hashes(c.read(prior.AUDIT/'seal.json')['files'])
    c.verify_hashes(c.read(c.OUT/'forecast-seal.json')['files'])
    dev = [adapt(r,r['features']) for r in c.read(c.REG/'rows.json')]
    test = [adapt(dict(r, condition_id=f'pi::{r["model"]}:batch={r["batch_size"]}'),r['v6_features'])
            for r in c.read(c.FEATURE/'holdout-static-model-batch.json') if r['batch_size'] in (1,2,4)]
    frozen = {prior.condition_key(r):r for r in c.read(c.OUT/'forecasts.json')}
    c.require(len(dev)==96 and len(test)==24 and {prior.condition_key(r) for r in test}==frozen.keys()
              and all(r['checkpoint_sha256']==frozen[prior.condition_key(r)]['checkpoint_sha256'] for r in test)
              and not ({r['model'] for r in dev} & {r['model'] for r in test}), 'V9 identities changed')
    dev_by_id = {r['condition_id']:r for r in dev}
    OUT.mkdir(parents=True,exist_ok=False)
    sources = (c.REG/'seal.json', prior.AUDIT/'seal.json', c.OUT/'forecast-seal.json',
               c.FEATURE/'holdout-static-model-batch.json', Path(c.timing.__file__),
               Path(replay.__file__), HELPERS, HERE/'SPEC.md', Path(__file__))
    c.save(OUT/'registration.json',dict(feature_sets=SETS,candidates=CANDIDATES,aliases=ALIASES,
          source_sha256={str(p.relative_to(ROOT)):c.sha(p) for p in sources},
          known_outcomes=True, hardware_runs=0))
    fitters = {group:c.bind(c.timing.fit,columns=lambda _candidate, names=names:names)
               for group,names in SETS.items()}
    time_candidate = c.references()[2]
    failures, final_states = [], {}
    attempted = 0

    def forecast(train, evaluation, phase):
        nonlocal attempted
        fixed_time_state = c.timing.fit(train,time_candidate,c.TIME)
        fixed_time = c.timing.predict(fixed_time_state,evaluation)['values']
        if phase!='inner':
            replay.close(fixed_time,replay.predict(fixed_time_state,evaluation)[0])
        if phase=='test':
            final_states['fixed_time']=fixed_time_state
        median = statistics.median(r['targets'][c.QUOTIENT]['mean'] for r in train)
        preds = {}
        for key,(route,group,candidate) in CANDIDATES.items():
            target = ROUTES[route]
            c.train_guard(train,[r['targets'][target]['mean'] for r in train])
            attempted += 1
            try:
                state = fitters[group](train,candidate,target)
                values = c.timing.predict(state,evaluation)['values']
                if phase!='inner':
                    replay.audit_state(state,dev_by_id)
                    replay.close(values,replay.predict(state,evaluation)[0])
                if phase=='test':
                    final_states[key]=state
                if route=='time_x_median':
                    values=[ms*median/1000 for ms in values]
                elif route=='quotient_x_time':
                    values=[q*ms/1000 for q,ms in zip(values,fixed_time,strict=True)]
                preds[key]=dict(zip((r['condition_id'] for r in evaluation),values,strict=True))
            except (ValueError, ArithmeticError, c.np.linalg.LinAlgError) as error:
                failures.append(dict(candidate=key,phase=phase,error=repr(error),
                                     training=[r['condition_id'] for r in train]))
        return preds

    @lru_cache(maxsize=None)
    def inner(excluded):
        train=[r for r in dev if r['family_group'] not in excluded]
        evaluation=[r for r in dev if r['family_group'] in excluded]
        c.split_guard(train,evaluation)
        return forecast(train,evaluation,'inner')

    def tune(outer=None):
        pool=[r for r in dev if r['family_group']!=outer]
        errors=defaultdict(list)
        for group in sorted({r['family_group'] for r in pool}):
            valid=[r for r in pool if r['family_group']==group]
            values=inner(tuple(sorted({outer,group}-{None})))
            for k,pp in values.items():
                errors[k].extend(abs(pp[r['condition_id']]-r['targets'][c.ENERGY]['mean']) for r in valid)
        scores={k:statistics.mean(v) for k,v in errors.items() if len(v)==len(pool)}
        chosen={}
        for alias,options in ALIASES.items():
            available=[k for k in options if k in scores]
            if available:
                chosen[alias]=min(available,key=scores.get)
        return dict(selected=chosen,scores=scores)

    def records(rows, predictions, selected):
        return [dict(model=r['model'],batch_size=r['batch_size'],family_group=r['family_group'],
                     condition_id=r['condition_id'],method=alias,candidate=k,
                     predicted=predictions[k][r['condition_id']])
                for alias,k in {**{k:k for k in CANDIDATES},**selected}.items()
                if k in predictions for r in rows]

    oof,selections = [],{}
    for family,train,validation in c.folds(dev):
        c.split_guard(train,validation)
        selections[family]=tune(family)
        values=forecast(train,validation,'outer')
        oof.extend(dict(r,actual=dev_by_id[r['condition_id']]['targets'][c.ENERGY]['mean'])
                   for r in records(validation,values,selections[family]['selected']))
    selections['full32']=tune()
    held=records(test,forecast(dev,test,'test'),selections['full32']['selected'])
    for route,older in [('direct','direct::v7_gaussian_process_1'),('quotient_x_time','product::v7_gaussian_process_1')]:
        reference=c.read(ROOT/'artifacts/analysis/v10-pi-math32-test8-v1-20261109/forecasts.json')
        lookup={r['condition_id']:r['predicted'] for r in reference if r['method']==older}
        matching=[r for r in held if r['method']==f'{route}::v7_operator_mix::gaussian_process_1']
        c.require(len(matching)==24,'Reference GP replay coverage')
        replay.close([r['predicted'] for r in matching],[lookup[r['condition_id']] for r in matching])
    c.save(OUT/'selections.json',selections)
    c.save(OUT/'final-models.json',final_states)
    c.save(OUT/'forecasts.json',held)
    c.save(OUT/'forecast-seal.json',dict(known_outcomes=True,files={n:c.sha(OUT/n) for n in
        ('registration.json','selections.json','final-models.json','forecasts.json')}))
    audit=c.read(prior.AUDIT/'audit.json')
    actual={prior.condition_key(r):r['mean_j_per_image'] for r in audit['condition_means']}
    c.require(actual.keys()==frozen.keys(),'Incomplete test targets')
    test_scored=[dict(r,actual=actual[prior.condition_key(r)]) for r in held]
    def scores(rows, expected):
        output={}
        for alias in (*CANDIDATES,*ALIASES):
            rr=[r for r in rows if r['method']==alias]
            if len(rr)==expected:
                output[alias]=prior.checked_score(rr)
            else:
                output[alias]=dict(n=len(rr),expected=expected,r2=None,mae=None,mape_percent=None)
        return output
    c.save(OUT/'predictions.json',dict(development=oof,retrospective_test=test_scored))
    c.save(OUT/'failures.json',failures)
    c.save(OUT/'metrics.json',dict(development=scores(oof,96),retrospective_test=scores(test_scored,24),
          attempted=attempted,failed=len(failures),hardware_runs=0))
    print(f'Completed {attempted} candidate contexts, {len(failures)} failures',flush=True)


if __name__=='__main__':
    main()
