"""Apply the registered classic and V7 mathematical grids to saved Pi costs."""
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

from energy_benchmark.benchmark import method_comparison as classic, v7_energy as v7
import verify_pi_method_comparison as verify_classic
import verify_v6_gpu_timing as verify_v7

OUT = ROOT / 'artifacts/analysis' / HERE.name
CLASSIC_TARGET = classic.TARGETS[0]
CLASSIC = {f'classic::{method}::{i+1}': (method, params)
           for method, grid in classic.GRIDS.items() for i, params in enumerate(grid)}
V7 = {f'{route}::{candidate["id"]}': (route, candidate)
      for route in ('direct', 'product') for candidate in v7.matrix()}
V5 = {f'v5_reference::{candidate["id"]}': ('direct', candidate) for candidate in v7.references()}
MODERN = {**V7, **V5}
FAMILIES = {
    **{f'classic_selected::{method}': [k for k, (m, _) in CLASSIC.items() if m == method]
       for method in classic.GRIDS},
    'classic_joint': list(CLASSIC),
    **{f'{route}_selected::{method}':
       [k for k, (r, x) in V7.items() if r == route and x['method'] == method]
       for route in ('direct', 'product') for method in sorted({x['method'] for x in v7.matrix()})},
    'v7_direct_joint': [k for k, (r, _) in V7.items() if r == 'direct'],
    'v7_product_joint_energy': [k for k, (r, _) in V7.items() if r == 'product'],
    'v7_product_joint_quotient': [k for k, (r, _) in V7.items() if r == 'product'],
    'v5_reference_selected': list(V5),
}


def adapt(row):
    f = row['features']
    b = row['batch_size']
    features = dict(f, batch_is_2=int(b == 2), batch_is_4=int(b == 4))
    return dict(row, features=features, ln1p_conv_macs=f['ln1p_conv_macs'],
                ln1p_linear_macs=f['ln1p_linear_macs'],
                ln_fp32_parameter_storage_bytes=f['ln_weight_bytes'],
                ln_conv_linear_io=f['ln_conv_linear_io'], batch_is_2=int(b == 2),
                batch_is_4=int(b == 4), conv_gmacs=f['conv_macs_per_image']/1e9,
                linear_gmacs=f['linear_macs_per_image']/1e9,
                parameter_storage_mib=f['fp32_weight_storage_bytes']/2**20,
                io_million_elements=f['conv_linear_io_elements_per_image']/1e6)


def checked(rows):
    return dict(prior.checked_score(rows), nonpositive_predictions=sum(r['predicted'] <= 0 for r in rows))


def score(rows, expected):
    return dict(complete_coverage=len(rows) == expected, expected=expected,
                **(checked(rows) if rows else {'n': 0}),
                headline_r2=checked(rows)['r2'] if len(rows) == expected else None)


def main():
    study.check()
    c.verify_hashes(c.read(prior.AUDIT/'seal.json')['files'])
    c.verify_hashes(c.read(c.OUT/'forecast-seal.json')['files'])
    dev = [adapt(r) for r in c.read(c.REG/'rows.json')]
    for r in dev:
        r[CLASSIC_TARGET] = r['targets'][c.ENERGY]['mean']
    test = [adapt(dict(r, features=r['v6_features'], condition_id=f'pi::{r["model"]}:batch={r["batch_size"]}'))
            for r in c.read(c.FEATURE/'holdout-static-model-batch.json') if r['batch_size'] in (1, 2, 4)]
    frozen = {(r['model'], r['batch_size']): r for r in c.read(c.OUT/'forecasts.json')}
    c.require(len(dev) == 96 and len(test) == 24 and len({r['model'] for r in dev}) == 32 and
              len({r['model'] for r in test}) == 8 and
              not ({r['model'] for r in dev} & {r['model'] for r in test}) and
              {prior.condition_key(r) for r in test} == frozen.keys() and
              all(r['checkpoint_sha256'] == frozen[prior.condition_key(r)]['checkpoint_sha256'] for r in test),
              'Preserve exact original 32 plus 8 identities')
    by_id = {r['condition_id']: r for r in dev}
    time_candidate = c.references()[2]
    OUT.mkdir(parents=True, exist_ok=False)
    dependencies = (c.REG/'seal.json', prior.AUDIT/'seal.json', c.OUT/'forecast-seal.json',
                    c.FEATURE/'holdout-static-model-batch.json', HERE/'SPEC.md', Path(__file__),
                    HELPERS, Path(classic.__file__), Path(v7.__file__), Path(c.timing.__file__))
    c.save(OUT/'registration.json', dict(
        source_sha256={str(p.relative_to(ROOT)):c.sha(p) for p in dependencies},
        classic=CLASSIC, v7=V7, v5=V5, selections=FAMILIES, time=time_candidate,
        unavailable=[r for r in c.timing.matrix() if r['status'] != 'available'],
        development=[r['condition_id'] for r in dev], test=[r['condition_id'] for r in test],
        test_costs_already_known=True, independent_test=False))

    failures = []
    final_states = {}
    attempted = 0

    def predictions(train, evaluation, phase):
        nonlocal attempted
        train = sorted(train, key=lambda r: r['condition_id'])
        groups = sorted({r['family_group'] for r in train})
        vals = {}
        time = None
        try:
            c.train_guard(train, [r['targets'][c.TIME]['mean'] for r in train])
            time_state = c.timing.fit(train, time_candidate, c.TIME)
            time = c.timing.predict(time_state, evaluation)['values']
            if phase != 'inner':
                c.np.testing.assert_allclose(time, verify_v7.predict(time_state, evaluation)[0], rtol=2e-8, atol=2e-10)
            if phase == 'test':
                final_states['fixed_time'] = time_state
        except (ValueError, ArithmeticError, c.np.linalg.LinAlgError) as error:
            failures.append(dict(phase=phase, candidate='fixed_time', training_groups=groups, error=repr(error)))
        for key in [*CLASSIC, *MODERN]:
            attempted += 1
            try:
                if key in CLASSIC:
                    method, params = CLASSIC[key]
                    state = classic.fit(train, method, CLASSIC_TARGET, params)
                    values = [classic.predict(state, r) for r in evaluation]
                    if phase != 'inner':
                        c.np.testing.assert_allclose(values, [verify_classic.predict(state,r) for r in evaluation], rtol=2e-8, atol=2e-10)
                    q = None
                else:
                    route, candidate = MODERN[key]
                    target = c.ENERGY if route == 'direct' else c.QUOTIENT
                    c.train_guard(train, [r['targets'][target]['mean'] for r in train])
                    v7.assert_static(candidate)
                    state = c.timing.fit(train, candidate, target)
                    values = c.timing.predict(state, evaluation)['values']
                    if phase != 'inner':
                        c.np.testing.assert_allclose(values, verify_v7.predict(state, evaluation)[0], rtol=2e-8, atol=2e-10)
                    q = values if route == 'product' else None
                    if q is not None:
                        c.require(time is not None, 'Fixed time forecast unavailable')
                        values = v7.combine(q, [x/1000 for x in time])
                vals[key] = dict(zip((r['condition_id'] for r in evaluation), zip(values, q or [None]*len(values), strict=True), strict=True))
                if phase == 'test':
                    final_states[key] = state
            except (ValueError, ArithmeticError, c.np.linalg.LinAlgError) as error:
                failures.append(dict(phase=phase, candidate=key, training_groups=groups, error=repr(error)))
        return vals

    @lru_cache(maxsize=None)
    def inner(excluded):
        train = [r for r in dev if r['family_group'] not in excluded]
        evaluation = [r for r in dev if r['family_group'] in excluded]
        c.split_guard(train, evaluation)
        return predictions(train, evaluation, 'inner')

    def tune(outer=None):
        energy = defaultdict(list)
        quotient = defaultdict(list)
        pool = [r for r in dev if r['family_group'] != outer]
        for group in sorted({r['family_group'] for r in pool}):
            evaluation = [r for r in pool if r['family_group'] == group]
            excluded = tuple(sorted({outer, group} - {None}))
            cached = inner(excluded)
            for key, pp in cached.items():
                for r in evaluation:
                    value, q = pp[r['condition_id']]
                    energy[key].append(abs(value - r['targets'][c.ENERGY]['mean']))
                    if q is not None:
                        quotient[key].append(abs(q - r['targets'][c.QUOTIENT]['mean']))
        scores = {key:statistics.mean(x) for key,x in energy.items() if len(x)==len(pool)}
        qscores = {key:statistics.mean(x) for key,x in quotient.items() if len(x)==len(pool)}
        selected = {}
        for alias, candidates in FAMILIES.items():
            current = qscores if alias == 'v7_product_joint_quotient' else scores
            eligible = [key for key in candidates if key in current]
            if not eligible:
                selected[alias] = None
            elif eligible[0] in CLASSIC:
                selected[alias] = min(eligible, key=lambda k:classic.selection_key(
                    dict(method=CLASSIC[k][0], params=CLASSIC[k][1], equal_group_mae=current[k])))
            else:
                selected[alias] = min(eligible, key=current.get)
        return dict(selected=selected, energy_mae=scores, quotient_mae=qscores)

    def records(evaluation, values, selected):
        aliases = {**dict.fromkeys([*CLASSIC,*MODERN]), **selected}
        for key in [*CLASSIC,*MODERN]:
            aliases[key] = key
        return [dict(model=r['model'], batch_size=r['batch_size'], family_group=r['family_group'],
                     condition_id=r['condition_id'], method=alias, candidate=key,
                     predicted=values[key][r['condition_id']][0])
                for alias,key in aliases.items() if key in values for r in evaluation]

    development = []
    selections = {}
    for family, train, evaluation in c.folds(dev):
        c.split_guard(train, evaluation)
        selection = tune(family)
        selections[family] = selection
        vals = inner((family,))
        development.extend(dict(r, actual=by_id[r['condition_id']]['targets'][c.ENERGY]['mean'])
                           for r in records(evaluation, vals, selection['selected']))
        print(f'Completed development fold {family}', flush=True)
    final = tune()
    selections['full32'] = final
    c.save(OUT/'selections.json', selections)
    # Produce and seal forecasts before reading the saved test target values.
    vals = predictions(dev, test, 'test')
    forecast_rows = records(test, vals, final['selected'])
    c.save(OUT/'final-models.json', final_states)
    c.save(OUT/'forecasts.json', forecast_rows)
    c.save(OUT/'forecast-seal.json', dict(files={n:c.sha(OUT/n) for n in
           ('registration.json','selections.json','final-models.json','forecasts.json')},
           known_outcome_retrospective=True))
    audit = c.read(prior.AUDIT/'audit.json')
    actuals = {prior.condition_key(r):r['mean_j_per_image'] for r in audit['condition_means']}
    c.require(len(actuals) == 24 and actuals.keys() == frozen.keys(), 'Unexpected test targets')
    tested = [dict(r, actual=actuals[prior.condition_key(r)]) for r in forecast_rows]
    methods = [*CLASSIC, *MODERN, *FAMILIES]
    dev_scores = {m:score([r for r in development if r['method']==m],96) for m in methods}
    test_scores = {m:score([r for r in tested if r['method']==m],24) for m in methods}
    c.save(OUT/'predictions.json', dict(development=development, retrospective_test=tested))
    c.save(OUT/'failures.json', failures)
    c.save(OUT/'metrics.json', dict(development=dev_scores, retrospective_test=test_scores,
           attempted_candidate_contexts=attempted, failure_records=len(failures), hardware_runs=0))
    print(f'Completed {attempted} attempted fits and {len(failures)} recorded failures',flush=True)


if __name__ == '__main__':
    main()
