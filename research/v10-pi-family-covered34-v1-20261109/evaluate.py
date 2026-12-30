"""Evaluate the fixed retrospective Pi 5 split using the existing V9 routines."""
from pathlib import Path
import gzip
import math
import statistics as stats
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'research/v9-pi32-modeling-v1-20261107'))
import core as c
import study
import verify

OUT = ROOT / 'artifacts/analysis' / HERE.name
AUDIT = ROOT / 'artifacts/analysis/v9-pi-direct-v1-20261107/test'
MOVED = {'dla34': 'dla', 'cspresnet50': 'csp'}
TEST = {
    'convnext_atto': ('convnext', 'convnext_nano'),
    'mobilenetv4_conv_small': ('mbconv_mobile', 'mobilenet_v3_small'),
    'resnet34': ('residual', 'resnet18'),
    'regnety_008': ('residual', 'regnet_y_400mf'),
    'res2net50_48w_2s': ('res2net', 'res2net50_26w_4s'),
    'repvit_m1_1': ('repvit', 'repvit_m0_9'),
}
FIXED = 'v8::C_sum'


def condition_key(row):
    return row['model'], row['batch_size']


def targets(runs, cell):
    result = {}
    for target in (c.ENERGY, c.TIME):
        values = [r[target] for r in runs]
        mean = stats.mean(values)
        sd = stats.stdev(values)
        result[target] = dict(mean=mean, values=values, sample_sd=sd,
                              sample_cv_percent=100 * sd / mean)
    c.require(result[c.ENERGY]['mean'] == cell['mean_j_per_image'] and
              result[c.TIME]['mean'] == cell['mean_pipeline_ms_per_image'],
              'Saved condition mean mismatch')
    result[c.QUOTIENT] = {'mean': result[c.ENERGY]['mean'] / (result[c.TIME]['mean'] / 1000)}
    return result


def prepare():
    study.check()
    c.verify_hashes(c.read(AUDIT / 'seal.json')['files'])
    c.verify_hashes(c.read(c.OUT / 'forecast-seal.json')['files'])
    audit = c.read(AUDIT / 'audit.json')
    old = c.read(c.REG / 'rows.json')
    old_models = {r['model'] for r in old}
    old_groups = {r['model']: r['family_group'] for r in old}
    c.require(len(old_models) == 32 and len(old) == 96 and
              {r['model'] for r in audit['condition_means']} == set(TEST) | set(MOVED),
              'Expected complete 32 plus 8 Pi evidence')
    c.require(all(old_groups[relative] == group for group, relative in TEST.values()),
              'Related development lineages missing')
    statics = {condition_key(r): r for r in c.read(c.FEATURE / 'holdout-static-model-batch.json')}
    runs = {r['run_id']: r for r in audit['runs']}
    train = list(old)
    test = []
    for cell in audit['condition_means']:
        model, batch = condition_key(cell)
        static = statics[model, batch]
        ids = cell['run_ids']
        rr = [runs[i] for i in ids]
        c.require(len(set(ids)) == 3 and [r['repeat_index'] for r in rr] == [1, 2, 3] and
                  all(condition_key(r) == (model, batch) and r['processed_images'] == 300 and
                      r['checkpoint_sha256'] == static['checkpoint_sha256'] for r in rr),
                  'Saved run identity differs')
        row = dict(condition_id=f'pi::{model}:batch={batch}', dataset_id='pi', model=model,
                   batch_size=batch, checkpoint_sha256=static['checkpoint_sha256'],
                   repeat_run_ids=ids, features=static['v6_features'],
                   v6_features=static['v6_features'], new_features=static['new_features'])
        if model in MOVED:
            row.update(family_group=MOVED[model], role='development34', targets=targets(rr, cell))
            train.append(row)
        else:
            row['family_group'] = TEST[model][0]
            test.append(row)
    c.require({condition_key(r) for r in train} == {(m, b) for m in old_models | set(MOVED) for b in (1, 2, 4)} and
              len(train) == 102 and len(test) == 18 and
              {condition_key(r) for r in test} == {(m, b) for m in TEST for b in (1, 2, 4)},
              'Incomplete 34 plus 6 grid')
    ids = [i for r in train + test for i in r['repeat_run_ids']]
    c.require(len(ids) == len(set(ids)) == 360, 'Repeat leakage across data splits')
    return sorted(train, key=lambda r: r['condition_id']), test


def train_guard(rows, y):
    c.require(bool(rows) and len(rows) == len(y) and
              all(r['model'] not in TEST and r['role'] in ('development32', 'development34')
                  and r['dataset_id'] == 'pi' and r['batch_size'] in (1, 2, 4) for r in rows) and
              c.np.isfinite(y).all() and (c.np.asarray(y) > 0).all(),
              'Only valid Pi development rows may fit')


def predict(engine, train, test, route):
    candidate = next(x for x in c.candidates() if 'v8::' + x['id'] == route)
    values, fit_id = engine.forecast(train, test, 'v8', candidate)
    c.require(values is not None, f'Forecast failed for {route}')
    by_id = {r['condition_id']: r for r in train}
    ordered_train = [by_id[k] for k in sorted(by_id)]
    state = next(s for s in engine.cache.values() if s is not None and s['fit_id'] == fit_id)
    if candidate['kind'] == 'C':
        base = state['base']
        verify.audit_state(base, ordered_train, {})
        index = {('pi', 'base', candidate['base_id'], tuple(state['training_condition_ids'])): base}
    else:
        index = {}
    verify.audit_state(state, ordered_train, index)
    verify.close(values, verify.replay(state, test))
    return [dict(model=r['model'], batch_size=r['batch_size'], family_group=r['family_group'],
                 predicted=value, route=route, fit_id=fit_id)
            for r, value in zip(test, values, strict=True)]


def checked_score(rows):
    score = study.scalar_metrics(rows)
    independent = verify.independent_scores(rows)
    for key, value in independent.items():
        if value is None:
            c.require(score[key] is None, f'Undefined metric mismatch {key}')
        else:
            c.require(math.isclose(score[key], value, rel_tol=1e-10, abs_tol=1e-12),
                      f'Independent metric mismatch {key}')
    return score


def main():
    train, test = prepare()
    OUT.mkdir(parents=True, exist_ok=False)
    split = dict(spec_sha256=c.sha(HERE / 'SPEC.md'), code_sha256=c.sha(Path(__file__)),
                 source_sha256={str(p.relative_to(ROOT)): c.sha(p) for p in
                                (c.REG/'seal.json', AUDIT/'seal.json', c.OUT/'forecast-seal.json')},
                 development={r['model']: r['family_group'] for r in train},
                 test={model: dict(group=group, related_development_model=relative)
                       for model, (group, relative) in TEST.items()},
                 test_labels_previously_known=True, device_runs=0)
    c.save(OUT / 'split.json', split)
    c.train_guard = train_guard
    c.fit_v8 = c.bind(c.v8.fit, train_guard=train_guard)
    oof = {'joint': [], 'fixed_c_sum': []}
    selections = {}
    with gzip.open(OUT / 'fits.jsonl.gz', 'wt') as stream:
        engine = study.Engine(stream)
        for family, tr, te in c.folds(train):
            c.split_guard(tr, te)
            sel = study.tune(engine, tr)
            route = sel['selected']['V8_joint']
            selections[family] = dict(route=route, inner_scores=sel['scores'])
            for alias, chosen in [('joint', route), ('fixed_c_sum', FIXED)]:
                oof[alias].extend(dict(row, actual=label['targets'][c.ENERGY]['mean'])
                                  for row, label in zip(predict(engine, tr, te, chosen), te, strict=True))
        sel = study.tune(engine, train)
        selected = sel['selected']['V8_joint']
        selections['full34'] = dict(route=selected, inner_scores=sel['scores'])
        test_predictions = {alias: predict(engine, train, test, route) for alias, route in
                            [('joint', selected), ('fixed_c_sum', FIXED)]}
    c.save(OUT / 'selections.json', selections)
    c.save(OUT / 'failures.json', engine.failures)
    c.save(OUT / 'test-predictions.json', test_predictions)
    source = c.read(AUDIT / 'audit.json')
    actuals = {condition_key(r): r['mean_j_per_image'] for r in source['condition_means']}
    forecasts = {condition_key(r): r for r in c.read(c.OUT / 'forecasts.json')}
    refs = [dict(model=r['model'], batch_size=r['batch_size'], family_group=r['family_group'],
                 predicted=forecasts[condition_key(r)]['predicted_j_per_image']) for r in test]
    test_predictions['frozen_v9_same_six'] = refs
    scored = {name: [dict(r, actual=actuals[condition_key(r)]) for r in rows]
              for name, rows in test_predictions.items()}
    full8 = [dict(model=k[0], batch_size=k[1], family_group=(TEST[k[0]][0] if k[0] in TEST else MOVED[k[0]]),
                  predicted=r['predicted_j_per_image'], actual=actuals[k]) for k, r in forecasts.items()]
    results = dict(development_oof={k: checked_score(v) for k, v in oof.items()},
                   test={k: checked_score(v) for k, v in scored.items()},
                   original_independent_v9=checked_score(full8), selected=selected,
                   per_model={k: {m: checked_score([r for r in v if r['model'] == m])
                                  for m in TEST} for k, v in scored.items()},
                   fit_contexts=len(engine.cache), failures=len(engine.failures),
                   hardware_runs=0, test_labels_previously_known=True)
    c.save(OUT / 'predictions-vs-actuals.json', {'development_oof': oof, 'test': scored})
    c.save(OUT / 'metrics.json', results)
    print(c.json.dumps({k: v for k, v in results.items() if k != 'per_model'}, indent=2))


if __name__ == '__main__':
    main()
