"""Refit the V9 regression on the retrospective 30-CNN Pi development split."""
from pathlib import Path
import gzip
import importlib.util
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent / 'v10-pi-family-covered34-v1-20261109/evaluate.py'
spec = importlib.util.spec_from_file_location('pi_retrospective_helpers', PRIOR)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
c, study = prior.c, prior.study

OUT = ROOT / 'artifacts/analysis' / HERE.name
EXCLUDED = {'resnet34', 'res2net50_48w_2s', 'cspresnet50', 'dla34'}
MOVED = {'resnet18': 'resnet50', 'densenet121': 'densenet169'}
ORIGINAL_GUARD = c.train_guard


def key(row):
    return row['model'], row['batch_size']


def guard(rows, y):
    ORIGINAL_GUARD(rows, y)
    c.require(not ({r['model'] for r in rows} & MOVED.keys()),
              'Moved test CNN entered training')


def prepare():
    study.check()
    c.verify_hashes(c.read(prior.AUDIT / 'seal.json')['files'])
    c.verify_hashes(c.read(c.OUT / 'forecast-seal.json')['files'])
    dev32 = c.read(c.REG / 'rows.json')
    audit = c.read(prior.AUDIT / 'audit.json')
    statics = {key(r): r for r in c.read(c.FEATURE / 'holdout-static-model-batch.json')}
    train = [r for r in dev32 if r['model'] not in MOVED]
    test = [{k: r[k] for k in ('model', 'batch_size', 'family_group', 'features',
                               'v6_features', 'new_features', 'checkpoint_sha256', 'repeat_run_ids')}
            for r in dev32 if r['model'] in MOVED]
    train_groups = {r['model']: r['family_group'] for r in train}
    c.require(all(train_groups[MOVED[r['model']]] == r['family_group'] for r in test),
              'A moved test CNN lost its development lineage')
    run_by_id = {r['run_id']: r for r in audit['runs']}
    frozen = {key(r): r for r in c.read(c.OUT / 'forecasts.json')}
    for cell in audit['condition_means']:
        model, batch = key(cell)
        if model in EXCLUDED:
            continue
        f = statics[model, batch]
        ids = cell['run_ids']
        runs = [run_by_id[i] for i in ids]
        c.require(f['checkpoint_sha256'] == frozen[model, batch]['checkpoint_sha256'] and
                  len(ids) == 3 and [r['repeat_index'] for r in runs] == [1, 2, 3] and
                  all(r['checkpoint_sha256'] == f['checkpoint_sha256'] and
                      key(r) == (model, batch) and r['processed_images'] == 300 for r in runs),
                  'Unexpected saved Pi test run')
        group, relative = prior.TEST[model]
        c.require(train_groups[relative] == group, 'Missing related development model')
        test.append(dict(model=model, batch_size=batch, family_group=group, repeat_run_ids=ids,
                         checkpoint_sha256=f['checkpoint_sha256'], features=f['v6_features'],
                         v6_features=f['v6_features'], new_features=f['new_features']))
    retained = {r['model'] for r in frozen.values()} - EXCLUDED
    c.require(len(train_groups) == 30 and len(train) == 90 and
              len(test) == 18 and {key(r) for r in test} ==
              {(m, b) for m in retained | MOVED.keys() for b in (1, 2, 4)},
              'Incomplete 30 plus 6 architecture grid')
    ids = [i for r in train + test for i in r['repeat_run_ids']]
    c.require(len(ids) == len(set(ids)) == 324 and
              not ({r['model'] for r in test} & train_groups.keys()), 'Split leakage')
    return train, test, retained


def main():
    train, test, retained = prepare()
    OUT.mkdir(parents=True, exist_ok=False)
    c.save(OUT/'split.json', dict(
        development={r['model']: r['family_group'] for r in train},
        test={r['model']: r['family_group'] for r in test},
        excluded=sorted(EXCLUDED), moved_from_development=MOVED,
        specification_sha256=c.sha(HERE/'SPEC.md'), code_sha256=c.sha(Path(__file__)),
        helpers_sha256=c.sha(PRIOR),
        source_sha256={str(p.relative_to(ROOT)): c.sha(p) for p in
                       (c.REG/'seal.json', prior.AUDIT/'seal.json', c.OUT/'forecast-seal.json')},
        test_labels_previously_known=True))
    c.train_guard = guard
    c.fit_v8 = c.bind(c.v8.fit, train_guard=guard)
    oof = []
    selections = {}
    with gzip.open(OUT/'fits.jsonl.gz', 'wt') as stream:
        engine = study.Engine(stream)
        for family, tr, te in c.folds(train):
            c.split_guard(tr, te)
            selection = study.tune(engine, tr)
            route = selection['selected']['V8_joint']
            selections[family] = dict(route=route, inner_scores=selection['scores'])
            oof.extend(dict(r, actual=label['targets'][c.ENERGY]['mean'])
                       for r, label in zip(prior.predict(engine, tr, te, route), te, strict=True))
        selection = study.tune(engine, train)
        route = selection['selected']['V8_joint']
        selections['full30'] = dict(route=route, inner_scores=selection['scores'])
        forecasts = prior.predict(engine, train, test, route)
    c.save(OUT/'selections.json', selections)
    c.save(OUT/'failures.json', engine.failures)
    c.save(OUT/'test-predictions.json', forecasts)
    audit = c.read(prior.AUDIT/'audit.json')
    actual = {key(r): r['mean_j_per_image'] for r in audit['condition_means'] if r['model'] in retained}
    actual.update({key(r): r['targets'][c.ENERGY]['mean'] for r in c.read(c.REG/'rows.json')
                   if r['model'] in MOVED})
    c.require(len(actual) == len(forecasts) == 18 and len(oof) == 90, 'Missing score inputs')
    test_scores = [dict(r, actual=actual[key(r)]) for r in forecasts]
    common = [r for r in test_scores if r['model'] in retained]
    frozen = {key(r): r['predicted_j_per_image'] for r in c.read(c.OUT/'forecasts.json')
              if r['model'] in retained}
    reference = [dict(r, predicted=frozen[key(r)]) for r in common]
    for r in reference:
        r.pop('fit_id')
        r['route'] = 'v9_frozen_C_sum'
    c.save(OUT/'predictions-vs-actuals.json', dict(development_oof=oof, test=test_scores,
                                                  frozen_v9_same_four=reference))
    scores = dict(development_oof=prior.checked_score(oof), test=prior.checked_score(test_scores),
                  test_same_four=prior.checked_score(common), frozen_v9_same_four=prior.checked_score(reference),
                  selected=route, fit_contexts=len(engine.cache), failures=len(engine.failures),
                  hardware_runs=0, per_model={m: prior.checked_score([r for r in test_scores if r['model'] == m])
                                              for m in sorted({r['model'] for r in test_scores})})
    c.save(OUT/'metrics.json', scores)
    print(c.json.dumps({k: v for k, v in scores.items() if k != 'per_model'}, indent=2))


if __name__ == '__main__':
    main()
