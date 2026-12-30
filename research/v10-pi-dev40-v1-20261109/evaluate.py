"""All-40 Pi development analysis with the existing family-grouped regression."""
from pathlib import Path
import gzip
import importlib.util
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HELPERS = HERE.parent / 'v10-pi-family-covered34-v1-20261109/evaluate.py'
spec = importlib.util.spec_from_file_location('pi_retrospective_helpers', HELPERS)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
c, study = prior.c, prior.study
OUT = ROOT / 'artifacts/analysis' / HERE.name


def prepare():
    train, remaining = prior.prepare()
    audit = c.read(prior.AUDIT / 'audit.json')
    cells = {prior.condition_key(r): r for r in audit['condition_means']}
    by_id = {r['run_id']: r for r in audit['runs']}
    for r in remaining:
        cell = cells[prior.condition_key(r)]
        runs = [by_id[i] for i in r['repeat_run_ids']]
        train.append(dict(r, targets=prior.targets(runs, cell)))
    rows = sorted((dict(r, role='development40') for r in train), key=lambda r: r['condition_id'])
    models = {r['model'] for r in rows}
    repeats = [i for r in rows for i in r['repeat_run_ids']]
    c.require(len(rows) == 120 and len(models) == 40 and
              len({r['family_group'] for r in rows}) == 20 and
              {prior.condition_key(r) for r in rows} == {(m, b) for m in models for b in (1, 2, 4)} and
              len(repeats) == len(set(repeats)) == 360, 'Incomplete 40-CNN development grid')
    return rows


def predict_constant_quotient(engine, train, evaluation):
    _, _, candidate = c.references()
    values, fit_id = engine.forecast(train, evaluation, 'time', candidate)
    c.require(values is not None, 'Fixed time forecast failed')
    state = next(s for s in engine.cache.values() if s is not None and s['fit_id'] == fit_id)
    ordered_train = sorted(train, key=lambda r: r['condition_id'])
    prior.verify.audit_state(state, ordered_train, {})
    prior.verify.close(values, prior.verify.replay(state, evaluation))
    quotient = statistics.median(r['targets'][c.QUOTIENT]['mean'] for r in train)
    return [dict(model=r['model'], batch_size=r['batch_size'], family_group=r['family_group'],
                 predicted=ms * quotient / 1000, fit_id=fit_id,
                 predicted_pipeline_ms_per_image=ms, training_median_quotient=quotient)
            for r, ms in zip(evaluation, values, strict=True)]


def evaluate(engine, train, evaluation, selected):
    predictions = {
        'V8_joint': prior.predict(engine, train, evaluation, selected),
        'fixed_C_sum': prior.predict(engine, train, evaluation, prior.FIXED),
        'D_constant_quotient': predict_constant_quotient(engine, train, evaluation),
    }
    return {method: [dict(p, actual=r['targets'][c.ENERGY]['mean'])
                     for p, r in zip(values, evaluation, strict=True)]
            for method, values in predictions.items()}


def main():
    rows = prepare()
    eligible = {r['condition_id']: r for r in rows}
    OUT.mkdir(parents=True, exist_ok=False)
    c.save(OUT / 'registration.json', dict(
        source_sha256={str(p.relative_to(ROOT)): c.sha(p) for p in
                       (c.REG/'seal.json', prior.AUDIT/'seal.json', c.OUT/'forecast-seal.json')},
        specification_sha256=c.sha(HERE/'SPEC.md'), code_sha256=c.sha(Path(__file__)),
        helpers_sha256=c.sha(HELPERS),
        models={r['model']: r['family_group'] for r in rows}, conditions=120,
        raw_runs=360, original_test_labels_reused=True, independent_test=False))

    def train_guard(train, y):
        c.require(bool(train) and len(train) == len(y) and
                  all(eligible.get(r['condition_id']) is r for r in train) and
                  c.np.isfinite(y).all() and (c.np.asarray(y) > 0).all(),
                  'Only valid registered Pi 40-CNN development rows may fit')

    c.train_guard = train_guard
    c.fit_v8 = c.bind(c.v8.fit, train_guard=train_guard)
    oof = {}
    selections = {}
    with gzip.open(OUT / 'fits.jsonl.gz', 'wt') as stream:
        engine = study.Engine(stream)
        for family, train, evaluation in c.folds(rows):
            c.split_guard(train, evaluation)
            selection = study.tune(engine, train)
            route = selection['selected']['V8_joint']
            selections[family] = dict(route=route, inner_scores=selection['scores'])
            for method, records in evaluate(engine, train, evaluation, route).items():
                oof.setdefault(method, []).extend(records)
        selection = study.tune(engine, rows)
        route = selection['selected']['V8_joint']
        selections['full40'] = dict(route=route, inner_scores=selection['scores'])
        apparent = evaluate(engine, rows, rows, route)
    expected = {prior.condition_key(r) for r in rows}
    for result in (oof, apparent):
        for records in result.values():
            c.require(len(records) == 120 and {prior.condition_key(r) for r in records} == expected,
                      'Incomplete prediction grid')
    scores = dict(grouped_development_oof={k: prior.checked_score(v) for k, v in oof.items()},
                  full40_apparent_fit={k: prior.checked_score(v) for k, v in apparent.items()},
                  full40_selected=route, fit_contexts=len(engine.cache),
                  failure_count=len(engine.failures), hardware_runs=0, independent_test=False)
    c.save(OUT / 'selections.json', selections)
    c.save(OUT / 'failures.json', engine.failures)
    c.save(OUT / 'predictions.json', {'grouped_development_oof': oof, 'full40_apparent_fit': apparent})
    c.save(OUT / 'metrics.json', scores)
    print(c.json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
