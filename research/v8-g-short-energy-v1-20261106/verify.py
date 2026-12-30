"""Independent short-study arithmetic, isolation and source audits; no fitting."""
import ast
from collections import Counter
import models
import study
from common import *
from run_v2 import FINAL, adapt

PURE = ('close', 'scalar_scores', 'replay', 'physics_replay', 'audit_state', 'audit_regrets', 'audit_ood')
source = ast.parse((ROOT/'research/v8-energy-v1-20261106/verify.py').read_text())
nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in PURE]
assert len(nodes) == len(PURE)
exec(compile(ast.Module(body=nodes, type_ignores=[]), '<independent-v8-arithmetic>', 'exec'), globals())

def raw_audit(rows):
    values, evidence = {}, []
    for cohort in ('historical20', 'additional6_retrospective'):
        runs = read(review_path(cohort)/'runs.json')
        assert len(runs) == (180 if cohort == 'historical20' else 54)
        for r in runs:
            outcome = read(raw_dir(cohort)/r['job']['id']/'outcome.json')
            raw = read(Path(outcome['inference_json']))
            e = outcome['energy']
            n = raw['statistics']['measured_images']
            assert n == e['processed_images'] == 300
            assert n == sum(b['batch_size_actual'] for b in raw['batches'])
            batch = r['job']['entry']['batch_size']
            assert raw['runtime_metadata']['config']['batch_size'] == batch
            assert raw['runtime_metadata']['config']['warmup']*batch == 40
            energy = (e['end']['energy_mj']-e['start']['energy_mj'])/1000
            close(energy, r['energy_j'])
            close(energy, e['energy_j'])
            assert e['start'] == r['raw_start'] and e['end'] == r['raw_end']
            lo, hi = r['pipeline_anchors_ns']
            close((hi-lo)/1e9, r['pipeline_s'])
            close(r['pipeline_s'], raw['statistics']['wall_clock_measured_duration_s'])
            assert r['api_audit']['all_api_counts']['nvmlDeviceGetTotalEnergyConsumption'] == 2
            assert r['api_audit']['interval_api_counts'].get('nvmlDeviceGetTotalEnergyConsumption', 0) == 0
            key = cohort, r['job']['entry']['model'], batch
            values.setdefault(key, []).append(dict(energy=energy/n, time=r['pipeline_s']*1000/n, checkpoint=raw['runtime_metadata']['checkpoint_sha256']))
            evidence.append(dict(cohort=cohort, job_id=r['job']['id'], model=key[1], batch=batch, processed_images=n, energy_j=energy,
                energy_j_per_image=energy/n, endpoint_calls=2, interval_energy_queries=0))
    for r in rows:
        vv = values[r['cohort'], r['model'], r['batch_size']]
        assert len(vv) == 3 and all(v['checkpoint'] == r['checkpoint_sha256'] for v in vv)
        close(sorted(v['energy'] for v in vv), sorted(r['targets'][ENERGY]['values']))
        close(st.mean(v['energy'] for v in vv), r['targets'][ENERGY]['mean'])
        close(st.mean(v['time'] for v in vv), r['targets'][TIME]['mean'])
        close(r['targets'][Q]['mean'], r['targets'][ENERGY]['mean']/(r['targets'][TIME]['mean']/1000))
    path = FINAL/'raw-normalization-audit.json'
    if path.exists():
        assert read(path) == evidence
    else:
        save(path, evidence)
    return len(evidence)

def audit_reference(s, train):
    """Independently reconstruct linear reference coefficients/physics KKT."""
    c = s['candidate']
    target = s['target']
    y = np.array([r['targets'][target]['mean'] for r in train])
    raw = np.array([[r['features'][k] for k in s['columns']] for r in train])
    close(raw.min(0), s['raw_min'])
    close(raw.max(0), s['raw_max'])
    if c['method'] in ('physics_proxy', 'hybrid'):
        p = s['physics']
        x = np.array([[math.exp(r['features'][k]) for k in ('ln_total_macs', 'ln_amortized_proxy_bytes')] for r in train])/p['medians']
        losses = []
        for trial in p['rate_trials']:
            shape = np.maximum(trial['rate']*x[:, 0], x[:, 1]) if p['shape'] == 'max' else trial['rate']*x[:, 0]+x[:, 1]
            z = np.column_stack((np.ones(len(train)), shape, [1/r['batch_size'] for r in train])) if p['inverse_overhead'] else np.column_stack((np.ones(len(train)), shape))
            b = np.array(trial['coefficients'])
            assert (b >= 0).all()
            grad = z.T@(z@b-y)
            norm = np.maximum(1., np.linalg.norm(z, axis=0)*np.linalg.norm(y))
            # Complementarity has squared-target units: quotient (~100 J/s),
            # milliseconds and Joules need the same relative objective tolerance.
            assert max(np.maximum(-grad, 0)/norm) < 1e-9
            assert max(abs(grad*b))/max(1., float(y@y)) < 1e-9
            close(trial['sse'], float(np.sum((z@b-y)**2)))
            losses.append(trial['sse'])
        assert p['rate'] == p['rate_trials'][int(np.argmin(losses))]['rate']
        if c['method'] == 'physics_proxy':
            return
        logy = np.log(y/physics_replay(s, train))
    else:
        logy = np.log(y)
    if c['method'] not in ('ridge', 'v5_procedure', 'additive_spline', 'hybrid'):
        return
    if c['method'] == 'additive_spline':
        x = np.column_stack((raw, np.maximum(raw[:, :3]-s['knots'], 0)))
        close(s['knots'], np.quantile(raw[:, :3], c['parameters']['quantile'], axis=0))
    else:
        x = raw
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1
    close(mu, s['means'])
    close(sd, s['scales'])
    close(float(logy.mean()), s['intercept'])
    z = (x-mu)/sd
    a = np.vstack((z, math.sqrt(c['parameters']['alpha'])*np.eye(z.shape[1])))
    rhs = np.r_[logy-logy.mean(), np.zeros(z.shape[1])]
    beta = np.linalg.lstsq(a, rhs, rcond=None)[0]
    close(beta, s['coefficients'], atol=1e-9)

def main():
    reg = read(FINAL/'registration.json')
    verify_hashes(reg['sources'])
    rows = read(FINAL/'historical-rows.json')
    test = read(FINAL/'transfer-rows.json')
    byid = {r['condition_id']: r for r in rows+test}
    assert len(rows) == 60 and len(test) == 18
    split_guard(rows, test)
    raw_count = raw_audit(rows+test)
    states, index, counts = {}, {}, Counter()
    with gzip.open(FINAL/'fits.jsonl.gz', 'rt') as stream:
        for line in stream:
            s = json.loads(line)
            states[s['fit_id']] = s
            index[s['fit_kind'], s['target'], s['candidate']['id'], tuple(sorted(s['training_condition_ids']))] = s
    class ShortArchive:
        def get(self, train, cid):
            return index['reference', ENERGY, cid, tuple(sorted(r['condition_id'] for r in train))]
    archive = ShortArchive()
    for s in states.values():
        train = [byid[i] for i in s['training_condition_ids']]
        train_guard(train, [r['targets'][s['target']]['mean'] for r in train])
        if s['fit_kind'] == 'v8':
            audit_state(s, train, archive)
            counts['v8'] += 1
        else:
            audit_reference(s, train)
            counts[s['target']] += 1
    assert len(states) == 2701 and counts['v8'] == 444 and counts[ENERGY] == 1184 and counts[TIME] == 37 and counts[Q] == 1036
    def pred(train, test, c, kind='reference', target=ENERGY):
        s = index[kind, target, c['id'], tuple(sorted(r['condition_id'] for r in train))]
        return replay(s, test).tolist() if kind == 'v8' else timing.predict(s, test)['values']
    choices = read(FINAL/'selections.json')
    assert len(choices) == 9
    cs, refs, v8 = study.reference_matrix(), timing.reference_matrix(), models.matrix()
    groups = {**{k: ('reference', cc) for k, cc in study.reference_groups().items()}, **{k: ('v8', cc) for k, cc in models.groups(v8).items()},
        'G_Physics_pair': ('reference', [c for c in cs if c['id'] in ('physics_proxy_2', 'physics_proxy_4')]),
        'G_D_energy_selected': ('product', cs), 'G_D_ridge': ('product', [c for c in cs if c['method'] == 'ridge'])}
    for selection in choices:
        train = [byid[i] for i in selection['training_ids']]
        scores = {}
        quotient_losses = {c['id']: [] for c in cs}
        for trial in selection['trials']:
            kind, cid = trial['kind'], trial['candidate_id']
            c = next(c for c in (v8 if kind == 'v8' else cs+refs) if c['id'] == cid)
            losses = []
            for family, tr, te in timing.folds(train):
                split_guard(tr, te)
                values = pred(tr, te, c, 'v8' if kind == 'v8' else 'reference', Q if kind == 'product' else ENERGY)
                if kind == 'product':
                    seconds = np.array(pred(tr, te, next(c for c in cs if c['id'] == TIME_ROUTE), target=TIME))/1000
                    quotient_losses[cid].append(st.mean(abs(p-r['targets'][Q]['mean']) for p, r in zip(values, te, strict=True)))
                    values = np.array(values)*seconds
                loss = st.mean(abs(p-r['targets'][ENERGY]['mean']) for p, r in zip(values, te, strict=True))
                close(loss, next(t['mae'] for t in trial['inner'] if t['family'] == family))
                losses.append(loss)
            scores[kind, cid] = st.mean(losses)
            close(scores[kind, cid], trial['equal_family_mae'])
        for alias, (kind, cc) in groups.items():
            assert selection['choices'][alias]['candidate_id'] == min(cc, key=lambda c: scores[kind, c['id']])['id']
        for cid, vv in quotient_losses.items():
            close(vv, selection['quotient_losses'][cid])
        assert selection['choices']['G_D_quotient_selected']['candidate_id'] == min(cs, key=lambda c: st.mean(quotient_losses[c['id']]))['id']
    final = read(FINAL/'final-models.json')
    assert final['choices'] == next(s['choices'] for s in choices if len(s['training_ids']) == 60)
    assert sha(FINAL/'final-models.json') == read(FINAL/'model-seal.json')['sha256']
    assert sha(FINAL/'transfer-forecasts.json') == read(FINAL/'forecast-seal.json')['sha256']
    forecasts = read(FINAL/'transfer-forecasts.json')
    assert all(p['actual'] is None for p in forecasts)
    predictions = read(FINAL/'predictions.json')
    for p in predictions:
        r = byid[p['condition_id']]
        tr = rows if p['cohort'] != 'historical_oof' else [t for t in rows if t['family_group'] != r['family_group']]
        split_guard(tr, [r])
        ids = {t['condition_id'] for t in tr}
        close(p['actual'], r['targets'][ENERGY]['mean'])
        if p['fit_id'] is not None:
            s = states[p['fit_id']]
            assert set(s['training_condition_ids']) == ids
            v = replay(s, [r])[0] if s['fit_kind'] == 'v8' else timing.predict(s, [r])['values'][0]
        else:
            v = st.median(t['targets'][Q if p['timing_fit_id'] else ENERGY]['mean'] for t in tr)
        if p['timing_fit_id']:
            ts = states[p['timing_fit_id']]
            assert set(ts['training_condition_ids']) == ids and ts['candidate']['id'] == TIME_ROUTE and ts['target'] == TIME
            v *= timing.predict(ts, [r])['values'][0]/1000
        close(v, p['predicted'])
    scored = {(p['method'], p['condition_id']): p for p in predictions if p['cohort'] != 'historical_oof'}
    for p in forecasts:
        close(p['predicted'], scored[p['method'], p['condition_id']]['predicted'])
    metric_rows = read(FINAL/'metrics.json')
    for m in metric_rows:
        pp = [p for p in predictions if p['method'] == m['method'] and p['cohort'] == m['cohort']]
        if m['scope'] != 'pooled':
            key = {'family': 'family_group', 'model': 'model', 'batch': 'batch_size'}[m['scope']]
            pp = [p for p in pp if p[key] == m['group']]
        for k, v in scalar_scores(pp).items():
            if v is None:
                assert m[k] is None
            else:
                close(v, m[k])
    regrets, ood = read(FINAL/'regret.json'), read(FINAL/'ood.json')
    audit_regrets(rows, predictions, regrets)
    audit_ood(rows, byid, ood)
    assert len(ood) == 390
    assert not read(FINAL/'failures.json')
    verify_hashes(reg['sources'])
    result = dict(status='passed', states_checked=len(states), state_types=dict(counts), selections_checked=len(choices), predictions_checked=len(predictions),
        metric_rows_checked=len(metric_rows), regrets_checked=len(regrets), ood_checked=len(ood), raw_runs_reconstructed=raw_count,
        protected_inputs_unchanged=len(reg['sources']), hardware_runs=0, old_models_changed=False,
        limitation='Reference GP/KRR/Elastic prediction replay uses original implementation; V8/linear/residual coefficients and physics KKT independently checked.')
    path = FINAL/'independent-verification.json'
    if path.exists():
        assert read(path) == result
    else:
        save(path, result)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
