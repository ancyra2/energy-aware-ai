"""Independent numerical replay for G long; no estimator fitting or hardware."""
import ast
import sys
import models
from common import *

# Reuse already-reviewed independent arithmetic, not the fit/predict implementation.
# Compile only these pure function definitions; no earlier program or imports run.
PURE = ('close', 'scalar_scores', 'replay', 'physics_replay', 'audit_state', 'audit_regrets', 'audit_ood')
source = ast.parse((ROOT/'research/v8-energy-v1-20261106/verify.py').read_text())
nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in PURE]
assert len(nodes) == len(PURE)
exec(compile(ast.Module(body=nodes, type_ignores=[]), '<reused-independent-v8-arithmetic>', 'exec'), globals())

def raw_audit():
    records, means = [], {}
    for cohort, review, raw_dir in [
        ('historical20', ROOT/'artifacts/analysis/gpu-g-large-batch-review-v1-20261105', ROOT/'artifacts/diagnostics/gpu-g-large-batch-v1-20261105'),
        ('additional6_retrospective', REVIEW, ROOT/'artifacts/diagnostics/gpu-g-six-transfer-v1-20261105'),
    ]:
        runs = read(review/'runs.json')
        assert len(runs) == (240 if cohort == 'historical20' else 72)
        for r in runs:
            job = r['job']
            outcome = read(raw_dir/job['id']/'outcome.json')
            raw = read(Path(outcome['inference_json']))
            e = outcome['energy']
            n = raw['statistics']['measured_images']
            assert n == e['processed_images'] == 12288
            assert n == sum(b['batch_size_actual'] for b in raw['batches'])
            assert raw['runtime_metadata']['config']['batch_size'] == job['entry']['batch_size']
            energy = (e['end']['energy_mj']-e['start']['energy_mj'])/1000
            close(energy, r['energy_j'])
            close(energy, e['energy_j'])
            assert e['start'] == r['raw_start'] and e['end'] == r['raw_end']
            calls = r['api_audit']
            assert calls['all_api_counts']['nvmlDeviceGetTotalEnergyConsumption'] == 2
            assert calls['interval_api_counts'].get('nvmlDeviceGetTotalEnergyConsumption', 0) == 0
            means.setdefault((cohort, job['entry']['model'], job['entry']['batch_size']), []).append(energy/n)
            records.append(dict(cohort=cohort, model=job['entry']['model'], batch=job['entry']['batch_size'], job=job['id'],
                counter_j=energy, processed_images=n, energy_j_per_image=energy/n, inference_file=str(Path(outcome['inference_json']).relative_to(ROOT)),
                checkpoint_sha256=raw['runtime_metadata']['checkpoint_sha256']))
    for r in historical_rows()+transfer_rows():
        values = means[r['cohort'], r['model'], r['batch_size']]
        assert len(values) == 3
        close(sorted(values), sorted(r['targets'][ENERGY]['values']))
        close(st.mean(values), r['targets'][ENERGY]['mean'])
        assert all(x['checkpoint_sha256'] == r['checkpoint_sha256'] for x in records if x['cohort'] == r['cohort'] and x['model'] == r['model'])
    if not (OUT/'raw-normalization-audit.json').exists():
        save(OUT/'raw-normalization-audit.json', records)
    return len(records)

def audit():
    reg = read(OUT/'registration.json')
    verify_hashes(reg['sources'])
    rows, test = historical_rows(), transfer_rows()
    byid = {r['condition_id']: r for r in rows+test}
    split_guard(rows, test)
    raw_count = raw_audit()
    archive = Archive()
    states, index = {}, {}
    with gzip.open(OUT/'fits.jsonl.gz', 'rt') as stream:
        for line in stream:
            s = json.loads(line)
            train = [byid[i] for i in s['training_condition_ids']]
            train_guard(train, [r['targets'][ENERGY]['mean'] for r in train])
            audit_state(s, train, archive)
            states[s['fit_id']] = s
            index[s['candidate']['id'], tuple(s['training_condition_ids'])] = s
    assert len(states) == 444
    choices = read(OUT/'selections.json')
    assert len(choices) == 9
    for selection in choices:
        train = [byid[i] for i in selection['training_ids']]
        scores = {c['id']: [] for c in models.matrix()}
        for family, tr, te in timing.folds(train):
            split_guard(tr, te)
            for c in models.matrix():
                values = replay(index[c['id'], tuple(r['condition_id'] for r in tr)], te)
                loss = st.mean(abs(p-r['targets'][ENERGY]['mean']) for p, r in zip(values, te, strict=True))
                close(loss, next(t['mae'] for t in selection['trials'][c['id']] if t['family'] == family))
                scores[c['id']].append(loss)
        for cid, losses in scores.items():
            close(selection['scores'][cid], st.mean(losses))
        for alias, cs in models.groups(models.matrix()).items():
            assert selection['chosen'][alias] == min(cs, key=lambda c: st.mean(scores[c['id']]))['id']
        bases = {}
        for cid in ('physics_proxy_2', 'physics_proxy_4'):
            bases[cid] = st.mean(st.mean(abs(p-r['targets'][ENERGY]['mean']) for p, r in zip(physics_replay(archive.get(tr, cid), te), te, strict=True)) for _, tr, te in timing.folds(train))
            close(bases[cid], selection['base_scores'][cid])
        assert selection['selected_base'] == min(bases, key=bases.get)
    final = read(OUT/'final-models.json')
    assert sha(OUT/'final-models.json') == read(OUT/'model-seal.json')['sha256']
    assert final['chosen'] == next(s['chosen'] for s in choices if len(s['training_ids']) == 80)
    assert sha(OUT/'transfer-forecasts.json') == read(OUT/'forecast-seal.json')['sha256']
    forecasts = read(OUT/'transfer-forecasts.json')
    assert all(p['actual'] is None for p in forecasts)
    final_states = {s['candidate']['id']: s for s in final['states']}
    product = {}
    with gzip.open(PRODUCT/'fits.jsonl.gz', 'rt') as stream:
        for line in stream:
            s = json.loads(line)
            product[s['candidate']['id'], tuple(sorted(s['training_condition_ids']))] = s
    time_states = {}
    with gzip.open(BASE/'gpu_g_large/pipeline_ms_per_image/fits.jsonl.gz', 'rt') as stream:
        for line in stream:
            s = json.loads(line)
            if s['candidate']['id'] == 'physics_proxy_3':
                time_states[tuple(sorted(s['training_condition_ids']))] = s
    assert len(time_states) == 37
    predictions = read(OUT/'predictions.json')
    for p in predictions:
        r = byid[p['condition_id']]
        tr = rows if p['cohort'] != 'historical_oof' else [t for t in rows if t['family_group'] != r['family_group']]
        split_guard(tr, [r])
        ids = tuple(sorted(t['condition_id'] for t in tr))
        close(p['actual'], r['targets'][ENERGY]['mean'])
        if p.get('reference') is None:
            s = states[p['fit_id']]
            assert tuple(sorted(s['training_condition_ids'])) == ids
            close(p['predicted'], replay(s, [r])[0])
        elif p['reference'] == 'G_product':
            ts = time_states[ids]
            assert set(ts['training_condition_ids']) == set(ids)
            seconds = timing.predict(ts, [r])['values'][0]/1000
            if p['candidate_id'] is None:
                q = st.median(t['targets'][ENERGY]['mean']/(t['targets']['pipeline_ms_per_image']['mean']/1000) for t in tr)
            else:
                qs = product[p['candidate_id'], ids]
                assert set(qs['training_condition_ids']) == set(ts['training_condition_ids'])
                q = timing.predict(qs, [r])['values'][0]
            close(q*seconds, p['predicted'])
            close(seconds, p['timing_prediction_s'])
        elif p['method'] == 'Training_median':
            close(p['predicted'], st.median(t['targets'][ENERGY]['mean'] for t in tr))
        else:
            s = archive.get(tr, p['candidate_id'])
            close(p['predicted'], timing.predict(s, [r])['values'][0])
    byforecast = {(p['method'], p['condition_id']): p for p in predictions if p['cohort'] != 'historical_oof'}
    for p in forecasts:
        close(p['predicted'], byforecast[p['method'], p['condition_id']]['predicted'])
    metric_rows = read(OUT/'metrics.json')
    for m in metric_rows:
        pp = [p for p in predictions if p['method'] == m['method'] and p['cohort'] == m['cohort']]
        if m['scope'] != 'pooled':
            key = {'family': 'family_group', 'model': 'model', 'batch': 'batch_size'}[m['scope']]
            pp = [p for p in pp if p[key] == m['group']]
        for key, value in scalar_scores(pp).items():
            if value is None:
                assert m[key] is None
            else:
                close(value, m[key])
    regrets = read(OUT/'regret.json')
    audit_regrets(rows, predictions, regrets)
    ood = read(OUT/'ood.json')
    audit_ood(rows, byid, ood)
    assert len(ood) == 520
    assert not read(OUT/'failures.json')
    verify_hashes(reg['sources'])
    assert not {'torch', 'torchvision', 'pynvml'} & set(sys.modules)
    result = dict(status='passed', states_checked=len(states), selections_checked=len(choices), predictions_checked=len(predictions),
        metric_rows_checked=len(metric_rows), regrets_checked=len(regrets), ood_records_checked=len(ood), raw_runs_reconstructed=raw_count,
        protected_inputs_unchanged=len(reg['sources']), hardware_runs=0, short_measurements=0,
        limitations='Independent new-V8 coefficient arithmetic/KKT; frozen G nonphysics baselines replay their existing prediction implementation.')
    if (OUT/'independent-verification.json').exists():
        assert result == read(OUT/'independent-verification.json')
    else:
        save(OUT/'independent-verification.json', result)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    audit()
