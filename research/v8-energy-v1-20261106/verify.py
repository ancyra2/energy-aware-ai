"""Independent numerical audit; no fitting calls, GPU or mutable prior output."""
import math
import statistics as st
import models
from common import *
from resume import RECOVERY, joined_adapter

def close(a, b, atol=2e-10, rtol=2e-9):
    np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)

def scalar_scores(pp):
    y = [p['actual'] for p in pp]
    e = [p['predicted']-p['actual'] for p in pp]
    ape = [100*abs(v)/a for v, a in zip(e, y, strict=True)]
    groups = sorted({p['family_group'] for p in pp})
    fm = [st.mean(abs(p['predicted']-p['actual']) for p in pp if p['family_group'] == g) for g in groups]
    fp = [st.mean(100*abs(p['predicted']-p['actual'])/p['actual'] for p in pp if p['family_group'] == g) for g in groups]
    var = math.fsum((v-st.mean(y))**2 for v in y)
    return dict(n=len(y), mae=st.mean(abs(v) for v in e), rmse=math.sqrt(st.mean(v*v for v in e)),
                r2=1-math.fsum(v*v for v in e)/var if var else None, mape_percent=st.mean(ape),
                median_ape_percent=st.median(ape), equal_family_mae=st.mean(fm),
                worst_family_mae=max(fm), worst_family_mape_percent=max(fp), nonpositive_predictions=sum(p['predicted'] <= 0 for p in pp))

def replay(state, rows):
    c = state['candidate']
    x = models.design(rows, c)
    if c['kind'] == 'B':
        return np.column_stack((np.ones(len(rows)), x/np.array(state['scale'])))@np.array(state['beta'])
    z = (x-np.array(state['mean']))/np.array(state['scale'])
    result = np.exp(state['intercept']+z@np.array(state['beta']))
    if c['kind'] == 'C':
        # Independent arithmetic for the reused V7 physics function.
        result *= physics_replay(state['base'], rows)
    return result

def physics_replay(state, rows):
    p = state['physics']
    x = np.array([[math.exp(r['features'][k]) for k in ('ln_total_macs', 'ln_amortized_proxy_bytes')] for r in rows])/p['medians']
    cost = np.maximum(p['rate']*x[:, 0], x[:, 1]) if p['shape'] == 'max' else p['rate']*x[:, 0]+x[:, 1]
    z = np.column_stack((np.ones(len(rows)), cost, [1/r['batch_size'] for r in rows])) if p['inverse_overhead'] else np.column_stack((np.ones(len(rows)), cost))
    return z@p['coefficients']

def audit_state(state, train, archive):
    c = state['candidate']
    y = np.array([r['targets'][ENERGY]['mean'] for r in train])
    x = models.design(train, c)
    close(state['raw_min'], x.min(0))
    close(state['raw_max'], x.max(0))
    if c['kind'] == 'B':
        scale = np.median(x, axis=0)
        scale[scale == 0] = 1
        close(scale, state['scale'])
        z = np.column_stack((np.ones(len(train)), x/scale))
        a = np.vstack((z, np.diag([0.]+[math.sqrt(c['alpha'])]*7)))
        rhs = np.r_[y, np.zeros(8)]
        b = np.array(state['beta'])
        assert (b >= 0).all()
        grad = a.T@(a@b-rhs)
        # Zero-median sparse operator columns retain scale1 by contract, so raw
        # gradients carry MAC-sized units. Check column-normalized dual residual
        # and original-unit complementarity, rather than an absolute MAC gradient.
        normalizer = np.maximum(1., np.linalg.norm(a, axis=0)*np.linalg.norm(rhs))
        assert max(np.maximum(-grad, 0)/normalizer) < 1e-9
        assert max(abs(grad*b)) < 1e-8
        close(state['objective'], sum((a@b-rhs)**2))
    else:
        mean = x.mean(0)
        sd = x.std(0)
        sd[sd == 0] = 1
        close(mean, state['mean'])
        close(sd, state['scale'])
        z = (x-mean)/sd
        if c['kind'] == 'C':
            assert state['base'] == archive.get(train, c['base_id'])
            logs = np.log(y/physics_replay(state['base'], train))
            intercept = 0.
        else:
            logs = np.log(y)
            intercept = float(logs.mean())
        a = np.vstack((z, math.sqrt(c['alpha'])*np.eye(z.shape[1])))
        rhs = np.r_[logs-intercept, np.zeros(z.shape[1])]
        coef = np.linalg.lstsq(a, rhs, rcond=None)[0]
        close(coef, state['beta'])
        close(intercept, state['intercept'])

def audit_raw():
    runs = [r for r in read(OLD/'runs.json') if r['dataset'] in DATASETS]
    assert len(runs) == 468
    lookup = {}
    for r in runs:
        outcome = read(ROOT/r['energy_file'])
        inference = read(ROOT/r['inference_file'])
        raw = outcome['energy']
        n = inference['statistics']['measured_images']
        assert n == raw['processed_images'] == r['processed_images']
        assert inference['run_id'] == r['run_id']
        assert inference['runtime_metadata']['checkpoint_sha256'] == r['checkpoint_sha256']
        assert n == sum(b['batch_size_actual'] for b in inference['batches'])
        energy = (raw['end']['energy_mj']-raw['start']['energy_mj'])/1000
        close(energy, raw['energy_j'])
        close(energy/n, r['energy_j_per_image'])
        lookup[r['run_id']] = energy/n
    for r in joined('historical20')+joined_adapter('additional6_retrospective'):
        values = [lookup[i] for i in r['repeat_run_ids']]
        close(values, r['targets'][ENERGY]['values'])
        close(st.mean(values), r['targets'][ENERGY]['mean'])
    return len(runs)

def audit_regrets(rows, preds, records):
    for record in records:
        pp = [p for p in preds if p['method'] == record['method'] and p['cohort'] == record['cohort'] and p['model'] == record['model']]
        train = rows if record['cohort'] != 'historical_oof' else [r for r in rows if r['family_group'] != pp[0]['family_group']]
        family = sorted({r['family_group'] for r in train})
        batches = sorted({r['batch_size'] for r in train})
        modelnames = sorted({r['model'] for r in train})
        ratios = {}
        for name in modelnames:
            rr = [r for r in train if r['model'] == name]
            minimum = min(r['targets'][ENERGY]['mean'] for r in rr)
            ratios[name] = {r['batch_size']: r['targets'][ENERGY]['mean']/minimum for r in rr}
        policy_scores = {b: st.mean(st.mean(ratios[name][b] for name in modelnames if next(r['family_group'] for r in train if r['model'] == name) == f) for f in family) for b in batches}
        policy = min(batches, key=lambda b: (policy_scores[b], -b))
        pmin = min(p['predicted'] for p in pp)
        predicted = max(p['batch_size'] for p in pp if abs(p['predicted']-pmin) <= 1e-12*max(1., abs(pmin)))
        assert record['choices'] == dict(predicted=predicted, always_smallest=min(batches), always_largest=max(batches), training_policy=policy)
        minimum = min(p['actual'] for p in pp)
        for name, batch in record['choices'].items():
            close(record['regret'][name], next(p['actual'] for p in pp if p['batch_size'] == batch)/minimum-1)

def audit_ood(rows, byid, records):
    features = pool()
    signatures = read(FEATURE/'operator-configurations.json')
    for record in records:
        r = byid[record['condition_id']]
        train = rows if record['cohort'] != 'historical_oof' else [t for t in rows if t['family_group'] != r['family_group']]
        names = sorted({t['model'] for t in train})
        x = np.array([architecture_vector(features[name, 1], record['group']) for name in names])
        sd = x.std(0)
        sd[sd == 0] = 1
        z = (x-x.mean(0))/sd
        nearest = [min(float(np.linalg.norm(a-b)) for j, b in enumerate(z) if j != i) for i, a in enumerate(z)]
        threshold = float(np.quantile(nearest, .95))
        t = np.array(architecture_vector(features[r['model'], 1], record['group']))
        distance = min(float(np.linalg.norm((t-x.mean(0))/sd-a)) for a in z)
        assert record['out_of_range_columns'] == np.flatnonzero((t < x.min(0)) | (t > x.max(0))).tolist()
        close(record['distance_threshold'], threshold)
        close(record['nearest_standardized_distance'], distance)
        assert record['distance_warning'] == (distance > threshold)
        seen = {s for name in names for s in signatures[name]}
        assert record['unseen_operator_configurations'] == sorted(set(signatures[r['model']])-seen)
        assert not record['prediction_clipped'] and not record['batch_out_of_support']

def audit_dataset(dataset):
    dest = RECOVERY/dataset
    rows = [r for r in read(RECOVERY/'historical-rows.json') if r['dataset_id'] == dataset]
    transfer = [r for r in joined_adapter('additional6_retrospective') if r['dataset_id'] == dataset]
    byid = {r['condition_id']: r for r in rows+transfer}
    archive = Archive(dataset)
    states = {}
    index = {}
    with gzip.open(dest/'fits.jsonl.gz', 'rt') as stream:
        for line in stream:
            state = json.loads(line)
            train = [byid[i] for i in state['training_condition_ids']]
            assert all(r['role'] == 'development20' for r in train)
            audit_state(state, train, archive)
            states[state['fit_id']] = state
            index[state['candidate']['id'], tuple(state['training_condition_ids'])] = state
    assert len(states) == 444
    choices = read(dest/'selections.json')
    for selection in choices:
        train = [byid[i] for i in selection['training_ids']]
        scores = {c['id']: [] for c in models.matrix()}
        for family, tr, te in timing.folds(train):
            split_guard(tr, te)
            for c in models.matrix():
                state = index[c['id'], tuple(r['condition_id'] for r in tr)]
                values = replay(state, te)
                loss = st.mean(abs(p-r['targets'][ENERGY]['mean']) for p, r in zip(values, te, strict=True))
                scores[c['id']].append(loss)
                old_loss = next(q['mae'] for q in selection['trials'][c['id']] if q['family'] == family)
                close(loss, old_loss)
        for cid, losses in scores.items():
            close(st.mean(losses), selection['scores'][cid])
        for alias, cs in models.groups(models.matrix()).items():
            expected = min(cs, key=lambda c: st.mean(scores[c['id']]))['id']
            assert selection['chosen'][alias] == expected
        base_scores = {}
        for cid in ('v7_physics_proxy_2', 'v7_physics_proxy_4'):
            losses = []
            for _, tr, te in timing.folds(train):
                values = physics_replay(archive.get(tr, cid), te)
                losses.append(st.mean(abs(p-r['targets'][ENERGY]['mean']) for p, r in zip(values, te, strict=True)))
            base_scores[cid] = st.mean(losses)
        assert selection['selected_base'] == min(base_scores, key=base_scores.get)
    final = read(dest/'final-models.json')
    assert sha(dest/'final-models.json') == read(dest/'final-model-seal.json')['sha256']
    assert final['chosen'] == next(s['chosen'] for s in choices if len(s['training_ids']) == 60)
    assert sha(dest/'transfer-forecasts.json') == read(dest/'forecast-seal.json')['sha256']
    assert all(p['actual'] is None for p in read(dest/'transfer-forecasts.json'))
    timing_entry = next(e for e in read(ROOT/'docs/analysis/v6-candidate-lock-v1-20261103/selection.json')['models'] if e['dataset'] == dataset and e['target'] == 'pipeline_ms_per_image' and e['primary'])
    timing_states = {}
    with gzip.open(ROOT/timing_entry['source_state_archive'], 'rt') as stream:
        for line in stream:
            s = json.loads(line)
            if s['candidate']['id'] == timing_entry['preset']:
                timing_states[tuple(sorted(s['training_condition_ids']))] = s
    predictions = read(dest/'predictions.json')
    for p in predictions:
        r = byid[p['condition_id']]
        close(p['actual'], r['targets'][ENERGY]['mean'])
        train = rows if p['cohort'] != 'historical_oof' else [t for t in rows if t['family_group'] != r['family_group']]
        split_guard(train, [r])
        if p.get('fit_id') or p['candidate_id'] in {c['id'] for c in models.matrix()}:
            state = states[p['fit_id']] if p.get('fit_id') else next(s for s in final['states'] if s['candidate']['id'] == p['candidate_id'])
            assert set(state['training_condition_ids']) == {t['condition_id'] for t in train}
            close(p['predicted'], replay(state, [r])[0])
        elif p['method'] == 'V7_Physics_pair':
            close(p['predicted'], physics_replay(archive.get(train, p['candidate_id']), [r])[0])
        elif p['method'] == 'Training_median':
            close(p['predicted'], st.median(t['targets'][ENERGY]['mean'] for t in train))
        else:
            product = p['method'] in ('V7_D_Product', 'V7_D_Ridge_Product')
            state = archive.get(train, p['candidate_id'], v7.POWER if product else ENERGY)
            value = timing.predict(state, [r])['values'][0]
            if product:
                ts = timing_states[tuple(sorted(t['condition_id'] for t in train))]
                v7.assert_timing_context(ts, train, [r])
                value *= timing.predict(ts, [r])['values'][0]/1000
            close(value, p['predicted'])
    for metric in read(dest/'metrics.json'):
        pp = [p for p in predictions if p['method'] == metric['method'] and p['cohort'] == metric['cohort']]
        if metric['scope'] != 'pooled':
            key = {'family': 'family_group', 'model': 'model', 'batch': 'batch_size'}[metric['scope']]
            pp = [p for p in pp if p[key] == metric['group']]
        for key, value in scalar_scores(pp).items():
            assert metric[key] is None if value is None else True
            if value is not None:
                close(value, metric[key])
    regrets = read(dest/'regret.json')
    audit_regrets(rows, predictions, regrets)
    ood = read(dest/'ood.json')
    audit_ood(rows, byid, ood)
    # Same IDs/labels as legacy original V5; numerical equality checked explicitly.
    legacy_dir = 'nvidia-matched-v5-20261103' if dataset == 'gpu_short' else 'nvidia-long-window-v5-20261101'
    legacy = read(ROOT/'artifacts/analysis'/legacy_dir/'evaluation.json')['predictions']
    v5delta = []
    for p in predictions:
        if p['method'] == 'V5_Ridge' and p['cohort'] == 'historical_oof':
            old = next(q for q in legacy if q['condition_id'] == p['condition_id'].split('::')[1] and q['method'] == 'v5_compute_weights' and q['target'] == 'gpu_device_counter_j_per_image')
            close(p['actual'], old['actual'])
            close(p['predicted'], old['predicted'])
            v5delta.append(abs(p['predicted']-old['predicted']))
    return dict(dataset=dataset, states=len(states), selections=len(choices), predictions_replayed=len(predictions),
                metric_rows=len(read(dest/'metrics.json')), regrets_verified=len(regrets), ood_records_verified=len(ood), v5_max_delta=max(v5delta))

def main():
    verify_hashes(read(OUT/'registration.json')['sources'])
    raw = audit_raw()
    results = [audit_dataset(d) for d in DATASETS]
    verify_hashes(read(OUT/'registration.json')['sources'])
    result = dict(status='passed', raw_counter_runs_reconstructed=raw, studies=results,
                  states_checked=888, hardware_runs=0, protected_files=len(read(OUT/'registration.json')['sources']))
    path = RECOVERY/'independent-verification-v2.json'
    if path.exists():
        assert result == read(path)
    else:
        save(path, result)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
