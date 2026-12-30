"""Preserve failed v1; replay its short states and complete long with explicit adapter.

No candidate, feature, target, hyperparameter or historical fold changes. V7 uses
reserved_* identifiers for transfer, V8 uses topology names. Align reporting IDs
only, after asserting identity/hash/features. First run failed before scoring.
"""
import copy
import study
from common import *

ORIGINAL = OUT
RECOVERY = OUT/'recovery-v2'

def joined_adapter(cohort):
    if cohort == 'historical20':
        return joined(cohort)
    features = pool()
    result = []
    mapping = []
    for r in read(OLD/'conditions.json'):
        if r['dataset_id'] not in DATASETS or r['cohort'] != cohort:
            continue
        f = features[r['model'], r['batch_size']]
        assert f['role'] == 'known_transfer6' and r['batch_size'] in (1, 2, 4)
        assert f['checkpoint_sha256'] == r['checkpoint_sha256']
        assert all(r['features'][k] == value for k, value in f['v6_features'].items())
        mapping.append(dict(model=r['model'], feature_family=f['family_group'], v7_reporting_family=r['family_group']))
        # One group per architecture remains, with no family-level independence claim.
        result.append({**f, **r, 'family_group': f['family_group'], 'v7_reporting_family': r['family_group']})
    assert len(result) == 36 and len({r['model'] for r in result}) == 6
    return sorted(result, key=lambda r: r['condition_id'])

def main():
    verify_hashes(read(ORIGINAL/'registration.json')['sources'])
    RECOVERY.mkdir(exist_ok=False)
    save(RECOVERY/'recovery-registration.json', dict(
        reason='Initial run stopped on transfer-only family spelling mismatch after short final states/forecasts were sealed; no metrics or choices changed.',
        original_registration_sha256=sha(ORIGINAL/'registration.json'),
        original_failure_sha256=sha(ORIGINAL/'failure.json'),
        source_hashes={str((HERE/n).relative_to(ROOT)): sha(HERE/n) for n in ('resume.py',)},
        changes='Transfer reporting taxonomy adapter only. Reuse 444 saved short states; fit 444 long states. Same 12 candidates.',
        short_archive_sha256=sha(ORIGINAL/'gpu_short/fits.jsonl.gz')))
    for name in ('historical-rows.json', 'transfer-features.json'):
        save(RECOVERY/name, read(ORIGINAL/name))
    cache = {}
    with gzip.open(ORIGINAL/'gpu_short/fits.jsonl.gz', 'rt') as stream:
        for line in stream:
            s = json.loads(line)
            cache[s['candidate']['id'], tuple(s['training_condition_ids'])] = s
    assert len(cache) == 444
    fit_original = study.models.fit
    replay_count = 0
    new_count = 0

    def fit_or_replay(rows, y, candidate, base=None):
        nonlocal replay_count, new_count
        if rows[0]['dataset_id'] == 'gpu_short':
            saved = cache[candidate['id'], tuple(r['condition_id'] for r in rows)]
            assert np.array_equal(y, [r['targets'][ENERGY]['mean'] for r in rows])
            if candidate['kind'] == 'C':
                assert saved['base'] == base
            replay_count += 1
            return copy.deepcopy(saved)
        new_count += 1
        return fit_original(rows, y, candidate, base)

    study.OUT = RECOVERY
    study.joined = joined_adapter
    study.models.fit = fit_or_replay
    try:
        result = [study.evaluate(d) for d in DATASETS]
        assert replay_count == new_count == 444
        # Prior reference group spellings are aligned only for retrospective reporting.
        mapping = {r['model']: r['family_group'] for r in joined_adapter('additional6_retrospective')}
        # Preserve predictions exactly as emitted. Scalar metrics do not depend on the
        # spelling; both taxonomies form the same six single-architecture partitions.
        save(RECOVERY/'transfer-family-map.json', [dict(model=m, feature_group=g,
             v7_group=next(r['family_group'] for r in read(OLD/'conditions.json') if r['model'] == m)) for m, g in sorted(mapping.items())])
        assert read(ORIGINAL/'gpu_short/final-models.json') == read(RECOVERY/'gpu_short/final-models.json')
        assert read(ORIGINAL/'gpu_short/transfer-forecasts.json') == read(RECOVERY/'gpu_short/transfer-forecasts.json')
        verify_hashes(read(ORIGINAL/'registration.json')['sources'])
        save(RECOVERY/'completion.json', dict(protocols=result, reused_short_states=replay_count, new_long_states=new_count,
            total_unique_new_states_across_attempts=888, hardware_runs=0, short_states_and_forecasts_exactly_preserved=True,
            independent_verification_pending=True))
    except BaseException:
        save(RECOVERY/'failure.json', dict(traceback=study.traceback.format_exc()))
        raise

if __name__ == '__main__':
    main()
