"""Preserve the failed initial run; add only V5's deterministic batch indicators.

The V8 feature dataset intentionally contains continuous batch descriptors, while
the original V5 procedure needs two binary indicators. No target/feature search,
candidate or fold changed. Old records/source/seal/failure remain unchanged.
"""
import copy
import study
from common import *

ORIGINAL = OUT
FINAL = OUT/'recovery-v2'

def adapt(rows):
    result = copy.deepcopy(rows)
    for r in result:
        r['features'] = dict(r['features'], batch_is_2=int(r['batch_size'] == 2), batch_is_4=int(r['batch_size'] == 4))
    return result

def main():
    reg = read(ORIGINAL/'registration.json')
    verify_hashes(reg['sources'])
    FINAL.mkdir(exist_ok=False)
    save(FINAL/'registration.json', {**reg, 'schema_adapter': 'V5 deterministic batch_is_2/batch_is_4 only; no target/grid/fold change',
        'original_registration_sha256': sha(ORIGINAL/'registration.json'), 'original_failure_sha256': sha(ORIGINAL/'failure.json'),
        'sources': {**reg['sources'], str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))}})
    for filename in ('historical-rows.json', 'transfer-features.json'):
        save(FINAL/filename, adapt(read(ORIGINAL/filename)))
    original_join = study.joined
    study.joined = lambda cohort: adapt(original_join(cohort))
    study.OUT = FINAL
    study.run()

if __name__ == '__main__':
    main()
