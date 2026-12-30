"""Independently verify the saved consolidated package; never overwrite it."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics

from energy_benchmark.results.reusable import digest, ENERGY, TIME

ROOT = Path(__file__).resolve().parents[1]

def verify(path: Path, root: Path = ROOT) -> dict:
    manifest = json.loads(path.read_text())
    for group in ('source_hashes', 'output_hashes', 'code_hashes'):
        for name, checksum in manifest[group].items():
            if digest(root / name) != checksum: raise ValueError('Saved hash mismatch: ' + name)
    tables = path.parent
    def csv_rows(p):
        with p.open(newline='', encoding='utf-8') as stream: return list(csv.DictReader(stream))
    runs, conditions, models = (csv_rows(tables/name) for name in ('runs.csv','conditions.csv','models.csv'))
    if len(runs)!=180 or len({r['run_id'] for r in runs})!=180 or len(conditions)!=60 or len(models)!=20:
        raise ValueError('Main identity/count coverage differs')
    if set(Counter(r['condition_id'] for r in runs).values())!={3}: raise ValueError('Repeat coverage differs')
    if Counter(r['v4_role'] for r in runs)!={'development':153,'prospective_test':27}:
        raise ValueError('Historical V4 roles differ')
    target_entries = 0
    for condition in conditions:
        ids=json.loads(condition['run_ids'])
        values=[r for r in runs if r['condition_id']==condition['condition_id']]
        if set(ids)!={r['run_id'] for r in values}: raise ValueError('Condition links differ')
        for target in (ENERGY,TIME,'amortized_forward_ms_per_image'):
            stored=json.loads(condition[target+'_repeat_values'])
            observed=[float(r[target]) for r in sorted(values,key=lambda r:int(r['repeat_index']))]
            if stored!=observed or float(condition[target])!=statistics.mean(stored): raise ValueError('Mean/repeat values differ')
            if float(condition[target+'_sample_sd'])!=statistics.stdev(stored): raise ValueError('SD differs')
            target_entries+=3
    for file,count in manifest['file_row_counts'].items():
        rows=csv_rows(root/file)
        if len(rows)!=count: raise ValueError('CSV row count differs: '+file)
    detail_paths=[root/p for p in manifest['output_hashes'] if p.endswith('/forward_batches.csv')]
    if len(detail_paths)!=1: raise ValueError('Main forward table ambiguous')
    detail=detail_paths[0].parent
    batch=csv_rows(detail/'forward_batches.csv')
    by_run=Counter(r['run_id'] for r in batch)
    for row in runs:
        if by_run[row['run_id']]!=int(row['measured_batches']): raise ValueError('Forward array count differs')
        if any(r['absolute_forward_start_ns'] or r['absolute_forward_end_ns'] for r in batch if r['run_id']==row['run_id']):
            raise ValueError('Per-forward absolute timestamps were not available')
    bridge=csv_rows(tables/'bridge_runs.csv')
    if len(bridge)!=27 or {r['run_id'] for r in bridge}&{r['run_id'] for r in runs}:
        raise ValueError('Bridge/main separation differs')
    n=0
    with gzip.open(detail/'sources.jsonl.gz','rt',encoding='utf-8') as stream:
        for line in stream:
            r=json.loads(line); checksum=hashlib.sha256(r['original_text'].encode(r['encoding'])).hexdigest()
            if checksum!=r['sha256'] or checksum!=manifest['source_hashes'][r['source_path']]:
                raise ValueError('Original payload round trip failed')
            n+=1
    if n!=manifest['counts']['lossless_source_payloads']: raise ValueError('Archive source count differs')
    return {'status':'verified_saved_package','counts':manifest['counts'],
            'independent_mean_sd_repeat_entry_checks':target_entries,
            'lossless_original_payloads_verified':n,
            'all_recorded_hashes_and_csv_row_counts_verified':True,
            'bridge_excluded_from_main':True,'fitting_or_acquisition_performed':False}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'docs/analysis/pi5-reusable-dataset-20261014/manifest.json')
    args=p.parse_args();print(json.dumps(verify(args.manifest),indent=2))
