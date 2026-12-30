"""Offline observer-pilot analysis. Reads existing results; never runs inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def analyze(summary_path: Path) -> dict:
    source = json.loads(summary_path.read_text())
    if source.get('result_type') != 'observer_overhead_pilot':
        raise ValueError('Expected observer_overhead_pilot summary')
    hashes = {str(summary_path.resolve()): sha(summary_path)}
    runs = []
    results = {}
    for attempt in source['attempts']:
        if attempt['status'] != 'completed':
            runs.append({'sequence':attempt['sequence_index'],'status':attempt['status'],
                         'model':attempt['model'],'condition':attempt['condition']})
            continue
        path = Path(attempt['result_file'])
        result = json.loads(path.read_text())
        hashes[str(path)] = sha(path)
        if result['run_id'] != attempt['run_id']:
            raise ValueError('Attempt/result run ID mismatch')
        values = [batch['forward_latency_ns']/1e6 for batch in result['batches']]
        if not values or any(v <= 0 for v in values):
            raise ValueError('Invalid latency trace')
        mean = statistics.mean(values)
        if abs(mean - attempt['statistics']['mean_latency_ms']) > 1e-8:
            raise ValueError('Summary mean does not match raw trace')
        phases = {item['phase']:item['snapshot'] for item in result['telemetry']}
        row = {'sequence':attempt['sequence_index'],'run_id':attempt['run_id'],'status':'completed',
               'model':attempt['model'],'condition':attempt['condition'],
               'mean_latency_ms':mean, 'median_latency_ms':statistics.median(values),
               'wall_s':result['statistics']['wall_clock_measured_duration_s'],
               'images_per_s':result['statistics']['pipeline_images_per_s'],
               'blocks_25_mean_ms':[statistics.mean(values[i:i+25]) for i in range(0,len(values),25)],
               'before_warmup_c':phases['before_warmup'].get('cpu_temperature_c'),
               'after_warmup_c':phases['after_warmup'].get('cpu_temperature_c'),
               'after_measured_c':phases['after_measured'].get('cpu_temperature_c'),
               'after_measured_cpu_utilization_percent':phases['after_measured'].get('cpu_utilization_percent'),
               'settling_s':attempt['settling_actual_s'],
               'approximate_window_rows':None}
        if attempt.get('observer_file'):
            observer_path = Path(attempt['observer_file'])
            observer = json.loads(observer_path.read_text())
            hashes[str(observer_path)] = sha(observer_path)
            for raw in observer['raw_files'].values():
                digest = sha(Path(raw['path']))
                if digest != raw['sha256']:
                    raise ValueError('Observer raw file hash mismatch')
                hashes[raw['path']] = digest
            row['approximate_window_rows'] = attempt['observer_window_diagnostic']['csv_timestamps_between_outer_brackets']
            row['observer_status'] = observer['status']
        runs.append(row)
        results[attempt['run_id']] = result
    pairs = []
    for pair in source['pairs']:
        if pair['status'] != 'completed':
            pairs.append({'pair_id':pair['pair_id'],'status':pair['status']})
            continue
        members = [next(a for a in source['attempts'] if a['run_id']==run_id) for run_id in pair['run_ids']]
        by_condition = {a['condition']:results[a['run_id']] for a in members}
        off,on = by_condition['observer_off'],by_condition['observer_on']
        work = lambda r: [sample for batch in r['batches'] for sample in batch['sample_ids']]
        if work(off)!=work(on) or off['dataset']!=on['dataset'] or off['runtime_metadata']['checkpoint_sha256']!=on['runtime_metadata']['checkpoint_sha256']:
            raise ValueError('Paired input/model identities differ')
        values = {'pair_id':pair['pair_id'],'status':'completed'}
        for key in ('mean_latency_ms','wall_clock_measured_duration_s','pipeline_images_per_s'):
            a,b = off['statistics'][key],on['statistics'][key]
            effect = 100*(b/a-1)
            if abs(effect-pair[key]['change_percentage'])>1e-8:
                raise ValueError('Paired summary differs from underlying results')
            values[key] = {'off':a,'on':b,'change_percentage':effect}
        pairs.append(values)
    return {'schema_version':'1.0','result_type':'observer_pilot_offline_analysis',
            'campaign_id':source['campaign_id'],'source_hashes':hashes,'runs':runs,'pairs':pairs,
            'note':'No exclusions or energy calculations. Negative signed differences are not causal speedup estimates.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=analyze(args.summary)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fields=['sequence','model','condition','status','mean_latency_ms','median_latency_ms','wall_s',
            'images_per_s','before_warmup_c','after_warmup_c','after_measured_c','approximate_window_rows']
    with (args.output/'runs.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore',lineterminator='\n');writer.writeheader();writer.writerows(result['runs'])
    print(args.output/'analysis.json')


if __name__=='__main__':
    main()
