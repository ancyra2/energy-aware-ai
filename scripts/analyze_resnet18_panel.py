"""Offline paired trace diagnostic; never imports torch or starts inference."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


def analyze(summary_path: Path, output: Path) -> None:
    summary = json.loads(summary_path.read_text())
    selected = [e for e in summary['execution_order'] if e['model'] == 'resnet18' and e['status'] == 'completed']
    if len(selected) != 3:
        raise ValueError('This diagnostic expects exactly three completed ResNet18 repeats')
    runs = [json.loads(Path(e['result_file']).read_text()) for e in selected]
    identities = [[b['sample_ids'] for b in r['batches']] for r in runs]
    if any(ids != identities[0] for ids in identities) or any(len(r['batches']) != 100 for r in runs):
        raise ValueError('Expected identical ordered 100-image panels')
    if any(b['batch_size_actual'] != 1 for r in runs for b in r['batches']):
        raise ValueError('Expected batch size one')
    values = [[b['forward_latency_ns']/1e6 for b in r['batches']] for r in runs]
    baseline = [(x+y)/2 for x,y in zip(values[1],values[2])]
    difference = [x-y for x,y in zip(values[0],baseline)]
    output.mkdir(parents=True, exist_ok=True)
    with (output/'paired_latencies.csv').open('w',newline='') as stream:
        writer=csv.writer(stream, lineterminator="\n")
        writer.writerow(['position_1based','sample_id','repeat1_ms','repeat2_ms','repeat3_ms','repeat1_minus_later_mean_ms'])
        writer.writerows((i+1,identities[0][i][0],*(v[i] for v in values),difference[i]) for i in range(100))
    diagnostics = {'analysis_type':'offline_resnet18_matched_panel','summary_file':str(summary_path),
        'summary_sha256':hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        'inputs':[{'run_id':e['run_id'],'round':e['round'],'sequence_index':e['sequence_index'],
                   'result_file':e['result_file'],'sha256':hashlib.sha256(Path(e['result_file']).read_bytes()).hexdigest()}
                  for e in selected],
        'run_means_ms':[statistics.mean(v) for v in values],
        'first30_means_ms':[statistics.mean(v[:30]) for v in values],
        'last70_means_ms':[statistics.mean(v[30:]) for v in values],
        'blocks_of_10_means_ms':[[statistics.mean(v[i:i+10]) for i in range(0,100,10)] for v in values],
        'repeat1_slower_than_later_mean_count':sum(d>0 for d in difference),
        'paired_difference_mean_ms':statistics.mean(difference),
        'paired_difference_median_ms':statistics.median(difference),
        'repeat2_3_mean_absolute_difference_ms':statistics.mean(abs(a-b) for a,b in zip(values[1],values[2])),
        'note':'Post-hoc positional summaries are diagnostic only; no sample is excluded from reported pilot statistics.'}
    (output/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    rows='\n'.join(f"| {i+1} | {selected[i]['sequence_index']} | {statistics.mean(v):.2f} | {statistics.mean(v[:30]):.2f} | {statistics.mean(v[30:]):.2f} |" for i,v in enumerate(values))
    (output/'REPORT.md').write_text(f'''# ResNet18 matched-image trace diagnostic

Offline analysis of the 2026-09-21 real-image pilot. No new model execution.
Input identities and SHA256 values are in diagnostics.json; all 100 sample IDs
and their order agree across the three batch-1 repeats. Paired values are retained
in paired_latencies.csv. No raw result file or exclusion policy was changed.

| Repeat | Campaign position | All 100 mean ms | First 30 mean ms | Last 70 mean ms |
| --- | ---: | ---: | ---: | ---: |
{rows}

Repeat 1 is slower than the mean of repeats 2/3 at all 100 matched positions.
Mean paired excess is {statistics.mean(difference):.2f} ms; median excess is
{statistics.median(difference):.2f} ms. The excess is larger in the first 30 but
persists over the remaining 70. Position 30 in repeat 1 reaches 173.38 ms; the
result cannot be attributed solely to that single peak. Repeats 2/3 also show a
raised 11–20 block, so image position effects should not be assumed to be purely
initialization effects. Their mean absolute paired difference is
{diagnostics['repeat2_3_mean_absolute_difference_ms']:.2f} ms.

The 30/70 partition is post-hoc description, not a proposed burn-in cutoff or
permission to remove samples. These 100 paired observations are not 100 independent
hardware repetitions; uncertainty about run-to-run effects rests on only 3 repeats.

Repeat 1 is also the first process/campaign model run. Before-warmup temperatures
were 57.30, 57.85, 57.85 C, while after-warmup observations were 61.15, 63.90,
62.80 C. The slower run was not hotter at these boundaries. That does not identify
cache, CPU backend initialization, scheduling or DVFS as the cause. Boundary
frequency observations do not reveal interval-average frequency or throttling.

Recommended next diagnostic (not run): a single-model ResNet18 pilot, preserving
100-image panel, batch1, warmup10, threads4, gate58 C, cooldown10 s and 3 repeats.
Removing other-model interleaving provides a bounded check of whether the first-run
pattern recurs. It cannot by itself separate process state, cache, DVFS and thermal
history; a fresh-process study is conditional on its outcome. Do not repeat the
full 24-run campaign or change warm-up based on these traces alone.
''')
    print(json.dumps(diagnostics,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();analyze(args.summary,args.output)
