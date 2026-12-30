"""Independent aggregate replay of saved campaign review; no device access."""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
A=ROOT/'artifacts/analysis/gpu-g-large-batch-review-v1-20261105'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(v):return dict(min=min(v),median=st.median(v),max=max(v))
r=json.loads((A/'runs.json').read_text());cells=json.loads((A/'condition-summary.json').read_text());sources=json.loads((A/'source-hashes.json').read_text())
for n,h in sources.items():assert sha(ROOT/n)==h,n
assert len(r)==240 and len(cells)==80
assert [x['job']['entry']['sequence_index'] for x in r]==list(range(1,241))
interval_count=0
for x in r:
    ep=x['api_audit']['endpoint_calls'];assert len(ep)==2
    assert all(c['reason'] is None for c in ep)
    assert (ep[1]['raw_value']-ep[0]['raw_value'])/1000==x['energy_j']
    assert x['api_audit']['all_api_counts']['nvmlDeviceGetTotalEnergyConsumption']==2
    assert x['api_audit']['interval_api_counts'].get('nvmlDeviceGetTotalEnergyConsumption',0)==0
    interval_count+=sum(x['api_audit']['interval_api_counts'].values())
ratios={k:[] for k in ['energy_j','pipeline_s','counter_over_pipeline_quotient_j_per_s']}
for cell in cells:
    group=[x for x in r if x['job']['entry']['model']==cell['model'] and x['job']['entry']['batch_size']==cell['batch_size']]
    group.sort(key=lambda x:x['job']['block']);assert [x['job']['block'] for x in group]==[1,2,3]
    for k,summary in cell['metrics'].items():
        vals=[x[k] for x in group if x[k] is not None]
        assert len(vals)==summary['n']
        assert math.isclose(st.mean(vals),summary['mean'],rel_tol=1e-12)
        assert math.isclose(100*st.stdev(vals)/st.mean(vals),summary['sample_cv_percent'],rel_tol=1e-12)
    for k in ratios:ratios[k].append(group[2][k]/group[0][k])
span=(r[-1]['raw_end']['read_after_ns']-r[0]['raw_start']['read_before_ns'])/60e9
metrics=dict(runs=240,conditions=80,endpoint_energy_calls=480,interval_calls=interval_count,
 source_hash_entries_verified=len(sources),span_minutes=span,
 energy_cv_percent=stats([c['metrics']['energy_j']['sample_cv_percent'] for c in cells]),
 pipeline_cv_percent=stats([c['metrics']['pipeline_s']['sample_cv_percent'] for c in cells]),
 round3_over_round1={k:stats(v) for k,v in ratios.items()},
 counter_above_power_integral_percent=stats([(x['counter_to_power_integral_ratio']-1)*100 for x in r]),
 rounds={str(i):stats([x['counter_over_pipeline_quotient_j_per_s'] for x in r if x['job']['block']==i]) for i in [1,2,3]},
 physical_validation=False,new_GPU_runs=0)
(A/'aggregate-verification.json').write_text(json.dumps(metrics,indent=2)+'\n')
with (A/'chronology.csv').open('w') as f:
    fields=['sequence','round','model','batch','elapsed_min','energy_j','pipeline_s','quotient_j_per_s','counter_above_integral_percent']
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for x in r:
        e=x['job']['entry'];w.writerow(dict(sequence=e['sequence_index'],round=e['round'],model=e['model'],batch=e['batch_size'],
        elapsed_min=(x['raw_start']['read_before_ns']-r[0]['raw_start']['read_before_ns'])/60e9,
        energy_j=x['energy_j'],pipeline_s=x['pipeline_s'],quotient_j_per_s=x['counter_over_pipeline_quotient_j_per_s'],
        counter_above_integral_percent=(x['counter_to_power_integral_ratio']-1)*100))
lines=['# G four-batch campaign review — 2026-11-05','','All 240 owner-run jobs completed: 20 models, batches 8/16/32/64, three repeats. The prepared protocol auditor passed workload, checkpoint/panel, FP32, query order, field/API envelopes, endpoint arithmetic and raw statistics. A second saved-record replay verified source hashes, all 80 condition means/sample CVs, chronological ordering and all 480 energy endpoint calls. No interval energy query occurred. No exclusion, correction, fitting or new GPU run was performed.','',f'First-start to last-end endpoint span: {span:.6f} minutes, including between-job gaps. This is not summed GPU compute time.','', '## Main finding','','The old campaign-wide approximately doubled regime did not recur in this run. Round median counter/pipeline quotients are 61.8816, 61.4060 and 62.5213 J/s; these are source quotients, not independently validated watts. Same-condition round3/round1 energy ratio median0.99372 (range0.81310–1.17369), versus the historical median2.1159. Timing ratio median0.99731. This supports improved repeatability within this campaign, not universal stability or retrospective identification of the old cause.','', 'Across 80 conditions, energy sample CV median3.1274%, range0.4066–14.3198%, versus the previously reported historical median45.08%. Pipeline CV median0.3086%, maximum9.2554%. The historical comparison is not a randomized paired causal experiment; source calls, telemetry and acquisition time differ.','', '## Remaining limitations','','Counter energy exceeds the nominal same-pipeline power-API integral in all 240 runs: minimum5.5990%, median13.6464%, maximum56.3814%. The approximately9–13% discrepancy seen on ConvMixer must not be generalized to every architecture/batch. No scale correction or substitution is warranted; shared NVML provenance is not physical calibration.','', 'Highest energy variability is MobileNetV3 Small batch32 (CV14.3198%) and batch64 (11.4858%). All repeats remain. Three repetitions provide descriptive variability, not a guarantee of stable rankings or out-of-sample energy prediction. Preserve old anomalous datasets separately; no automatic replacement, pooling, refit or thesis claim follows.','', 'Raw legacy phase labels may remain initialization until the tail; interval attribution uses timestamped pipeline anchors, read envelopes and thread roles. Process snapshots are sparse and do not exclude unobserved activity. CSV artifacts are hash-linked by the prepared reviewer; this review does not claim an independent cell-by-cell CSV replay.','', '## All condition variability','','| Model | Batch | Mean counter J | Energy CV % | Mean pipeline s | Pipeline CV % |','|---|---:|---:|---:|---:|---:|']
for c in cells:
    e=c['metrics']['energy_j'];t=c['metrics']['pipeline_s'];lines.append(f"| {c['model']} | {c['batch_size']} | {e['mean']:.3f} | {e['sample_cv_percent']:.4f} | {t['mean']:.6f} | {t['sample_cv_percent']:.4f} |")
lines+=['','Evidence: artifacts/analysis/gpu-g-large-batch-review-v1-20261105/ contains runs.json, condition-summary.json, chronology.csv, aggregate-verification.json and source-hashes.json. Hardware acquisition is complete; source-qualified analysis can proceed without another automatic campaign.']
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
files={str(p.relative_to(ROOT)):sha(p) for p in [HERE/'REPORT.md',Path(__file__),*A.glob('*.json'),A/'chronology.csv']}
(HERE/'seal.json').write_text(json.dumps({'status':'saved_record_review_complete','files':files,'physical_validation':False,'new_GPU_runs':0},indent=2)+'\n')
print(json.dumps(metrics,indent=2))
