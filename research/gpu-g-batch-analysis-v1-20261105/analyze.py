"""Descriptive batch comparisons, all 240 saved runs, no fit or hardware work."""
import csv
import hashlib
import json
import statistics as st
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
A=ROOT/'artifacts/analysis/gpu-g-large-batch-review-v1-20261105'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
seal=json.loads((ROOT/'research/gpu-g-large-batch-review-v1-20261105/seal.json').read_text())
for name,digest in seal['files'].items():assert sha(ROOT/name)==digest,name
runs=json.loads((A/'runs.json').read_text());assert len(runs)==240
models=sorted({r['job']['entry']['model'] for r in runs});assert len(models)==20
rows=[];choices=[];repeat_choices=[];discrepancies=[]
for model in models:
    groups={b:[r for r in runs if r['job']['entry']['model']==model and r['job']['entry']['batch_size']==b] for b in [8,16,32,64]}
    means={}
    for b,g in groups.items():
        assert len(g)==3 and {x['job']['block'] for x in g}=={1,2,3}
        t=[x['pipeline_s'] for x in g];e=[x['energy_j'] for x in g]
        means[b]={'time':st.mean(t),'energy':st.mean(e)}
        rows.append(dict(model=model,batch=b,pipeline_ms_per_image=st.mean(t)*1000/12288,
            images_per_second=12288/st.mean(t),counter_j_per_image=st.mean(e)/12288,
            pipeline_cv_percent=100*st.stdev(t)/st.mean(t),energy_cv_percent=100*st.stdev(e)/st.mean(e),
            counter_above_integral_mean_percent=st.mean((x['counter_to_power_integral_ratio']-1)*100 for x in g)))
        for x in g:discrepancies.append(dict(model=model,batch=b,round=x['job']['block'],percent=(x['counter_to_power_integral_ratio']-1)*100))
    tb=min(means,key=lambda b:means[b]['time']);eb=min(means,key=lambda b:means[b]['energy'])
    tv=[];ev=[]
    for rd in [1,2,3]:
        roundruns={b:next(x for x in g if x['job']['block']==rd) for b,g in groups.items()}
        tv.append(min(roundruns,key=lambda b:roundruns[b]['pipeline_s']));ev.append(min(roundruns,key=lambda b:roundruns[b]['energy_j']))
        repeat_choices.append(dict(model=model,round=rd,fastest_batch=tv[-1],lowest_counter_energy_batch=ev[-1]))
    pareto=[b for b in means if not any(means[a]['time']<=means[b]['time'] and means[a]['energy']<=means[b]['energy'] and (means[a]['time']<means[b]['time'] or means[a]['energy']<means[b]['energy']) for a in means if a!=b)]
    choices.append(dict(model=model,fastest_batch=tb,lowest_counter_energy_batch=eb,
        fastest_repeat_agreement=tv.count(tb),energy_repeat_agreement=ev.count(eb),
        fastest_time_reduction_vs_b8_percent=100*(1-means[tb]['time']/means[8]['time']),
        lowest_energy_reduction_vs_b8_percent=100*(1-means[eb]['energy']/means[8]['energy']),
        b64_pipeline_speedup_vs_b8=means[8]['time']/means[64]['time'],
        b64_counter_energy_reduction_vs_b8_percent=100*(1-means[64]['energy']/means[8]['energy']),
        fastest_batch_energy_penalty_vs_lowest_percent=100*(means[tb]['energy']/means[eb]['energy']-1),
        lowest_energy_batch_time_penalty_vs_fastest_percent=100*(means[eb]['time']/means[tb]['time']-1),
        observed_mean_pareto_batches=pareto))
summary=dict(models=20,conditions=80,runs=240,
 fastest_batch_counts=dict(Counter(c['fastest_batch'] for c in choices)),
 lowest_counter_energy_batch_counts=dict(Counter(c['lowest_counter_energy_batch'] for c in choices)),
 same_time_energy_choice=sum(c['fastest_batch']==c['lowest_counter_energy_batch'] for c in choices),
 all_three_time_choice_agree=sum(c['fastest_repeat_agreement']==3 for c in choices),
 all_three_energy_choice_agree=sum(c['energy_repeat_agreement']==3 for c in choices),
 b64_faster_than_b8_models=sum(c['b64_pipeline_speedup_vs_b8']>1 for c in choices),
 b64_lower_counter_energy_than_b8_models=sum(c['b64_counter_energy_reduction_vs_b8_percent']>0 for c in choices),
 b64_vs_b8_pipeline_speedup_median=st.median(c['b64_pipeline_speedup_vs_b8'] for c in choices),
 b64_vs_b8_counter_energy_reduction_median_percent=st.median(c['b64_counter_energy_reduction_vs_b8_percent'] for c in choices),
 physical_validation=False,new_GPU_runs=0,predictor_fit=False)
for name,data in [('conditions',rows),('choices',choices),('repeat-choices',repeat_choices),('summary',summary),('source-discrepancies',sorted(discrepancies,key=lambda x:x['percent'],reverse=True))]:
    (HERE/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
with (HERE/'conditions.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['# G campaign batch analysis — 2026-11-05','','Descriptive analysis of all240 runs /80 conditions. Each condition uses all three repetitions and identical12288-image work; means are arithmetic, CV uses sample SD. Throughput is images divided by mean pipeline time, not mean reciprocal throughput. Energy is NVML device-counter energy, not physically validated or process-exclusive energy. No new measurement, exclusion, correction or predictor fit.','', '## Summary','',json.dumps(summary,indent=2),'','## Per-model observed choices','','| Model | Fastest batch | Agreement /3 | Lowest counter-energy batch | Agreement /3 | Time reduction vs b8 % | Counter-energy reduction vs b8 % |','|---|---:|---:|---:|---:|---:|---:|']
for c in choices:lines.append(f"| {c['model']} | {c['fastest_batch']} | {c['fastest_repeat_agreement']} | {c['lowest_counter_energy_batch']} | {c['energy_repeat_agreement']} | {c['fastest_time_reduction_vs_b8_percent']:.2f} | {c['lowest_energy_reduction_vs_b8_percent']:.2f} |")
lines+=['','Reductions in the two columns refer to their respective independently selected mean-best batch, not necessarily a single configuration. Agreement counts how often that selected batch wins within each recorded round. Round runs are sequential, not simultaneous paired measurements. Neither agreement nor three-repeat CV is a confidence interval or statistical significance test. Mean winners are descriptive in-sample choices, not guaranteed optima. No universal batch recommendation follows.','', 'choices.json retains time/energy trade-off penalties and Pareto batches (nondominated observed means, without uncertainty-adjusted dominance). conditions.csv/json contains per-image units, throughput, CV and source discrepancies for all80 cells; repeat-choices.json preserves all60 round-level choices.','', '## Largest source disagreements','','| Model | Batch | Round | Counter above nominal integral % |','|---|---:|---:|---:|']
for x in sorted(discrepancies,key=lambda x:x['percent'],reverse=True)[:10]:lines.append(f"| {x['model']} | {x['batch']} | {x['round']} | {x['percent']:.2f} |")
lines+=['','All240 discrepancies remain in source-discrepancies.json. Both channels share NVML provenance; differences cannot be used to choose a ground-truth channel or apply a fitted correction. This is a fixed-checkpoint inference comparison; no classification accuracy rerun or cross-model accuracy-equivalent ranking is asserted. Historical anomalous results stay separate and are not pooled or overwritten.','', 'Next use: source-qualified performance/batch reporting and explicit target selection for any later energy modeling. Do not automatically refit V6/V7 or call the observed lowest-counter-energy batch a physically validated energy optimum.']
(HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
files={str(p.relative_to(ROOT)):sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='seal.json'}
(HERE/'seal.json').write_text(json.dumps({'files':files,'input_review_seal_sha256':sha(ROOT/'research/gpu-g-large-batch-review-v1-20261105/seal.json'),'physical_validation':False},indent=2)+'\n')
print(json.dumps(summary,indent=2))
