#!/usr/bin/env python3
"""Read-only synthesis of sealed timing studies. No fitter or device imports."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/analysis/v6-timing-synthesis-v1-20261103'
PUBLIC=ROOT/'docs/analysis/v6-timing-synthesis-v1-20261103'
SOURCES=('v6-gpu-timing-v1-20261103','v6-cpu-timing-v1-20261103')
FOCUS=('nested_v5_procedure','nested_joint','nested_physics_proxy','nested_hybrid')


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def fmt(x):return 'unavailable' if x is None else f'{x:.6g}' if abs(x)>=1e5 else f'{x:.4f}'
def table(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def change(value,reference):
    if reference is None:return None
    if reference<=0 or not math.isfinite(value+reference):raise ValueError('Invalid relative-error reference')
    return 100*(value/reference-1)
def verify(hashes):
    for n,h in hashes.items():
        if sha(ROOT/n)!=h:raise ValueError('Source hash mismatch: '+n)


def sources():
    protected={}
    for name in SOURCES:
        base=ROOT/'artifacts/analysis'/name;reg=read(base/'registration.json');completion=read(base/'completion.json')
        protected.update(reg['protected_hashes']);protected.update(reg['sources']);protected.update(completion['files'])
        for n in ('registration.json','completion.json'):protected[str((base/n).relative_to(ROOT))]=sha(base/n)
    verify(protected)
    return protected


def collect():
    tasks=[];all_pooled=[];families=[];policies=[];selections=[]
    conditions=read(ROOT/'artifacts/analysis/v6-static-features-v1-20261103/condition_targets.json')['conditions']
    for source in SOURCES:
        base=ROOT/'artifacts/analysis'/source
        for study in read(base/'summary.json')['studies']:
            ds,t=study['dataset'],study['target'];d=base/ds/t
            metrics=read(d/'metrics.json');pooled={m['method']:m for m in metrics if m['scope']=='pooled'}
            regrets=read(d/'regret.json');final=read(d/'final.json');outer=read(d/'outer.json')
            rr=[r for r in conditions if r['dataset_id']==ds]
            record=dict(dataset=ds,target=t,source_study=source,architectures=20,condition_count=len(rr),
                batches=sorted({r['batch_size'] for r in rr}),processed_images_per_repeat=sorted({x for r in rr for x in r['processed_images_per_repeat']}),
                repeat_cv_median_percent=st.median(r['targets'][t]['sample_cv_percent'] for r in rr),
                repeat_cv_max_percent=max(r['targets'][t]['sample_cv_percent'] for r in rr),methods=[])
            for m in pooled.values():all_pooled.append(dict(dataset=ds,target=t,**m))
            for method in FOCUS:
                if method not in pooled:continue
                m=pooled[method];v5=pooled.get('nested_v5_procedure')
                fm={g:next(x for x in metrics if x['method']==method and x['scope']=='family' and x['group']==g) for g in sorted({r['family_group'] for r in rr})}
                better=None
                if v5:
                    better=sum(mf['mae']<next(x['mae'] for x in metrics if x['scope']=='family' and x['method']=='nested_v5_procedure' and x['group']==g) for g,mf in fm.items())
                record['methods'].append(dict(method=method,**{k:m[k] for k in ('mae','rmse','r2','mape_percent','median_ape_percent','p90_ape_percent','equal_family_mae','worst_family_mae','worst_family_mape_percent','range_violation_rows','nonpositive_predictions')},
                    mae_change_vs_v5_percent=change(m['mae'],v5['mae'] if v5 else None),
                    equal_family_mae_change_vs_v5_percent=change(m['equal_family_mae'],v5['equal_family_mae'] if v5 else None),
                    families_with_strictly_lower_mae_vs_v5=better))
                for g,mf in fm.items():families.append(dict(dataset=ds,target=t,method=method,family=g,**{k:mf[k] for k in ('mae','mape_percent','r2','n')}))
                rows=[r for r in regrets if r['method']==method]
                for policy in ('predicted','always_smallest','always_largest','training_policy'):
                    vals=[100*r['regret'][policy] for r in rows]
                    largest=st.mean(100*r['regret']['always_largest'] for r in rows)
                    policies.append(dict(dataset=ds,target=t,method=method,policy=policy,mean_percent=st.mean(vals),median_percent=st.median(vals),max_percent=max(vals),
                        mean_difference_from_always_largest_percentage_points=st.mean(vals)-largest,
                        zero_regret_models=sum(abs(x)<1e-10 for x in vals)))
                selections.append(dict(dataset=ds,target=t,method=method,final_all_label_preset=final['selected'][method],
                    outer_choices=[dict(family=o['held_out_family'],preset=o['selected'][method]) for o in outer]))
            tasks.append(record)
    order={'pi':0,'intel':1,'gpu_short':2,'gpu_long':3,'gpu_large':4}
    tasks.sort(key=lambda r:(order[r['dataset']],r['target']))
    if len(tasks)!=10:raise ValueError('Expected ten separate targets, not a pooled dataset')
    return dict(tasks=tasks,all_pooled=all_pooled,family_metrics=families,batch_policies=policies,selection_records=selections)


def write_reports(data,registration):
    tasks=data['tasks'];families=data['family_metrics'];policies=data['batch_policies'];comparison=[];focus=[];family_table=[];regret_table=[];quality=[]
    for task in tasks:
        ds,t=task['dataset'],task['target']
        for m in task['methods']:
            focus.append([ds,t.split('_')[0],m['method'],fmt(m['r2']),fmt(m['mae']),fmt(m['mae_change_vs_v5_percent']),fmt(m['equal_family_mae']),fmt(m['equal_family_mae_change_vs_v5_percent']),m['families_with_strictly_lower_mae_vs_v5'] if m['families_with_strictly_lower_mae_vs_v5'] is not None else 'unavailable'])
        for g in sorted({f['family'] for f in families if f['dataset']==ds and f['target']==t}):
            fr=[f for f in families if f['dataset']==ds and f['target']==t and f['family']==g]
            lookup={f['method']:f for f in fr}
            family_table.append([ds,t.split('_')[0],g,*[fmt(lookup[m]['mae']) if m in lookup else 'unavailable' for m in FOCUS]])
        for method in FOCUS:
            pp=[p for p in policies if p['dataset']==ds and p['target']==t and p['method']==method]
            if not pp:continue
            predicted=next(p for p in pp if p['policy']=='predicted');largest=next(p for p in pp if p['policy']=='always_largest')
            training=next(p for p in pp if p['policy']=='training_policy')
            regret_table.append([ds,t.split('_')[0],method,fmt(predicted['mean_percent']),fmt(largest['mean_percent']),fmt(training['mean_percent']),fmt(predicted['mean_difference_from_always_largest_percentage_points']),fmt(predicted['max_percent'])])
        quality.append([ds,t.split('_')[0],task['condition_count'],task['batches'],task['processed_images_per_repeat'],fmt(task['repeat_cv_median_percent']),fmt(task['repeat_cv_max_percent'])])
    for m in data['all_pooled']:
        comparison.append([m['dataset'],m['target'].split('_')[0],m['method'],fmt(m['r2']),fmt(m['mae']),fmt(m['rmse']),fmt(m['mape_percent']),fmt(m['median_ape_percent']),fmt(m['p90_ape_percent']),fmt(m['equal_family_mae']),fmt(m['worst_family_mae']),fmt(m['worst_family_mape_percent'])])
    report='''# V6 timing synthesis: what improves, what fails, and what remains untested

2026-11-03. Read-only synthesis of the completed GPU and Intel/Pi studies. No
new fits, predictions, candidate search, corrected data or hardware acquisition.
All original results remain unchanged. This report compares separately evaluated
tasks; it never trains a pooled cross-device model or combines their raw errors.

## Conclusions supported by the current evidence

1. The broad nested joint selector is not a universal improvement. Its MAE is
   lower than V5 in Intel forward/pipeline and short/long GPU forward, but higher
   in Pi forward/pipeline and short/long GPU pipeline:4 better and4 worse among
   the8 tasks where original V5 features apply. These are dependent descriptive
   comparisons of the same20 architectures, not8 independent replications.
2. The simpler physics-proxy family has lower pooled MAE than V5 in all8
   applicable tasks. This consistent pattern motivates prospective confirmation,
   not acceptance of a physical model or a new calibrated Roofline. It does not
   guarantee lower errors in every architecture family or better batch ranking.
3. Hybrid correction is useful in some settings, not uniformly. Hybrid has lower
   pooled MAE than the physics-family selector in both Intel targets, but higher
   MAE in the other8 tasks. The equal-family criterion and Pi batch choices can
   favor hybrid despite that pooled-MAE tradeoff. Interpret both objectives;
   do not switch the registered inner selection rule after seeing the results.
4. High time-prediction R² does not establish useful configuration selection.
   Intel joint choices merely reproduce always4; large-GPU forward choices
   reproduce always64. Pi joint choices are worse than always4. Pi hybrid batch
   choices are a promising exploratory result requiring new-model confirmation.
5. There is no final V6 winner or prospective validation yet. Twenty architectures
   shared across five protocols remain20, not960 independent CNNs. All studied
   costs were already known; nested holdouts reduce within-study leakage but do
   not turn adaptive research history into untouched confirmation.

## Scope and comparability

The960 main acquisition runs form320 condition means across Pi, Intel, short
GPU, long GPU and large-batch GPU. Two targets create640 condition-target pairs,
not additional independent models. Each target stays separate: forward uses
summed recorded forward time per processed image; pipeline includes the recorded
preparation/transfer/forward scope. Report errors in ms/image within each task.
Do not average ms errors across devices or pooled R² across protocols. No claim
of arbitrary-hardware generalization or causal attribution to cache/DVFS follows.

The source matrix had32 fixed slots /28 runnable presets /4 unavailable boosting
slots per task, at most3 representations and8 basis columns. Joint and within-
family model/parameter selection used inner equal-family original-unit MAE;
outer results did not expand the search. Architecture batches/repeats remained
together in eight-family holdouts. Final all-known-label fits remain separate
from held-out predictions. V5-procedure forward is a new target reference;
historical V5 pipeline was reproduced independently. V5 is unavailable for
batch8/16/32/64; no zero or invented generalized V5 score replaces it.

## Four procedures viewed together

Negative changes below mean lower error than V5. Both condition-weighted MAE
and equal-family MAE are shown; they answer different weighting questions.
The table highlights procedures already evaluated in the source studies. The
complete candidate results, including extreme failures, remain in ALL_METHODS.md.
No cell chooses the best outer-scoring preset or fabricates a composite predictor.

'''
    report+=table(['Dataset','Target','Procedure','R²','MAE ms/image','MAE change vs V5 %','Equal-family MAE','Equal-family change %','Families with lower MAE /8'],focus)
    report+='''
Intel pipeline illustrates the useful gain: joint MAE2.5599 versus V5's3.3819
ms/image, while hybrid achieves2.5086. Pi illustrates a limit: joint pipeline
MAE59.7296 versus50.2987; physics achieves45.1054. Small-GPU long pipeline has
joint MAE1.2734 versus0.8356, but physics0.7027. These comparisons motivate
investigation of simple procedures, without retroactively replacing the joint
selector or claiming that the outer-best method is independently validated.

The large-GPU task supports timing-only assessment with a different batch range,
panel and warm-up. Joint forward R²0.9734/MAE0.1679 and pipeline R²0.9382/MAE0.2793
are not controlled batch-range comparisons with the short/long GPU tasks.

## Family failures and feature support

Pooled improvement is compatible with family regression. Intel joint pipeline
ConvNeXt MAE improves17.200 to2.584, but DenseNet worsens1.506 to5.029. Pi joint
pipeline ConvNeXt worsens42.205 to93.835 and DenseNet56.620 to66.733. Physics
lowers Pi large-classifier MAE to129.579 from V5's239.991, but its ConvNeXt and
DenseNet errors120.505/79.883 are worse than V5. All8 families are retained in
FAMILY_COMPARISON.md; no convenient taxonomy change removes difficult models.

Some positive predictions are scientifically unusable. Pi nested Elastic Net
predicts approximately3.195e10 ms/image for ConvNeXt batch1 forward against
observed221.578. Its linear-MAC fraction lies outside the current training range
at53.738 training SDs; the feature adds18.394 to log prediction. The independent
KKT/system replay confirms the arithmetic, not plausible generalization. No
clipping or correction was added. Expanded Ridge also has severe failures.
All fixed-preset metrics, negative R² and source-linked diagnostics remain.

Logical memory visits and fitted proxy rates are not measured DRAM traffic,
compute throughput or bandwidth. Flat rate profiles, zero coefficients and
correlated terms limit physical interpretation. Positive transforms protect
the sign, not realism. GP interval coverage in a known-model holdout cannot
calibrate new-family or physical uncertainty. See the source QUALITY reports.

## Batch selection: absolute time accuracy versus useful decisions

Regret is100*(observed cost of predicted-choice batch/minimum observed cost-1)
within the same architecture, target and acquisition protocol. The following
table weights models equally and retains fixed-largest and training-only policy
comparators. Difference is in percentage points; negative means improvement over
always-largest. Do not compare a minimum across small/large GPU protocols.

'''
    report+=table(['Dataset','Target','Procedure','Mean regret %','Always-largest %','Training-policy %','Difference vs largest pp','Worst regret %'],regret_table)
    report+='''
The joint selector gives no batch advantage on Intel or small-GPU tasks. For
large GPU forward, it chooses64 for all20 models, with mean regret3.0136% and
maximum60.2349%, equal to always64. Large pipeline improves mean regret only
from3.6748% to3.5332%, with the same39.6452% worst case. This0.1416-percentage-
point mean difference alone does not establish practical or statistical benefit.

Pi hybrid mean regret is6.5329% forward /5.6491% pipeline versus always4 at
11.2465%/10.9490%; the worst cases remain33.1921%/31.2467%. Joint Pi mean
regret13.6331%/12.6042% is worse than always4. These are descriptive whole-model
decisions, not independent repeated-image tests or a final policy selection.

## Repeat variation and protocol identity

Timing CV below is descriptive sample CV across the3 run values within each
condition. It neither removes conditions nor weights them after the fact.
Large repeated-image counts do not remove between-process or model-family
uncertainty. Pi's mixed-campaign history remains a limitation. Panel, warm-up and
processed occurrence differences are preserved in the original protocol sources.

'''
    report+=table(['Dataset','Target','Conditions','Batches','Images/repeat','Median timing CV %','Max timing CV %'],quality)
    report+='''
## Candidate discussion for the next stage, not a final model lock

Keep V5 as a small-batch reference, physics-proxy as a simple transfer hypothesis,
and hybrid as a correction/batch-policy hypothesis. Retain the joint procedure
as evidence about search instability, not automatically the preferred model.
These priorities are openly informed by known outer results and are exploratory.
No exact preset, checkpoint list or prospective forecast is locked by this
synthesis; existing final-fit identifiers are catalogued in selection_records.
An eventual confirmatory comparison must be fixed before new target-cost access.

Before later acquisition, prepare a small architecture-diversity plan rather than
adding more repeats of these20 models. Define eligible saved-graph operations,
how unsupported/missing descriptors fail, checkpoint identity and target units;
retain both within-support and deliberate out-of-support cases with declared
interpretation. Freeze methods, training data, fits, transformations, predictions,
batch-choice policies and evaluation before measurements. Include the simple
batch baselines and preserve every failure. Those future checkpoints and forecasts
are not created here, and no hardware benchmark is launched by this report.

## Energy and thesis boundaries

Timing improvements are not energy savings. Pi energy labels remain conditional
PowerJoular estimates, Intel RAPL is package-domain reported energy, and NVIDIA
NVML is device-domain reported energy. They are not interchangeable whole-system
physical measurements. Large-batch GPU energy reliability is unresolved and those
labels remain ineligible for reliable-energy training. No new meter, collector,
energy correction, source pooling, model fit or diagnosis is performed here.
Existing anomaly evidence is preserved; this synthesis does not infer a cause.

## Traceability and reproducibility

registration.json captures the selected reporting scope and hashes before
aggregation. summary.json contains task-local metrics and all source-pooled rows;
verification.json independently recomputes every source method's pooled/family
metrics and highlighted batch-policy aggregates from saved OOF evidence. This
verifier imports no fitter and refits nothing. Prior completion manifests and
all pinned hashes are checked again before closing the report.

All ten source tasks already have independent fit/OOF/selection verification.
Their4736+6808 numerical fits are prior work, not new work in this stage. There
are zero new model fits or hardware runs. The prior931-test run is historical
evidence; this reporting stage runs only dedicated new aggregation tests.
No package installation or source-output modification occurs. Figures use saved
aggregates and the pre-existing separate plotting runtime. Dataset-specific
limits are in the original reports linked below.

Sources: [GPU timing](../v6-gpu-timing-v1-20261103/REPORT.md),
[Intel/Pi timing](../v6-cpu-timing-v1-20261103/REPORT.md),
[method definitions](../../V6_GPU_TIMING_V1.md),
[CPU adaptation](../../V6_CPU_TIMING_V1.md).
Supporting tables: [all methods](ALL_METHODS.md), [families](FAMILY_COMPARISON.md).
Figures: [MAE changes](mae-change.png), [batch-regret differences](batch-regret.png),
with same-name PDF exports. Interpretation requires the task-specific baselines
and the complete tables, including unavailable references and negative outcomes.
'''
    (PUBLIC/'REPORT.md').write_text(report)
    (PUBLIC/'ALL_METHODS.md').write_text('# All source presets, selectors and references\n\nRead-only extraction, no method exclusions or post-hoc winners. Four boosting slots per task remain unavailable and have no numeric rows. Times in ms/image; percentages as labelled.\n\n'+table(['Dataset','Target','Method','R²','MAE','RMSE','MAPE %','Median APE %','P90 APE %','Equal-family MAE','Worst-family MAE','Worst-family MAPE %'],comparison))
    (PUBLIC/'FAMILY_COMPARISON.md').write_text('# Every family, separate task and procedure\n\nMAE in ms/image. Negative/poor results remain in the source and all-method tables. No pooling of platform costs; V5 unavailable for large GPU batches.\n\n'+table(['Dataset','Target','Family','V5-procedure MAE','Joint MAE','Physics-family MAE','Hybrid-family MAE'],family_table))


def main():
    protected=sources();OUT.mkdir(exist_ok=False);PUBLIC.mkdir(exist_ok=False)
    registration=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),scope='fixed timing evidence synthesis only; zero fitting',
        reporting_procedures=FOCUS,all_methods_retained=True,no_cross_platform_metric_pooling=True,no_new_winner_or_preset_selection=True,
        protected_hashes=protected,sources={n:sha(ROOT/n) for n in ('scripts/synthesize_v6_timing.py','scripts/verify_v6_timing_synthesis.py','tests/test_v6_timing_synthesis.py')})
    save(OUT/'registration.json',registration)
    data=collect();save(OUT/'summary.json',data);save(PUBLIC/'summary.json',data)
    write_reports(data,registration);verify(protected)
    print(json.dumps(dict(status='synthesis_written_verification_pending',tasks=len(data['tasks']),source_pooled_rows=len(data['all_pooled']),protected_files=len(protected),report=str(PUBLIC/'REPORT.md'))))


if __name__=='__main__':main()
