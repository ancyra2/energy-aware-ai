#!/usr/bin/env python3
"""Publish saved CPU timing evidence; no fitting or post-score method choice."""
from collections import Counter
import gzip
import json
from pathlib import Path
import statistics as st
import numpy as np
from report_v6_gpu_timing import table

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/analysis/v6-cpu-timing-v1-20261103'
PUBLIC=ROOT/'docs/analysis/v6-cpu-timing-v1-20261103'
def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def fmt(x):return 'N/A' if x is None else f'{x:.6g}' if abs(x)>=1e5 else f'{x:.6f}'


def main():
    verification=read(OUT/'independent-verification.json');assert verification['status']=='passed'
    summary=read(OUT/'summary.json');reg=read(OUT/'registration.json')
    main_rows=[];comparison=[];family_rows=[];policy_rows=[];policies=[];quality=[];gp=[];finals=[];historical=[];extremes=[];diagnostics=[];negative=[]
    for study in summary['studies']:
        ds,t=study['dataset'],study['target'];d=OUT/ds/t
        metrics=read(d/'metrics.json');preds=read(d/'predictions.json');outer=read(d/'outer.json');final=read(d/'final.json');regrets=read(d/'regret.json')
        states={s['fit_id']:s for s in map(json.loads,gzip.open(d/'fits.jsonl.gz','rt'))}
        pooled={m['method']:m for m in metrics if m['scope']=='pooled'}
        joint,v5,physics=map(pooled.get,('nested_joint','nested_v5_procedure','nested_physics_proxy'))
        main_rows.append([ds,t.split('_')[0],fmt(joint['r2']),fmt(v5['r2']),fmt(joint['mae']),fmt(v5['mae']),fmt(joint['equal_family_mae']),fmt(physics['r2'])])
        for m in study['pooled_metrics']:
            comparison.append([ds,t,m['method'],fmt(m['r2']),fmt(m['mae']),fmt(m['rmse']),fmt(m['mape_percent']),fmt(m['median_ape_percent']),fmt(m['p90_ape_percent']),fmt(m['equal_family_mae']),fmt(m['worst_family_mae']),fmt(m['worst_family_mape_percent'])])
        for m in metrics:
            if m['scope']=='family' and (m['method'].startswith('nested_') or m['method']=='training_median'):
                family_rows.append([ds,t,m['method'],m['group'],fmt(m['r2']),fmt(m['mae']),fmt(m['mape_percent'])])
                if m['r2'] is not None and m['r2']<0:negative.append(dict(dataset=ds,target=t,**m))
        for method in sorted({r['method'] for r in regrets}):
            rr=[r for r in regrets if r['method']==method]
            for policy in ('predicted','always_smallest','always_largest','training_policy'):
                vals=[100*r['regret'][policy] for r in rr]
                entry=dict(dataset=ds,target=t,method=method,policy=policy,mean_percent=st.mean(vals),median_percent=st.median(vals),max_percent=max(vals),zero_regret_models=sum(abs(v)<1e-10 for v in vals))
                policies.append(entry)
                if method in ('nested_joint','nested_hybrid','nested_v5_procedure'):
                    policy_rows.append([ds,t,method,policy,fmt(entry['mean_percent']),fmt(entry['median_percent']),fmt(entry['max_percent']),entry['zero_regret_models']])
        for method in ('nested_joint','nested_v5_procedure','nested_physics_proxy','nested_hybrid','nested_elastic_net','nested_ridge'):
            m=pooled[method];quality.append([ds,t,method,m['range_violation_rows'],m['nonpositive_predictions']])
        m=pooled['nested_gaussian_process'];gp.append([ds,t,m['interval_rows'],fmt(100*m['interval90_coverage']),fmt(m['interval90_mean_width'])])
        finals.append([ds,t,final['selected']['nested_joint'],dict(Counter(o['selected']['nested_joint'] for o in outer))])
        if t=='pipeline_ms_per_image':
            old=read(ROOT/f'artifacts/analysis/v6-stage12-20261103/{ds}-independent-replay.json')
            previous={p['condition_id']:p for p in old['predictions'] if p['method']=='v5_compute_weights' and p['target']==t}
            delta=max(abs(p['predicted']-previous[p['condition_id'].split('::',1)[1]]['predicted']) for p in preds if p['method']=='nested_v5_procedure')
            assert delta<1e-9
            for o in outer:
                old_o=next(x for x in old['outer'] if x['target']==t and x['held_out_family']==o['held_out_family'])
                assert o['selected']['nested_v5_procedure']==f"v5_alpha_{old_o['selected_fits']['v5_compute_weights']['alpha']:g}"
            historical.append(dict(dataset=ds,predictions=60,max_absolute_prediction_delta=delta,all_outer_alpha_choices_match=True))
        # Diagnostic only: preserve finite but extreme extrapolations with exact log contributions.
        lookup={r['condition_id']:r for r in read(ROOT/'artifacts/analysis/v6-static-features-v1-20261103/condition_targets.json')['conditions']}
        features={r['feature_key']:r['features'] for r in read(ROOT/'artifacts/analysis/v6-static-features-v1-20261103/batch_features.json')['rows']}
        for method in ('nested_elastic_net','nested_ridge'):
            p=max((p for p in preds if p['method']==method),key=lambda p:p['predicted'])
            s=states[p['fit_id']];f=features[lookup[p['condition_id']]['feature_key']]
            raw=[int(p['batch_size']==2) if k=='batch_is_2' else int(p['batch_size']==4) if k=='batch_is_4' else f[k] for k in s['columns']]
            z=(np.array(raw)-s['means'])/s['scales'];terms=z*s['coefficients'];log_pred=float(s['intercept']+sum(terms))
            np.testing.assert_allclose(np.exp(log_pred),p['predicted'],rtol=1e-9)
            extremes.append(dict(dataset=ds,target=t,method=method,prediction=p,log_prediction=log_pred,
                contributions=[dict(feature=k,training_standardized_value=float(a),coefficient=float(b),log_contribution=float(c)) for k,a,b,c in zip(s['columns'],z,s['coefficients'],terms)],
                interpretation='Finite positive mathematical prediction; reliability failure if far outside observed scope. No clipping, correction or deletion.'))
        selected=[]
        for o in outer:
            s=states[o['outer_candidate_fit_ids'][o['selected']['nested_joint']]]
            item=dict(family=o['held_out_family'],candidate=s['candidate']['id'],rank=s.get('design_rank'),basis_count=s.get('basis_count'),condition_number=s.get('design_condition'))
            if 'physics' in s:
                p=s['physics'];best=min(x['sse'] for x in p['rate_trials'])
                item.update(physics_rate=p['rate'],coefficients=p['coefficients'],rate_at_grid_boundary=p['rate'] in (2**-8,2**8),
                    nearly_equal_rate_fits=sum(abs(x['sse']-best)<=1e-8*max(1,best) for x in p['rate_trials']))
            selected.append(item)
        diagnostics.append(dict(dataset=ds,target=t,outer_selected=selected,
            rank_deficient_states=sum(s.get('design_rank',100)<s.get('basis_count',0)+1 for s in states.values() if 'basis_count' in s)))
    save(OUT/'historical-v5-check.json',historical);save(OUT/'extreme-extrapolations.json',extremes)
    save(OUT/'fit-diagnostics.json',diagnostics);save(OUT/'negative-family-results.json',negative)
    save(OUT/'regret-summary.json',policies)
    for n in ('historical-v5-check','extreme-extrapolations','regret-summary'):save(PUBLIC/(n+'.json'),read(OUT/(n+'.json')))
    save(PUBLIC/'summary.json',dict(summary,status='completed_independently_verified',source_fit_summary_status=summary['status']))
    save(PUBLIC/'independent-verification.json',verification)
    text='''# V6 Intel and Pi timing: unchanged GPU method matrix

2026-11-03. Four separate timing tasks completed, using the exact same32-slot
matrix as GPU:28 runnable candidates and4 explicitly unavailable boosting slots.
No GPU score changes the representations, parameters, training algorithm or
inner selection rule. This is4736 unique numerical fits /9344 logical requests,
not new CNN inference, images or independent architectures. Each platform has
20 known architectures /60 conditions /180 historical runs. All931 pre-fit
fixture tests pass, including5 new CPU-adapter tests.

## Main result

The nested joint procedure improves Intel forward and pipeline prediction over
the V5-procedure reference, but worsens both Pi targets. A broad method search
does not automatically improve held-out-family transfer. Preserve this outcome,
the inferior presets and every negative family result. Times are ms/image;
the forward V5-procedure reference is newly evaluated, while pipeline V5 is
also checked against original historical evidence.

'''
    text+=table(['Dataset','Target','Joint R²','V5 R²','Joint MAE','V5 MAE','Joint equal-family MAE','Physics-family R²'],main_rows)
    text+='''
On Intel pipeline, joint MAE decreases from3.382 to2.560 ms/image; equal-family
MAE decreases from4.609 to2.828. The separately evaluated hybrid-family selector
has R²0.9231 and MAE2.509, versus joint R²0.9198/MAE2.560. This is a descriptive
comparison of two preregistered procedures, not permission to replace the joint
procedure with whichever has the highest outer score. Parameter/model choices
were made using inner original-unit equal-family MAE only.

On Pi pipeline, joint MAE increases from50.299 to59.730, equal-family MAE from
54.686 to61.960, and R² falls from0.5290 to0.4680. The physics-family selector
is a promising simpler procedure (R²0.7706, MAE45.105), and the hybrid family
has R²0.7632, but neither is automatically declared final using these outer
outcomes. Neither this study nor GPU results are prospective tests: all twenty
architectures and prior costs were already known. No cross-device model or
hardware-general coefficient transfer is demonstrated.

Family-specific outcomes remain mixed even on Intel. For pipeline, joint
ConvNeXt MAE falls from V5's17.200 to2.584 ms/image, while DenseNet MAE rises
from1.506 to5.029. On Pi pipeline, ConvNeXt rises from42.205 to93.835 and
DenseNet from56.620 to66.733; the large-classifier family remains near240.
The simpler physics-family procedure lowers Pi large-classifier MAE to129.579
but worsens ConvNeXt to120.505 and DenseNet to79.883. A higher pooled R² can
therefore coexist with worse errors in particular held-out families; none of
these families is removed to improve the headline metric.

## Extrapolation failures retained

Pi Elastic Net and expanded Ridge can produce enormous finite positive
predictions. For the nested Elastic Net ConvNeXt batch1 holdout, forward is
predicted at approximately3.195e10 ms/image against observed221.578; pipeline
is approximately1.883e10 against observed223.916. These are estimator failures,
not measured runtimes. The linear-MAC fraction is outside the training range.
The exact standardized predictors, coefficients and log contributions are
preserved in extreme-extrapolations.json. In these folds the target log-link
amplifies extrapolation. The same independently verified training-only scales
and Elastic Net KKT solution produce the extreme values; they are not repaired,
clipped, discarded or replaced by observed times. Very negative R² is valid
for such poor predictions. The joint selector does not select this extreme
Elastic Net fit for the ConvNeXt holdout; its own negative Pi outcome remains.

All predictions are strictly positive and finite; positivity alone does not
make them plausible or useful. Numerical verification passed; that verifies
implementation arithmetic, not scientific prediction reliability. Range flags,
condition numbers, profile-rate ambiguity and rank diagnostics remain explicit.
Logical bytes/rates are proxies, not actual traffic or measured hardware limits.
All families, including ConvNeXt, DenseNet and large-classifier models, remain
in FAMILY_ERRORS.md. No relabelling, exclusion or score-based search follows.

## Batch selection

On Intel, joint predictions choose4 for every architecture for both targets,
matching the simple always4 rule: mean regret4.255% forward and3.779% pipeline,
with maxima26.667%/22.368%. Better time prediction does not establish a better
configuration policy. On Pi, joint mean regret13.633% forward /12.604% pipeline
is worse than always4 at11.246%/10.949%. The separately evaluated hybrid
procedure achieves6.533%/5.649%, a useful exploratory observation that does not
retroactively select the deployed method. The full comparison retains all
fixed presets, four policies and observed/predicted ties. Mean regret weights
the20 models equally, not individual repeated images. No significance claim.

'''
    text+=table(['Dataset','Target','Method','Policy','Mean regret %','Median %','Maximum %','Zero-regret models'],policy_rows)
    text+='\n## Integrity and uncertainty\n\n'
    text+=f"Independent checks passed{verification['fit_states']} saved states,{verification['replayed_prediction_values']} replayed prediction values,{verification['selections']} selections,{verification['metric_rows']} metric rows and{verification['regret_rows']} regret rows. Maximum replayed inner-prediction absolute difference was{verification['max_prediction_absolute_difference']:.3g} ms. Both historical pipeline V5 references reproduce all60 predictions and all8 outer alpha choices. Exact deltas are in historical-v5-check.json.\n\n"
    text+='''
Architecture-level disjointness, every training-only transform, NNLS profile
KKT, Elastic Net KKT, augmented-system Ridge, direct-system GP/kernel prediction,
selection, ranges, metrics and regrets were checked without importing the V6
fitter into the independent verifier. The verifier changed only output path and
expected state count from the preserved GPU version, tested before registration.
No numeric fitting warning/failure, candidate fallback or automatic retry occurred.
Poor predictions and negative R² are scientific failures preserved as outcomes.

GP90% observation intervals and empirical held-out coverage/width are reported
in QUALITY.md. These conditional intervals use a plug-in mean and fixed noise
presets; they are not calibrated new-family or physical measurement uncertainty.
All data are known-outcome exploratory evidence; Pi retains mixed-campaign and
repeat-variation qualifications, and family taxonomy is inherited rather than
a proof of removal of every architectural similarity.

The pre-fit registration hash and complete code/data matrix are in artifacts.
All earlier GPU/stage1–3/V5 outputs retain their hashes. No new
device work, sensor, energy model, system change, CNN execution, package install
or thesis edit occurred. Figures use only saved predictions and the pre-existing
separate temporary Matplotlib runtime; the analysis venv is unchanged.

## Next work and current status

The platform-specific timing assessment is complete for the three separate GPU
protocols and Intel/Pi, with both forward and pipeline targets kept distinct.
The method matrix is closed: do not expand it in response to these outer scores.
Retain the joint procedure's Pi and small-GPU pipeline regressions alongside
the useful simpler physics/hybrid candidates. Do not choose a universal winner
from pooled R². Twenty already-known architectures are too little evidence for
such a claim, particularly with clear extrapolation and batch-ranking failures.

Next synthesize the fixed timing findings and prepare a limited prospective
validation design: choose diverse new architectures without their target costs,
freeze descriptors/code/model selection/forecasts, then allow later owner-run
acquisition as a separate step. Any decision to prioritize a simpler procedure
after this comparison is explicitly exploratory and needs untouched confirmation.
Keep source-qualified energy work separate. Large-GPU energy reliability is
still unresolved; do not fit reliable-energy models to those labels. No new
diagnostic collector or hardware experiment is enabled by this report.

Full metrics: COMPARISON.md; every nested family: FAMILY_ERRORS.md; predictor
support, model intervals and final all-known-label selections: QUALITY.md.
Final fit IDs/states are separate from OOF evidence under each task's final.json
and fits.jsonl.gz. The original run is one-use and already claimed. Saved-state
verification can be repeated with `.venv/bin/python scripts/verify_v6_cpu_timing.py`.
This writes only its own verification report; it never refits the estimators.

Figures: [predicted versus observed](predicted-observed.png) and
[all family errors](family-mape.png), with PDF exports. The figures show the
registered nested joint procedure, not the best outer-scoring method.
'''
    (PUBLIC/'REPORT.md').write_text(text)
    (PUBLIC/'COMPARISON.md').write_text('# All presets, nested selectors and references\n\nOuter-held-out time errors in ms/image; percentage errors in percent. All4 boosting slots are unavailable. Extreme/negative results are deliberately retained; no outer-score winner is selected here.\n\n'+table(['Dataset','Target','Method','R²','MAE','RMSE','MAPE %','Median APE %','P90 APE %','Equal-family MAE','Worst-family MAE','Worst-family MAPE %'],comparison))
    (PUBLIC/'FAMILY_ERRORS.md').write_text('# Every inherited family\n\nNested procedures and median reference, no family exclusions. Fixed-preset and per-model rows remain in artifacts. Time errors in ms/image. Negative family R² is retained, including sensitivity to small actual within-family variation.\n\n'+table(['Dataset','Target','Method','Family','R²','MAE','MAPE %'],family_rows))
    (PUBLIC/'QUALITY.md').write_text('# Predictor support and model intervals\n\nRaw input range violations and positivity are diagnostics, not reliability guarantees.\n\n'+table(['Dataset','Target','Method','Range-violation rows','Nonpositive predictions'],quality)+'\nNominal90% conditional GP observation intervals, widths in ms/image, not physical uncertainty.\n\n'+table(['Dataset','Target','Interval rows','Observed coverage %','Mean width'],gp)+'\nFinal all-known-label choices are separate from held-out predictions. Outer counts describe selection instability, not voting for a model.\n\n'+table(['Dataset','Target','Final selected preset','Outer selected counts'],finals))
    print(json.dumps(dict(status='reports_written',historical_v5_checks=historical,negative_family_results=len(negative))))


if __name__=='__main__':main()
