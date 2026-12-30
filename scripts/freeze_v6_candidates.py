#!/usr/bin/env python3
"""Export existing final states only. Selection is expressly outcome-aware."""
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/models/v6-timing-candidates-v1-20261103'
PUBLIC=ROOT/'docs/analysis/v6-candidate-lock-v1-20261103'
SYN=ROOT/'artifacts/analysis/v6-timing-synthesis-v1-20261103'
PRIMARY={'pi':'nested_physics_proxy','intel':'nested_hybrid','gpu_short':'nested_physics_proxy','gpu_long':'nested_physics_proxy','gpu_large':'nested_physics_proxy'}
VARIANTS={'physics':'nested_physics_proxy','hybrid':'nested_hybrid','v5':'nested_v5_procedure'}
RATIONALES={
 'pi':'Prioritize simple positive compute/logical-byte timing proxy, lower pooled and worst-family MAE than hybrid; retain hybrid because equal-family MAE and batch regret can favor it. DenseNet/ConvNeXt transfer remains poor.',
 'intel':'Hybrid improves both pooled/equal-family timing errors against physics and V5, with qualified family failures retained; batch ranking still matches always4.',
 'gpu_short':'Simple physics family improves forward/pipeline errors versus V5 and avoids unstable broad joint selection; batch ranking merely matches always4.',
 'gpu_long':'Simple physics family improves both targets versus V5; hybrid and joint long-pipeline errors are worse. Keep this protocol separate from short GPU.',
 'gpu_large':'Use simple physics family consistently for timing, including stronger pipeline MAE than hybrid. Elastic Net forward has lower MAE and is retained in source evidence; this is a simplicity/interpretability choice, not all-metric dominance. Batch ranking remains limited.'}


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def main():
    oldreg=read(SYN/'registration.json');complete=read(SYN/'completion.json')
    protected={**oldreg['protected_hashes'],**oldreg['sources'],**complete['files']}
    for name in ('registration.json','completion.json'):protected[str((SYN/name).relative_to(ROOT))]=sha(SYN/name)
    for n,h in protected.items():assert sha(ROOT/n)==h,n
    OUT.mkdir(parents=True,exist_ok=False);PUBLIC.mkdir(exist_ok=False)
    sources={n:sha(ROOT/n) for n in ('scripts/freeze_v6_candidates.py','scripts/predict_v6_candidate.py','src/energy_benchmark/models/v6_candidates.py','tests/test_v6_candidates.py')}
    save(OUT/'registration.json',dict(created_at_utc=datetime.now(timezone.utc).isoformat(),selection='outcome-aware exploratory candidate lock, not a new unbiased model comparison',
        primary_procedures=PRIMARY,variants=VARIANTS,rationales=RATIONALES,protected_hashes=protected,sources=sources,
        fits_performed=0,grid_expansion=False,primary_policy='One method family per platform/protocol for both timing targets; exact preset inherited from existing final inner tuning'))
    data=read(SYN/'summary.json');models=[];cards=[];coefficients=[]
    catalog=read(ROOT/'artifacts/analysis/v6-static-features-v1-20261103/batch_features.json')
    save(OUT/'descriptor-catalog.json',catalog)
    for task in data['tasks']:
        ds,t=task['dataset'],task['target'];base=ROOT/'artifacts/analysis'/task['source_study']/ds/t
        final=read(base/'final.json');allstates={s['fit_id']:s for s in map(json.loads,gzip.open(base/'fits.jsonl.gz','rt'))}
        metrics=read(base/'metrics.json');policies=[r for r in data['batch_policies'] if r['dataset']==ds and r['target']==t]
        for procedure in VARIANTS.values():
            if procedure not in final['selected']:continue
            preset=final['selected'][procedure];state=allstates[final['candidate_fit_ids'][preset]]
            if len(state['training_condition_ids'])!=task['condition_count']:raise ValueError('Not the full final training pool')
            path=OUT/'models'/ds/t/(procedure+'.json');path.parent.mkdir(parents=True,exist_ok=True);save(path,state)
            model=dict(dataset=ds,target=t,procedure=procedure,preset=preset,primary=procedure==PRIMARY[ds],path=str(path.relative_to(OUT)),sha256=sha(path),
                source_state_archive=str((base/'fits.jsonl.gz').relative_to(ROOT)),source_fit_id=state['fit_id'],source_final=str((base/'final.json').relative_to(ROOT)))
            models.append(model)
            m=next(x for x in metrics if x['method']==procedure and x['scope']=='pooled')
            cards.append(dict(**model,rationale=RATIONALES[ds],existing_procedure_oof_metrics=m,
                oof_metric_scope='Historical within-family nested selector, not an unbiased test of this outcome-aware primary choice or fixed all-label fit',
                final_inner_selection_score=final['trials'][preset]['equal_family_mae'],
                batch_policies=[r for r in policies if r['method']==procedure],
                limitations=['Already-known20 architectures; not new-model prospective validation','Only frozen setup and allowed batches','Timing only; no energy prediction',
                    'Final all-label fitted coefficients are not evaluated on an untouched test set','Logical bytes/rates are proxies; feature extrapolation can fail','No general hardware transfer or accuracy/energy-saving guarantee']))
            coefficients.append(dict(dataset=ds,target=t,procedure=procedure,preset=preset,
                physics=state.get('physics'),columns=state['columns'],means=state.get('means'),scales=state.get('scales'),intercept=state.get('intercept'),
                coefficients=state.get('coefficients'),training_raw_min=state['raw_min'],training_raw_max=state['raw_max']))
    runtime=('src/energy_benchmark/models/v6_candidates.py','src/energy_benchmark/benchmark/v6_timing.py','src/energy_benchmark/benchmark/method_comparison.py',
             'src/energy_benchmark/benchmark/v6_reproduction.py','src/energy_benchmark/models/static_v6.py')
    index=dict(version='v6-timing-candidates-v1-20261103',status='exploratory_locked_candidates_not_prospectively_validated',
        primary_procedures=PRIMARY,variants=VARIANTS,feature_rule=catalog['rule_version'],targets=['forward_ms_per_image','pipeline_ms_per_image'],
        allowed_batches={ds:[8,16,32,64] if ds=='gpu_large' else [1,2,4] for ds in PRIMARY},
        runtime_code_hashes={n:sha(ROOT/n) for n in runtime},models=models)
    assert len(models)==28 and sum(m['primary'] for m in models)==10
    save(OUT/'bundle.json',index);save(OUT/'model-cards.json',cards);save(PUBLIC/'model-cards.json',cards);save(PUBLIC/'coefficients.json',coefficients)
    save(PUBLIC/'selection.json',dict(primary_procedures=PRIMARY,rationales=RATIONALES,status=index['status'],models=models))
    rows=['| Protocol | Target | Primary preset | Procedure OOF R² | MAE ms/image | Equal-family MAE |','| --- | --- | --- | --- | --- | --- |']
    for c in cards:
        if c['primary']:
            m=c['existing_procedure_oof_metrics'];rows.append(f"| {c['dataset']} | {c['target']} | {c['preset']} | {m['r2']:.6f} | {m['mae']:.6f} | {m['equal_family_mae']:.6f} |")
    report='''# V6 timing candidates: selection and artifact lock v1

2026-11-03. The candidate lock draws on existing
results, without new measurement or model search. These are usable, versioned
V6 timing candidates, not a newly validated final model or a thesis revision.

## Selection and its evidence limits

Intel: hybrid for forward/pipeline. Pi: physics proxy for both, with hybrid
retained as an alternative for equal-family errors and batch choices. All three
GPU protocols: physics proxy, with separate coefficients/targets per protocol.
This gives10 primary states plus10 physics/hybrid alternatives and8 V5 references:
28 exact exports from already fitted final all-known-label states. No refitting,
outer-best-preset search, ensemble, clipping or new model family occurs.

This method-family prioritization is explicitly outcome-aware and exploratory.
Within each chosen family, retain the preset selected by the previous final
all-label inner tuning; do not substitute the preset with the best outer score.
The table below reports the historical family-selector OOF procedure, whose
presets could differ between folds. It is not an unbiased test of today's
primary-family choice and not held-out accuracy of the exported fixed state.

'''
    report+='\n'.join(rows)+'\n\n'
    for ds,why in RATIONALES.items():report+=f'**{ds}:** {why}\n\n'
    report+='''
All other candidates and failures remain in the prior comparison, including the
better large-GPU Elastic Net forward MAE. Physics does not dominate every metric.
Pi hybrid lowers mean batch regret but its pooled timing MAE is worse than the
physics family; primary timing and batch-policy evidence are not interchangeable.
No learned batch policy is declared superior universally. V5 is unavailable for
large batches; no extrapolated1/2/4 indicator reference is invented.

## What is frozen

bundle.json records exact state hashes, primary/alternative identities, allowed
batch values, descriptor version and runtime code hashes. Every state preserves
all original coefficients, training-only normalization, intercept, proxy medians,
rate profile, training IDs and feature ranges. model-cards.json records provenance,
historical procedure metrics, final inner score, regret and limitations.
coefficients.json is the readable parameter catalog; serialized model files are
the executable source of truth. Old V5 and all existing evidence stay unchanged.

Physics: T=beta0+beta1*shape(r*M/m0,Q/q0), optionally+beta2/B; shape is max or sum.
M is MACs/image; Q is the amortized single-weight-read/logical-visit byte proxy.
Hybrid multiplies this baseline by exp(intercept+sum(coef_j*(x_j-mean_j)/sd_j)).
The recorded ordered columns, natural logs and interactions must be used exactly.
V5-procedure uses its original log-target Ridge and batch2/4 indicators. Fitted
rates, tensor proxies and coefficients are not measured hardware capacities.

## Static-only use

From repository root, a known descriptor can demonstrate loading and prediction:

```bash
PYTHONPATH=src .venv/bin/python scripts/predict_v6_candidate.py --dataset intel --target pipeline_ms_per_image --feature-key resnet18:batch=4
```

Use --variant physics, hybrid or v5 for retained alternatives. Default primary
uses the recorded platform/protocol choice. Use --features FILE for one static
descriptor row with matching rule_version, features.batch_size and all ordered
predictor columns; no CNN, checkpoint loading, sensor or numeric fitting occurs.
The frozen descriptor-catalog.json is copied from stage3 and describes previously
known models; those example outputs are in-sample demonstrations, not prospective
forecasts. New descriptor extraction/benchmarking is not performed here.

Always choose the protocol and target explicitly. Small-batch models accept
only1/2/4 and large-GPU models only8/16/32/64. Predicting other batch values under
this version is rejected. Missing/nonfinite descriptors, mismatched rule versions,
modified states or changed runtime code also fail explicitly. Out-of-range
allowed-column values are reported, without silently clipping or guaranteeing
reliability. A positive returned value may still be wrong. The CLI emits only
predicted ms/image, qualifications and provenance, not measured cost.

These models apply only to the saved FP32 execution/input/preprocessing/runtime
settings documented in the linked source studies. Changing image shape, backend,
precision, threads, hardware or acquisition protocol requires a separate scope;
the loader does not certify those external conditions. Forward and pipeline
targets remain distinct. Pi retains its mixed-campaign limitations. No energy,
whole-system saving, flight qualification or arbitrary-device transfer claim.

## Verification and status

The export verifier checks exact equality with all28 original final states and
their final-choice IDs, and independently replays predictions on the already
known training descriptors. This is serialization/runtime verification only;
no new generalization score is computed or claimed. Runtime fixtures also test
invalid batches, altered states, missing descriptors and rule mismatches.
All previous hash-pinned files, including V14, are checked again before closure.

V6 timing candidate packaging is now ready for use within these limits. New
measurements and independent validation remain optional later work, not a hidden
prerequisite to this export. Energy research and Word editing remain separate.
See [fixed evidence synthesis](../v6-timing-synthesis-v1-20261103/REPORT.md),
[full method definitions](../../V6_GPU_TIMING_V1.md) and model-cards.json.
'''
    (PUBLIC/'REPORT.md').write_text(report)
    for n,h in protected.items():assert sha(ROOT/n)==h,n
    print(json.dumps(dict(status='exported_verification_pending',models=len(models),primary_models=10,bundle=str(OUT/'bundle.json'),report=str(PUBLIC/'REPORT.md'))))


if __name__=='__main__':main()
