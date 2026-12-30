"""Report every declared comparison without promoting an outer-score winner."""
import csv,statistics as st
import core as c

def run():
    c.require(not (c.OUT/'REPORT.md').exists(),'Preserve existing report')
    check=c.read(c.OUT/'independent-verification.json');c.require(check['status']=='passed','Independent replay required')
    metrics=c.read(c.OUT/'metrics.json');final=c.read(c.OUT/'final-models.json');failures=c.read(c.OUT/'failures.json');regrets=c.read(c.OUT/'regrets.json');coverage=c.read(c.OUT/'coverage.json')
    pooled=[m for m in metrics if m['scope']=='pooled'];primary=[m for m in pooled if m['method']=='V8_joint']
    def number(x):return 'unavailable' if x is None else f'{x:.6f}'
    lines=['#32-DEV Intel and G LONG energy prediction —2026-11-07','','The owner-authorized expanded development study is complete. Intel and G LONG are separate tasks,each with32 known architectures/18 conservative families. Intel uses96 three-repeat means/288 raw runs at batches1/2/4; G LONG uses128 means/384 raw runs at batches8/16/32/64. Twelve unchanged V8 candidates and bounded direct/physics/product controls use nested leave-one-family-out evaluation with architecture-balanced inner MAE. No new hardware run,CNN training,raw correction or holdout outcome was used.','','## Primary nested-family OOF result','','| Protocol | Conditions | Architecture-balanced MAE J/image | RMSE J/image | Pooled OOF R² | MAPE % |','| --- | --- | --- | --- | --- | --- |']
    for m in primary:lines.append(f"| {m['dataset_id']} | {m['n']}/{m['expected_conditions']} | {number(m['architecture_balanced_mae'])} | {number(m['rmse'])} | {number(m['headline_r2'])} | {number(m['mape_percent'])} |")
    lines+=['','These are development out-of-family OOF scores,not training R² and not the independent eight-model test. The final full32 fit has no independent score of its own. Candidate choice is inner-only in each outer fold; an outer-score comparison does not replace the preregistered primary V8_joint procedure. All current32 outcomes were already known during the research history,so this remains exploratory development.','','## Every declared comparison','','| Protocol | Method | Available conditions | MAE J/image | R² (full coverage only) | MAPE % |','| --- | --- | --- | --- | --- | --- |']
    for ds in c.DATASETS:
        for cv in [x for x in coverage if x['dataset_id']==ds]:
            m=next((x for x in pooled if x['dataset_id']==ds and x['method']==cv['method']),None)
            lines.append(f"| {ds} | {cv['method']} | {cv['predictions']}/{cv['expected_conditions']} | {number(m['mae']) if m else 'unavailable'} | {number(m['headline_r2']) if m else 'unavailable'} | {number(m['mape_percent']) if m else 'unavailable'} |")
    lines+=['','V8_A is inner-selected operator-aware log-Ridge; B is nonnegative operator-cost; C is the small residual on a freshly fit same-context physics base. F0 is the original operator-mix control. D is a statistical counter/pipeline-quotient predictor times a predicted pipeline time,with context-matched component fits; no measured test time is used and no calibrated-power claim follows. Direct Ridge controls are the fixed four earlier V6 presets,not an exhaustive search of all old28 algorithms.','','## Final full-development choices','','| Protocol | Method | Inner-selected route |','| --- | --- | --- |']
    for p in final['protocols']:
        for alias,key in p['selected'].items():lines.append(f"| {p['dataset_id']} | {alias} | {key or 'unavailable'} |")
    lines+=['','These choices come from full32 inner-family OOF only. final-models.json contains every successful full-data candidate state,feature order,training membership,scalers,coefficients and same-context bases. model-seal.json pins the full artifact; no blind-eight forecasts are generated here.','','## Primary per-family errors','','| Protocol | Held-out family | Conditions | MAE J/image | R² |','| --- | --- | --- | --- | --- |']
    for m in metrics:
        if m['method']=='V8_joint' and m['scope']=='family':lines.append(f"| {m['dataset_id']} | {m['group']} | {m['n']} | {number(m['mae'])} | {number(m['r2'])} |")
    lines+=['','All negative family scores and small within-family R² denominators remain. Full model/batch/family/preset records are in metrics.json/metrics.csv. Batches and repeats are not independent architectures.','','## Primary batch-choice regret','','| Protocol | Choice | Mean regret % | Median regret % | Max regret % |','| --- | --- | --- | --- | --- |']
    for ds in c.DATASETS:
        rr=[r for r in regrets if r['dataset_id']==ds and r['method']=='V8_joint']
        for key in ['predicted','always_smallest','always_largest','training_policy']:
            vals=[100*r['regret'][key] for r in rr]
            if vals:lines.append(f"| {ds} | {key} | {st.mean(vals):.6f} | {st.median(vals):.6f} | {max(vals):.6f} |")
    lines+=['','The training policy uses only outer-training models normalized by their own training batch minima. Batch-choice regret is an energy-only comparison,not an accuracy-constrained deployment or global architecture recommendation.','','## Integrity and remaining limits','',f"Independent verification checks{check['states_checked']} successful states,{check['attempted_contexts_checked']} attempted fit contexts,{check['raw_repeats_reconstructed']} raw normalizations,{check['outer_predictions_replayed']} outer predictions and{check['selections_checked']} selection records. Preserved failure records:{len(failures)}. All missing-method coverage is explicit; no clipping,fallback,selected repeat removal or post-outcome grid adjustment occurs.",'','Original69-field static meanings remain; five new interpolation/division diagnostics are excluded from this fixed matrix. F4 legacy logical visits omit those two categories by definition; these partial proxies are not full FLOPs,traffic or physical layer energy. Unknown interpolation mode and unavailable actual-memory/kernel properties remain. Source labels are uncalibrated RAPL package/NVML-device counters,with mixed-session/background/window/thermal/label-noise limitations. The earlier bridges are descriptive compatibility controls,not physical calibration. Product quotient × predicted time does not correct either energy source.','','SHORT original300-image bridge and12000-image qualification remainreview_required. Pi5 is deferred. Eight independent energy holdouts were not read or predicted; no acquisition path or independent-test score is delivered. Old studies,coefficients,checkpoints,raw records and V18 stay preserved. The next independent validation requires separately frozen forecasts and owner-run registration; no automatic holdout measurement or claim of unseen-family generalization.']
    (c.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    for name,rows in [('metrics.csv',metrics),('regrets.csv',regrets)]:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (c.OUT/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    for name in ['SPEC.md','DECISIONS.md']:(c.OUT/name).write_text((c.HERE/name).read_text())
    files={**c.read(c.REG/'inputs.json')}
    for d in [c.REG,c.OUT]:
        for p in d.rglob('*'):
            if p.is_file():files[str(p.relative_to(c.ROOT))]=c.sha(p)
    c.verify_hashes(files);c.save(c.OUT/'seal.json',dict(version=c.VERSION,files=files))
    summary=dict(status='complete_independently_verified_known32_development',primary_results=primary,states=check['states_checked'],attempted_states=7912,raw_runs=672,holdout_used=False,hardware_runs=0,report=str(c.OUT/'REPORT.md'))
    c.save(c.OUT/'delivery-summary.json',summary);return summary
if __name__=='__main__':print(c.json.dumps(run(),indent=2))
