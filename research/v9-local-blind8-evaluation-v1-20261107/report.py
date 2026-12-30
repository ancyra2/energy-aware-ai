"""Complete report of frozen independent tests,including unfavorable comparisons."""
import statistics as st
import evaluate as e

def run():
    verification=e.read(e.OUT/'independent-verification.json');e.require(verification['status']=='passed','Independent arithmetic verification required')
    e.require(not (e.OUT/'REPORT.md').exists(),'Preserve existing report')
    rows=e.read(e.REG/'rows.json');metrics=e.read(e.OUT/'metrics.json');predictions=e.read(e.OUT/'predictions-vs-actuals.json');regrets=e.read(e.OUT/'batch-regret.json')
    pooled={(r['dataset'],r['method']):r for r in metrics if r['scope']=='pooled'};primary=[pooled[ds,'V8_joint'] for ds in e.SETS]
    dev={r['dataset']:r for r in e.read(e.REG/'development-reference.json')};lock=e.read(e.REG/'reporting-lock.json')
    def num(x):return 'undefined' if x is None else f'{x:.6f}'
    labels={'intel':'Intel package-0','g_long':'GPU LONG12288','g_short':'GPU SHORT300'}
    lines=['# Local independent-eight energy prediction tests —2026-11-07','',
        'All240 owner-run inference-energy jobs passed their saved-file audits:72Intel,96GPU LONG,72GPU SHORT300. They form80 three-repeat model/batch means from the same eight energy-test architectures. No Pi acquisition occurred. All80 forecasts and32 declared method aliases were fixed before numeric holdout acquisition;no fitting,forecast replacement,source correction or exclusion occurred.','',
        '## Frozen primary independent-test results','',
        '| Protocol | Architectures | Conditions / runs | Frozen full32 route | Test R² | MAE J/image | RMSE J/image | MAPE % |','| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in primary:
        ds=r['dataset'];route=next(x['primary_route'] for x in rows if x['dataset']==ds)
        lines.append(f"| {labels[ds]} |8|{r['n']} / {e.SETS[ds]['runs']}|{route}|{num(r['headline_r2'])}|{num(r['mae'])}|{num(r['rmse'])}|{num(r['mape_percent'])}|")
    lines+=['','These are independent energy-target test scores against genuine three-repeat means,not training fit or development cross-validation. R² is1−SSE/SST in original J/image units;SST is retained in metrics.json. No numerical success threshold was declared. Eight architectures remain the independent architecture count;repeats/batches do not create80/240 independent CNNs. Energy domains/protocols are kept separate;there is no combined cross-platform R².','',
        '## Development versus test —different assessments','',
        '| Protocol |32-DEV outer-family OOF R² | Frozen eight-model test R² |','| --- | --- | --- |']
    for r in primary:lines.append(f"|{labels[r['dataset']]}|{num(dev[r['dataset']]['headline_r2'])}|{num(r['headline_r2'])}|")
    lines+=['','Development OOF repeatedly trains on fewer families and performs inner selection per outer fold. The independent test uses the final model selected by full32-development inner folds,then frozen before its target acquisition. Its eight architectures,energy spread and family overlap differ. A higher independent R² therefore does not reverse the difficult-family development failures or prove reliable transfer to every unseen family. In particular the retained SHORT300 development selector failed on held-family ConvNeXt extrapolation;the final full32 SHORT route is C_sum. No ConvNeXt or other difficult test observation was dropped.','',
        '## Every frozen comparison','',
        '| Method | Intel R² | Intel MAPE % | LONG R² | LONG MAPE % | SHORT300 R² | SHORT300 MAPE % |','| --- | --- | --- | --- | --- | --- | --- |']
    methods=['V8_joint',*[m for m in lock['methods'] if m!='V8_joint']]
    for method in methods:
        values=[]
        for ds in e.SETS:r=pooled[ds,method];values.extend([num(r['headline_r2']),num(r['mape_percent'])])
        lines.append('| '+method+' | '+' | '.join(values)+' |')
    lines+=['','All declared comparisons retain full coverage. Favorable comparisons do not replace the frozen V8_joint primary,and all negative scores remain. D methods use their pre-test predicted quotient and predicted pipeline time,never measured test time. Full MAE/RMSE/median APE/model/family/batch metrics and exact coverage are in metrics.json and coverage.json.','',
        '## Per-model primary errors','',
        '| Model | Intel MAPE % | LONG MAPE % | SHORT300 MAPE % |','| --- | --- | --- | --- |']
    for model in e.read(e.PLAN)['holdout_models']:
        values=[num(next(r['mape_percent'] for r in metrics if r['dataset']==ds and r['method']=='V8_joint' and r['scope']=='model' and r['group']==model)) for ds in e.SETS]
        lines.append('| '+model+' | '+' | '.join(values)+' |')
    lines+=['','## Repeat variability and source context','',
        '| Protocol | Median energy CV % | Maximum energy CV % | Cells with CV>10% | Cells with recorded primary OOD warnings |','| --- | --- | --- | --- | --- |']
    variability={}
    for ds in e.SETS:
        rr=[r for r in rows if r['dataset']==ds];cvs=[r['cv_percent'] for r in rr];v=dict(median_cv_percent=st.median(cvs),max_cv_percent=max(cvs),cells_over_10_percent=sum(x>10 for x in cvs),cells_with_recorded_ood_warning=sum(bool(r['ood_warnings']) for r in rr));variability[ds]=v
        lines.append(f"|{labels[ds]}|{num(v['median_cv_percent'])}|{num(v['max_cv_percent'])}|{v['cells_over_10_percent']}/{len(rr)}|{v['cells_with_recorded_ood_warning']}/{len(rr)}|")
    lines+=['','All individual repeat values,SD/CV and high-variation cells remain. Recorded OOD warnings reproduce the original limited primary feature-range check;absence is not proof of exhaustive in-distribution coverage. The original SHORT300 bridge remains review_required,with historical session drift and high-CV development labels preserved. Same-work tests do not waive that original gate.','']
    source_context={}
    for ds in ('g_long','g_short'):
        a=e.read(e.SETS[ds]['audit']/'audit.json');ratios=[r['counter_to_nominal_power_integral_ratio'] for r in a['runs'] if r['counter_to_nominal_power_integral_ratio'] is not None]
        context=dict(inter_run_counter_decreases=a['inter_run_counter_decreases'],nonserial_monotonic_windows=a['nonserial_monotonic_windows'],temperature_range_c=a['temperature_boundary_range_c'],missing_temperature_boundaries=a['missing_temperature_boundaries'],
            nominal_integral_ratios_available=len(ratios),counter_to_nominal_integral_median=st.median(ratios) if ratios else None,ratio_min=min(ratios) if ratios else None,ratio_max=max(ratios) if ratios else None);source_context[ds]=context
        lines.append(f"{labels[ds]}: inter-run counter decreases{context['inter_run_counter_decreases']};nonserial monotonic windows{context['nonserial_monotonic_windows']};recorded boundary temperature range{context['temperature_range_c']}°C. Counter/nominal-power-integral ratio median{num(context['counter_to_nominal_integral_median'])},range[{num(context['ratio_min'])},{num(context['ratio_max'])}],available{len(ratios)}/{a['completed_runs']}. These are descriptive source observations,not correction factors or physical validation.")
    lines+=['','G query audits verify two energy endpoints per worker,zero interval total-energy polling,the original eight non-energy fields100ms,three temperatures,shared session/handle and1.2s tail. This preserves the treatment chosen after the earlier polling-associated approximately-twofold issue;it does not establish physical accuracy or eliminate every source/window discrepancy. NVML source labels and RAPL package labels remain uncalibrated,include non-process effects,and do not represent common whole-system energy.','',
        '## Primary batch-choice regret','',
        '| Protocol | Policy | Mean regret % | Median % | Maximum % |','| --- | --- | --- | --- | --- |']
    for ds in e.SETS:
        rr=[r for r in regrets if r['dataset']==ds and r['method']=='V8_joint']
        for key in ('predicted','always_smallest','always_largest','training_policy'):
            values=[100*r['regret'][key] for r in rr];lines.append(f"|{labels[ds]}|{key}|{num(st.mean(values))}|{num(st.median(values))}|{num(max(values))}|")
    lines+=['','Regret evaluates choosing among the registered batches using frozen energy predictions. Always-smallest/largest and the original DEV-only normalized policy are retained. All768 method/model/protocol regret rows remain;test labels are used only to evaluate choices,not make them.','',
        '## Disclosure,verification and next scope','',
        'The owner explicitly omitted numeric runtime-readiness campaigns;no readiness success receipt is claimed. All measurements nevertheless passed the saved work/runtime/environment/checkpoint/source accounting audit. Static descriptors and earlier forecasts were exposed before the final SHORT300 development fit and protocol choice;the fixed DEV-only fitting design excluded holdout descriptors/targets. Intel costs became available before GPU controller registration,but all80 forecasts stayed fixed from before Intel acquisition. These qualifications rule out an untouched all-pipeline/all-platform blindness claim.','',
        f"Independent verification replays{verification['raw_runs_reconstructed']} raw observations,{verification['condition_means_checked']} means,{verification['frozen_predictions_checked']} frozen comparison predictions,{verification['metric_rows_decimal_checked']} metric rows using Decimal arithmetic,and{verification['regret_rows_checked']} batch-regret decisions. Forecast-before-acquisition chronology and null original forecast actual fields pass. Zero estimator fits,hardware jobs,exclusions or corrections. V18 and every previous source/raw/claim/model/forecast remain intact.",'',
        'Pi is the remaining platform in this experimental expansion. Its prior historical results remain preserved. A future Pi extension must disclose that the same architectures now have revealed local costs;the present Intel/GPU results do not validate Pi software energy or establish cross-platform transfer. No new Pi campaign,package installation or thesis DOCX edit occurred in this evaluation.']
    (e.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    e.save(e.OUT/'source-context.json',source_context);e.save(e.OUT/'variability.json',variability)
    summary=dict(status='complete_independently_verified_local_eight_tests',conditions=80,raw_runs=240,independent_architectures=8,primary=primary,
        variability=variability,estimator_fits=0,hardware_runs=0,pi_deferred=True,report=str(e.OUT/'REPORT.md'))
    e.save(e.OUT/'delivery-summary.json',summary);e.check()
    files={**e.read(e.REG/'inputs.json')}
    for directory in (e.REG,e.OUT):files.update({str(p.relative_to(e.ROOT)):e.sha(p) for p in directory.rglob('*') if p.is_file()})
    e.hashes(files);e.save(e.OUT/'seal.json',dict(version=e.VERSION,files=files));return summary
