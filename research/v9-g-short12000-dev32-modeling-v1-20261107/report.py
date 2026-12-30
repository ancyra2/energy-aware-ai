"""Complete SHORT development results, preserving every declared comparison."""
import csv
import statistics as st
import core as c

def run():
    c.require(not (c.OUT/'REPORT.md').exists(),'Preserve report')
    verification=c.read(c.OUT/'independent-verification.json');c.require(verification['status']=='passed','Independent audit required')
    metrics=c.read(c.OUT/'metrics.json');coverage=c.read(c.OUT/'coverage.json');regrets=c.read(c.OUT/'regrets.json')
    final=c.read(c.OUT/'final-models.json');failures=c.read(c.OUT/'failures.json')
    pooled=[r for r in metrics if r['scope']=='pooled'];primary=next(r for r in pooled if r['method']=='V8_joint')
    def num(x):return 'unavailable' if x is None else f'{x:.6f}'
    lines=['# GPU SHORT12000 single-pass32-DEV prediction results','',
           'All96 adopted single-run labels from32 known development architectures are retained. Batches1/2/4 use12000 measured images and40 warm-up images,panel100x120. Each condition has one actual observation; sample SD/CV remain unavailable. The original300-image data and earlier controls do not enter training. No new hardware or CNN execution occurred.','',
           '## Primary grouped development result','',
           f"V8_joint: pooled outer-family OOF R² {num(primary['headline_r2'])}; architecture-balanced MAE {num(primary['architecture_balanced_mae'])} J/image; RMSE {num(primary['rmse'])}; MAPE {num(primary['mape_percent'])}%. Coverage {primary['n']}/96.",'',
           'These are nested18-family development predictions,not training fit R² or independent eight-model tests. All transforms/rates/coefficients and candidate selection use only their current training families. Single-observation noise,prior development exposure,mixed-session context and uncalibrated NVML labels limit interpretation. No favorable outer comparison replaces the primary inner-selected procedure.','',
           '## Every declared comparison','',
           '| Method | Coverage | MAE J/image | Pooled OOF R² | MAPE % |','| --- | --- | --- | --- | --- |']
    for cv in coverage:
        row=next((r for r in pooled if r['method']==cv['method']),None)
        lines.append(f"| {cv['method']} | {cv['predictions']}/96 | {num(row['mae']) if row else 'unavailable'} | {num(row['headline_r2']) if row else 'unavailable'} | {num(row['mape_percent']) if row else 'unavailable'} |")
    lines+=['','## Full-development inner selections','']
    lines += [f'- {alias}: {key}' for alias,key in final['protocols'][0]['selected'].items()]
    lines+=['','These choices use the full32 inner-family OOF selection only; final full-data states have no independent score. Twelve original V8 candidates,unchanged F0–F4 definitions and bounded reference procedures are retained. D is a predicted statistical quotient times a predicted pipeline time with matched training context,not physical-power modeling or measured-test-time access.','',
            '## Primary held-family results','',
            '| Family | Conditions | MAE J/image | R² |','| --- | --- | --- | --- |']
    for row in metrics:
        if row['method']=='V8_joint' and row['scope']=='family':
            lines.append(f"| {row['group']} | {row['n']} | {num(row['mae'])} | {num(row['r2'])} |")
    lines+=['','All negative scores and small family R² denominators remain visible in metrics.json/CSV. Batches are not independent architectures.','',
            '## Primary batch-choice regret','',
            '| Choice | Mean % | Median % | Maximum % |','| --- | --- | --- | --- |']
    rr=[r for r in regrets if r['method']=='V8_joint']
    for key in ('predicted','always_smallest','always_largest','training_policy'):
        values=[100*r['regret'][key] for r in rr]
        lines.append(f'| {key} | {st.mean(values):.6f} | {st.median(values):.6f} | {max(values):.6f} |')
    lines+=['','## Verification and next scope','',
            f"Independent replay checks {verification['states_checked']} states,{verification['raw_repeats_reconstructed']} genuine raw observations,{verification['outer_predictions_replayed']} outer predictions and{verification['inner_prediction_values_replayed']} inner prediction values. Failures retained:{len(failures)}. No clipping,source scaling,selected exclusion,grid expansion or repeat fabrication. Full state/training/schema/source hashes are saved.",'',
            'Intel/G LONG32-DEV studies remain unchanged. Owner now defers Pi and authorizes the three local independent tests. Next is a separate80-condition forecast lock (Intel24,SHORT24,LONG32) before any independent-eight numerical readiness or measurement. These holdouts are independent energy targets,not all unseen families. SHORT tests must match12000 measured/40 warm-up images and the adopted single-pass scope. No holdout forecast or acquisition occurs in this study. V18 and every old study/raw record remain intact.']
    (c.OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    for name,rows in [('metrics.csv',metrics),('regrets.csv',regrets)]:
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (c.OUT/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    for name in ('SPEC.md','DECISIONS.md'):(c.OUT/name).write_text((c.HERE/name).read_text())
    hashes={**c.read(c.REG/'inputs.json')}
    for directory in (c.REG,c.OUT):
        hashes.update({str(p.relative_to(c.ROOT)):c.sha(p) for p in directory.rglob('*') if p.is_file()})
    c.verify_hashes(hashes);c.save(c.OUT/'seal.json',dict(version=c.VERSION,files=hashes))
    summary=dict(status='complete_independently_verified_known32_single_pass_short',primary_results=[primary],
                 states=verification['states_checked'],attempted_states=3956,raw_runs=96,repeats_per_condition=1,
                 holdout_used=False,hardware_runs=0,report=str(c.OUT/'REPORT.md'))
    c.save(c.OUT/'delivery-summary.json',summary);return summary

if __name__=='__main__':print(c.json.dumps(run(),indent=2))
