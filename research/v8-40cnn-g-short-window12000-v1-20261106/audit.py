"""Use the verified raw duration auditor, then review full small-batch coverage."""
from pathlib import Path
import statistics as st, math, sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import experiment as exp
OUT=exp.ROOT/'artifacts/analysis'/exp.VERSION

def summarize(rows):
    exp.require(len(rows)==27,'All 27 qualification controls required')
    references=exp.read(exp.REG/'plan.json')['same_length_reference_conditions'];means=[]
    for model,batch in exp.CELLS:
        rs=[r for r in rows if (r['model'],r['batch_size'])==(model,batch)]
        exp.require(len(rs)==3 and {r['repeat_index'] for r in rs}=={1,2,3} and all(r['measured_images']==12000 for r in rs),'Three exact12000-image repeats per control cell required')
        exp.require(all(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>0 for r in rs for k in ['j_per_image','pipeline_s','counter_over_nominal_integral']),'Invalid qualification label')
        v=[r['j_per_image'] for r in rs];t=[r['pipeline_s'] for r in rs];cv=100*st.stdev(v)/st.mean(v)
        ref=next((r for r in references if (r['model'],r['batch_size'])==(model,batch)),None)
        comparison=None
        if ref is not None:
            comparison=exp.expansion.compare_bridge(dict(model=model,batch_size=batch,energy_mean=ref['mean_j_per_image'],energy_sd=ref['sample_sd_j_per_image'],pipeline_mean=ref['mean_pipeline_s']),v,t)
        means.append(dict(model=model,batch_size=batch,measured_images=12000,repeats=3,mean_j_per_image=st.mean(v),
            sample_sd_j_per_image=st.stdev(v),energy_cv_percent=cv,mean_pipeline_s=st.mean(t),
            pipeline_cv_percent=100*st.stdev(t)/st.mean(t),median_counter_over_nominal_integral=st.median(r['counter_over_nominal_integral'] for r in rs),
            energy_cv_review_flag=cv>10,has_exact_length_reference=ref is not None,
            reference_energy_ratio=comparison['energy_ratio'] if comparison else None,
            reference_pipeline_ratio=comparison['pipeline_ratio'] if comparison else None,
            reference_energy_review_flag=comparison['energy_review_flag'] if comparison else None,
            reference_timing_review_flag=comparison['timing_review_flag'] if comparison else None))
    return means

def review_status(conditions):
    exp.require(len(conditions)==9,'All nine conditions required')
    flags=[{k:c[k] for k in ['model','batch_size','energy_cv_review_flag','reference_energy_review_flag','reference_timing_review_flag']} for c in conditions if c['energy_cv_review_flag'] or c['reference_energy_review_flag'] or c['reference_timing_review_flag']]
    ratios=[c['reference_energy_ratio'] for c in conditions if c['has_exact_length_reference']]
    exp.require(len(ratios)==3,'Three exact-length references required')
    median=st.median(ratios)
    if not 2/3<=median<=1.5:flags.append(dict(reason='Large same-length reference-cohort source shift',median_energy_ratio=median))
    return dict(status='review_required' if flags else 'reviewed_controls_only',review_flags=flags,
        same_length_reference_energy_ratio_median=median,main_accepted=False,physical_validation=False,
        interpretation='Descriptive long-window controls only. Six cells have no same-length reference. No formal equivalence, sensor calibration, historical300-image bridge waiver or new-model execution follows.')

def audit():
    original=exp.load('window12000_frozen_raw_audit',exp.SOURCE_DIR/'audit.py')
    # Same raw-audit code object; change only versioned namespace/output and
    # condition summaries. All original raw/query/numerical guards remain.
    raw=exp.bind(original.audit,exp=exp,OUT=OUT,summarize=summarize)()
    a=exp.read(OUT/'audit.json');result=dict(version=exp.VERSION,completed_runs=27,conditions=9,**review_status(a['conditions']))
    exp.save(OUT/'qualification-review.json',result)
    lines=['# 12000-image small-batch qualification review','',f"Status: {result['status']}. All27 controls passed the unchanged raw/runtime/counter/query audit; review flags are separate descriptive checks.",'','| Model | Batch | Energy CV % | Same-length energy ratio | Review flag |','| --- | --- | --- | --- | --- |']
    for c in a['conditions']:
        ratio=f"{c['reference_energy_ratio']:.6f}" if c['has_exact_length_reference'] else 'No same-length reference'
        flag=bool(c['energy_cv_review_flag'] or c['reference_energy_review_flag'] or c['reference_timing_review_flag'])
        lines.append(f"| {c['model']} | {c['batch_size']} | {c['energy_cv_percent']:.2f} | {ratio} | {flag} |")
    lines+=['',result['interpretation'],'','Energy CV>10% is a preregistered practical repeatability review criterion. Only three previously observed exact-length cells receive the unchanged historical mean/scatter comparison. All nine cells/all repeats stay; no exclusions, retries, scaling, fitting or automatic main approval. The12000-image protocol remains separate from300-image SHORT and batch8/16/32/64 G LONG.']
    (OUT/'QUALIFICATION.md').write_text('\n'.join(lines)+'\n')
    files={str(p.relative_to(exp.ROOT)):exp.sha(p) for p in OUT.iterdir() if p.is_file()}
    exp.save(OUT/'qualification-seal.json',dict(version=exp.VERSION,files=files))
    return {**result,'raw_audit_status':raw['status'],'report':str(OUT/'QUALIFICATION.md')}
