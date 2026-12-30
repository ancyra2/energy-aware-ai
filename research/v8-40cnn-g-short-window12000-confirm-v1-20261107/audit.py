"""New block plus all retained prior records,never a replacement acceptance."""
from pathlib import Path
import math,statistics as st,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import experiment as exp
OUT=exp.ROOT/'artifacts/analysis'/exp.VERSION

def combined_summary(rows,counts):
    require=exp.require
    require(len(rows)==sum(counts.values()) and {(r['model'],r['batch_size']) for r in rows}==set(exp.CELLS),'Complete retained grid required')
    require(len({r['record_id'] for r in rows})==len(rows),'Duplicate retained record')
    out=[]
    for model,batch in exp.CELLS:
        rs=[r for r in rows if (r['model'],r['batch_size'])==(model,batch)]
        require(len(rs)==counts[model,batch] and all(r['measured_images']==12000 for r in rs),'Wrong retained count/denominator')
        require(all(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>0 for r in rs for k in ['j_per_image','pipeline_s']),'Invalid retained label')
        vals=[r['j_per_image'] for r in rs];times=[r['pipeline_s'] for r in rs];cv=100*st.stdev(vals)/st.mean(vals)
        out.append(dict(model=model,batch_size=batch,repeats=len(rs),mean_j_per_image=st.mean(vals),sample_sd_j_per_image=st.stdev(vals),energy_cv_percent=cv,
            mean_pipeline_s=st.mean(times),pipeline_cv_percent=100*st.stdev(times)/st.mean(times),energy_cv_review_flag=cv>10,
            retained_records=[r['record_id'] for r in rs],retained_energy_values=vals))
    return out

def decision(new_conditions,balanced):
    require=exp.require;require(len(new_conditions)==len(balanced)==9,'Full nine-cell summaries required')
    flags=[]
    for r in new_conditions:
        if r['energy_cv_review_flag'] or r['reference_energy_review_flag'] or r['reference_timing_review_flag']:
            flags.append(dict(scope='confirmation_block',model=r['model'],batch_size=r['batch_size'],energy_cv=r['energy_cv_review_flag'],mean_energy=r['reference_energy_review_flag'],mean_time=r['reference_timing_review_flag']))
    for r in balanced:
        if r['energy_cv_review_flag']:flags.append(dict(scope='balanced_all_six_repeats',model=r['model'],batch_size=r['batch_size'],energy_cv_percent=r['energy_cv_percent']))
    ratio=st.median(r['reference_energy_ratio'] for r in new_conditions)
    if not 2/3<=ratio<=1.5:flags.append(dict(scope='confirmation_cohort',median_energy_ratio=ratio))
    return dict(status='review_required' if flags else 'reviewed_confirmation_and_retained_repeats_only',review_flags=flags,
        confirmation_over_first_block_median_energy_ratio=ratio,prior_qualification_status_preserved='review_required',main_accepted=False,physical_validation=False,
        interpretation='One explicitly requested confirmation,not retry-until-pass. New-only and all six balanced repeats are both reported;prior failure and all63 available same-length observations remain. No automatic main receipt,source correction or new-model acquisition.')

def audit():
    prior=exp.load('confirmation_frozen_summary',exp.PARENT_DIR/'audit.py')
    summarize=exp.bind(prior.summarize,exp=exp)
    original=exp.load('confirmation_frozen_raw_audit',exp.SOURCE_DIR/'audit.py')
    raw=exp.bind(original.audit,exp=exp,OUT=OUT,summarize=summarize)()
    old=exp.read(exp.OLD/'audit.json');new=exp.read(OUT/'audit.json');duration=exp.read(exp.DURATION/'audit.json');seen=set()
    def tagged(rows,cohort):
        result=[]
        for row in rows:
            r=dict(row);folder=exp.ROOT/r['folder'];o=exp.read(folder/'outcome.json');inference=exp.read(Path(o['inference_json']));rid=inference['run_id']
            exp.require(rid not in seen,'Repeated inference across retained cohorts');seen.add(rid)
            result.append({**r,'cohort':cohort,'record_id':rid})
        return result
    first=tagged(old['runs'],'first_qualification');confirmation=tagged(new['runs'],'requested_confirmation')
    balanced=combined_summary(first+confirmation,{cell:6 for cell in exp.CELLS})
    earlier=tagged([r for r in duration['runs'] if r['measured_images']==12000],'original_duration_12000_only')
    counts={cell:6+sum((r['model'],r['batch_size'])==cell for r in earlier) for cell in exp.CELLS}
    all_available=combined_summary(first+confirmation+earlier,counts)
    result=dict(version=exp.VERSION,completed_runs=27,new_conditions=new['conditions'],balanced_six_repeat_conditions=balanced,
        all_available_same_length_conditions=all_available,retained_records=first+confirmation+earlier,**decision(new['conditions'],balanced))
    exp.save(OUT/'confirmation-review.json',result)
    lines=['# Requested GPU small-batch confirmation — retained evidence review','',f"Status:{result['status']}. All27 new jobs pass the unchanged raw/runtime/counter/G query audit. Original qualification remainsreview_required and all previous evidence is retained.",'','| Model | Batch | First-block CV % | Confirmation CV % | All six CV % | All available same-length CV % (n) |','| --- | --- | --- | --- | --- | --- |']
    for a,n,b,d in zip(old['conditions'],new['conditions'],balanced,all_available,strict=True):
        exp.require((a['model'],a['batch_size'])==(n['model'],n['batch_size'])==(b['model'],b['batch_size'])==(d['model'],d['batch_size']),'Condition order differs')
        lines.append(f"| {a['model']} | {a['batch_size']} | {a['energy_cv_percent']:.3f} | {n['energy_cv_percent']:.3f} | {b['energy_cv_percent']:.3f} | {d['energy_cv_percent']:.3f} ({d['repeats']}) |")
    lines+=['',result['interpretation'],'','The balanced54 observations represent two acquisition blocks,not54 independent architectures or guaranteed identical thermal/session states. The supplementary63-record view also includes all nine original duration-study12000-image controls,with unequal counts across cells;it has no new acceptance gate. No300/3000-image record is pooled. Source/nominal-integral disagreement and physical calibration limits remain. No result replaces the original300-image benchmark or automatically enables a32-DEV SHORT dataset.']
    (OUT/'CONFIRMATION.md').write_text('\n'.join(lines)+'\n')
    files={str(p.relative_to(exp.ROOT)):exp.sha(p) for p in OUT.iterdir() if p.is_file()};exp.save(OUT/'confirmation-seal.json',dict(version=exp.VERSION,files=files))
    return dict(status=result['status'],completed_runs=27,balanced_retained_observations=54,all_available_same_length_observations=63,review_flags=result['review_flags'],main_accepted=False,report=str(OUT/'CONFIRMATION.md'))
