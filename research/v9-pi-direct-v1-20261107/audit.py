"""Portable saved PowerJoular replay;never samples a sensor or fits a CNN."""
from pathlib import Path
from datetime import datetime
import json,math,statistics as st,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import support as s
from energy_benchmark.measurement.estimation import EstimationPolicy
from energy_benchmark.measurement.powerjoular_adapter import adapt_estimate,TimingQualification

def replay(folder):
    folder=Path(folder);summary=s.read(folder/'summary.json');plan=s.read(folder/'plan.json');observer=s.read(folder/'observer.json');window=s.read(folder/'window.json')
    s.require(summary['status']=='completed' and summary['source_kind']=='model_estimate' and summary['local_physical_validation'] is False,'Completed conditional Pi estimate required')
    config=summary['config'];admission=summary['cooldown_admission']['record']
    s.require(admission['cooldown_threshold_c']==58 and admission['cooldown_threshold_met'] is True and admission['timed_out'] is False,'Preserve <=58C Pi thermal admission')
    s.require(summary['thermal_boundaries']['post_settling_wait']['threshold_met'] is True,'Post-settling admission failed')
    source=dict(run_id=summary['run_id'],status='completed',version=plan['lock']['version'],binary_sha256=plan['lock']['binary_sha256'],
        raw_csv_sha256=observer['raw_files']['raw.csv']['sha256'],model_id=plan['lock']['model_id'],timezone='UTC')
    estimate=adapt_estimate(folder/'observer/raw.csv',run=window,observer=source,
        policy=EstimationPolicy(config['max_sample_gap_s'],config['allow_approximate_alignment'],config['timing_mode']),
        timing=TimingQualification(None,None),max_clock_disagreement_s=config['max_clock_disagreement_s'])
    # Old receiver paths remain unchanged in raw JSON;locate the exact saved basename.
    recorded=folder/Path(summary['files']['estimate_json']).name
    s.require(estimate==s.read(recorded) and estimate['metrics']==summary['metrics'] and estimate['status']=='estimated_under_assumptions','Raw PowerJoular replay mismatch')
    return summary,estimate,recorded,window

def aggregate(runs,stage):
    models=s.DEV if stage=='main' else s.HOLD;expected=len(models)*9
    s.require(len(runs)==len({r['run_id'] for r in runs})==expected,'Full genuine Pi process-repeat grid required')
    cells=[]
    for model in models:
        for batch in (1,2,4):
            rr=sorted([r for r in runs if (r['model'],r['batch_size'])==(model,batch)],key=lambda r:r['repeat_index'])
            s.require(len(rr)==3 and [r['repeat_index'] for r in rr]==[1,2,3],'Three genuine repeated conditions required')
            values=[r['energy_j_per_image'] for r in rr];times=[r['pipeline_ms_per_image'] for r in rr]
            s.require(all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in values+times),'Positive finite source labels required')
            cells.append(dict(model=model,batch_size=batch,run_ids=[r['run_id'] for r in rr],mean_j_per_image=st.mean(values),energy_values_j_per_image=values,
                sample_sd_j_per_image=st.stdev(values),energy_cv_percent=100*st.stdev(values)/st.mean(values),mean_pipeline_ms_per_image=st.mean(times)))
    return cells

def audit(stage):
    c=s.load('pi_v9_saved_audit_campaign',s.HERE/'campaign.py');p=c.check(stage);out=s.OUT/stage;s.require(not out.exists(),'Preserve existing Pi audit')
    folder=s.RESULTS/stage;summary=s.read(folder/'summary.json');cp=s.REG/'claims'/f'{stage}.json';claim=s.read(cp);names=s.DEV if stage=='main' else s.HOLD
    s.require(summary['version']==s.VERSION and summary['dataset']=='pi' and summary['stage']==stage and summary['status']=='completed' and
        [summary[k] for k in ('completed_count','failed_count','not_attempted_count')]==[len(names)*9,0,0] and len(summary['attempts'])==len(p['schedule']),'Complete registered Pi stage required')
    s.require(summary['claim_sha256']==s.sha(cp) and claim['plan_sha256']==s.sha(s.ASSETS/'plans'/f'{stage}.json') and claim['registration_seal_sha256']==s.sha(s.REG/'seal.json') and
        claim['asset_seal_sha256']==s.sha(s.ASSETS/'seal.json') and claim['target_sha256']==s.sha(s.REG/'target.json') and claim['applications_closed'] is True and claim['readiness_performed'] is False,'Pi claim/seal/owner linkage differs')
    forecast=s.read(s.MOUT/'forecast-lock.json') if stage=='test' else None
    if stage=='test':s.require(claim['forecast_lock_sha256']==c.forecast_check(),'Changed pre-test forecasts')
    numeric=s.load('pi_v9_saved_statistics_csv',s.ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py');validator=s.load('pi_v9_original_result_validator',s.BASE/'runtime.py')
    target=s.read(s.REG/'target.json')['environment'];runs=[];used=set()
    for stored,e in zip(summary['attempts'],p['schedule'],strict=True):
        d=folder/f"attempt_{e['sequence_index']:03d}";o=s.read(d/'outcome.json')
        s.require(stored['status']=='completed' and all(stored[k]==v for k,v in e.items()) and stored['outcome']==o and o['entry']==e and o['status']=='completed','Ordered outcome differs')
        s.require(s.read(d/'job.json')==dict(dataset='pi',stage=stage,entry=e,claim_sha256=s.sha(cp)),'Job claim mismatch')
        s.require(s.read(d/'worker-claim.json')==dict(entry=e,claim_sha256=s.sha(cp),registration_seal_sha256=s.sha(s.REG/'seal.json')),'Worker claim mismatch')
        s.require(s.read(d/'environment.json')==dict(outside_measured_interval=True,environment=target,target_sha256=s.sha(s.REG/'target.json')),'Worker environment drift')
        nested=Path(o['energy_summary']).resolve();jp=Path(o['inference_json']).resolve();s.require(nested.is_relative_to(d) and jp.parent==nested.parent,'Nested energy result escaped attempt')
        energy,estimate,estimatepath,window=replay(nested.parent);raw=s.read(jp);validator.validate_result(p,e,raw);m=raw['runtime_metadata']
        s.require(raw['run_id']==o['run_id']==energy['run_id'] and raw['run_id'] not in used,'Duplicate raw identity');used.add(raw['run_id'])
        s.require(datetime.fromisoformat(raw['started_at_utc'])>=datetime.fromisoformat(claim['claimed_at_utc']),'Preclaim Pi inference')
        if forecast:s.require(datetime.fromisoformat(raw['started_at_utc'])>=datetime.fromisoformat(forecast['at_utc']),'Pi test inference predates forecast lock')
        s.require(m['config']==dict(batch_size=e['batch_size'],warmup=e['warmup'],iterations=e['iterations'],threads=4,device='cpu',environment_label=s.VERSION+'-pi'),'Raw work/FP32 config differs')
        numeric.check_statistics(raw,[window['window_start_ns'],window['window_end_ns']]);numeric.check_csv(raw,Path(o['inference_csv']))
        s.require(raw['statistics']==o['statistics'] and estimate['window']['measured_images']==300,'Raw statistics/denominator differs')
        s.require(raw['dataset']['manifest_sha256']==s.sha(s.ROOT/p['runtime']['manifest']),'Manifest drift')
        for key,value in p['workload'].items():
            if key in energy['config']:s.require(energy['config'][key]==value,'Saved Pi protocol differs:'+key)
        if e['sequence_index']!=1:s.require(energy['cooldown_admission']['record']['cooldown_duration_actual_s']>=10,'Original minimum cooldown violated')
        for role,h in energy['file_hashes'].items():
            path=Path(energy['files'][role]).resolve();s.require(path.is_relative_to(d) and s.sha(path)==h,'Nested output hash mismatch')
        runs.append(dict(model=e['model'],batch_size=e['batch_size'],repeat_index=e['repeat_index'],run_id=raw['run_id'],checkpoint_sha256=e['checkpoint_sha256'],processed_images=300,
            energy_j_per_image=estimate['metrics']['estimated_total_energy_j']/300,pipeline_ms_per_image=raw['statistics']['wall_clock_measured_duration_s']*1000/300,
            inference_file=str(jp.relative_to(s.ROOT)),energy_file=str(estimatepath.relative_to(s.ROOT)),source_kind='conditional_software_estimate'))
    cells=aggregate(runs,stage);result=dict(version=s.VERSION,stage=stage,status='verified_pi_conditional_estimate_stage',completed_runs=len(runs),conditions=len(cells),
        runs=runs,condition_means=cells,physical_validation=False,readiness_performed=False,prior_local_architecture_costs_exposed=True)
    out.mkdir(parents=True);s.save(out/'audit.json',result)
    if stage=='test':
        frozen={(r['model'],r['batch_size']):r for r in s.read(s.MOUT/'forecasts.json')};joined=[];scores=[]
        for cell in cells:
            f=frozen[cell['model'],cell['batch_size']]
            for method,value in f['comparison_predictions'].items():joined.append(dict(model=cell['model'],batch_size=cell['batch_size'],method=method,actual=cell['mean_j_per_image'],predicted=value))
        for method in sorted({r['method'] for r in joined}):
            rr=[r for r in joined if r['method']==method];mu=st.mean(r['actual'] for r in rr);sst=math.fsum((r['actual']-mu)**2 for r in rr);errors=[r['predicted']-r['actual'] for r in rr]
            scores.append(dict(method=method,n=len(rr),complete_coverage=len(rr)==24,mae=st.mean(abs(x) for x in errors),rmse=math.sqrt(st.mean(x*x for x in errors)),mape_percent=st.mean(100*abs(r['predicted']-r['actual'])/r['actual'] for r in rr),r2=1-math.fsum(x*x for x in errors)/sst if sst and len(rr)==24 else None,r2_sst=sst))
        s.save(out/'predictions-vs-actuals.json',joined);s.save(out/'metrics.json',scores)
    files={str(path.relative_to(s.ROOT)):s.sha(path) for directory in (folder,out) for path in directory.rglob('*') if path.is_file()}
    files.update({str(path.relative_to(s.ROOT)):s.sha(path) for path in (cp,s.REG/'seal.json',s.ASSETS/'seal.json')});s.verify(files);s.save(out/'seal.json',dict(version=s.VERSION,files=files))
    return dict(status=result['status'],stage=stage,completed_runs=len(runs),conditions=len(cells),physical_validation=False,audit=str(out/'audit.json'))
