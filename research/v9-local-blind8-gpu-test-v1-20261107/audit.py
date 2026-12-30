"""Saved GPU raw/query audits;comparison interpretation deferred until all tests."""
from datetime import datetime
from pathlib import Path
import importlib.util,math,statistics as st
spec=importlib.util.spec_from_file_location('gpu_independent_audit_controller',Path(__file__).with_name('campaign.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint,account_gpu_energy
from energy_benchmark.measurement.nvidia_interval import QUERIES
require=c.require
_HELPERS=None

def helpers():
    global _HELPERS
    if _HELPERS is None:
        # Retain original review math while restoring its historical import alias.
        import sys
        previous=sys.modules.get('isolation')
        legacy=c.load('gpu_independent_saved_isolation',c.ROOT/'research/gpu-g-short-twenty-v1-20261106/isolation.py')
        sys.modules['isolation']=legacy
        try:_HELPERS=c.load('gpu_independent_saved_query_math',c.ROOT/'research/gpu-query-isolation-v1-20261105/review_results.py')
        finally:
            if previous is None:sys.modules.pop('isolation',None)
            else:sys.modules['isolation']=previous
    return _HELPERS

def check_g(o,obs,inst,calls,helpers,images):
    lo,hi=o['pipeline_anchors_ns'];e=o['energy'];rows=obs['rows']
    require(obs['protocol']=='nvml-g-collector-v1' and obs['arm']=='G' and obs['completed'] and obs['failure'] is None and obs['interval_energy_queries'] is False and obs['period_requested_s']==.1 and obs['post_pipeline_tail_s']==1.2 and obs['query_order']==[q[0] for q in QUERIES],'G query mask/lifecycle changed')
    require(inst['energy_error'] is None and inst['pipeline_anchors_ns']==[lo,hi] and inst['start']==e['start'] and inst['end']==e['end'],'Instrument boundaries differ')
    require(len(inst['endpoint_call_envelopes_ns'])==2 and len(inst['temperature_boundaries'])==3,'Expected two endpoints/three temperatures')
    reconstructed=account_gpu_energy(GpuCounterEndpoint(**e['start']),GpuCounterEndpoint(**e['end']),lo,hi,images)
    require(reconstructed==e and type(e.get('energy_j')) in (int,float) and math.isfinite(e['energy_j']) and e['energy_j']>0,'Raw NVML counter/window arithmetic differs')
    require(sum(c['api']=='nvmlDeviceGetTotalEnergyConsumption' for c in calls)==2,'Extra energy query')
    endpoints=[c for c in calls if c['role']=='main_endpoint']
    require([c['raw_value'] for c in endpoints]==[e['start']['energy_mj'],e['end']['energy_mj']],'Endpoint API values differ')
    api=helpers.audit_calls(calls,rows,'G',lo,hi)
    require(all(list(row['fields'])==[q[0] for q in QUERIES] for row in rows),'Interval field order differs')
    expected=[(row['fields'][q[0]],q) for row in rows for q in QUERIES];interval=[c for c in calls if c['role']=='interval_observer']
    for c,(f,q) in zip(interval,expected,strict=True):
        require(c['raw_value']==f['value'] and c['scalar_arguments']==list(q[3]) and f['before_ns']<=c['before_ns']<=c['after_ns']<=f['after_ns'],'G API value/selector/envelope differs')
    return api,helpers.power_integral(rows,lo,hi)

def aggregate(runs,ds):
    ref=c.PROTOCOLS[ds];require(len(runs)==ref['jobs'] and len({r['run_id'] for r in runs})==ref['jobs'],'Complete unique genuine process runs required')
    require({(r['model'],r['batch_size']) for r in runs}=={(m,b) for m in c.HOLD for b in ref['batch_sizes']},'Exact eight-HOLD grid required')
    cells=[]
    for model in c.HOLD:
        for batch in ref['batch_sizes']:
            rr=sorted([r for r in runs if (r['model'],r['batch_size'])==(model,batch)],key=lambda r:r['repeat_index'])
            require(len(rr)==3 and [r['repeat_index'] for r in rr]==[1,2,3] and all(r['processed_images']==ref['measured_images'] for r in rr),'Three same-work genuine repeats required')
            values=[r['energy_j_per_image'] for r in rr];times=[r['pipeline_ms_per_image'] for r in rr]
            require(all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in values+times),'No invalid labels/exclusions/imputation')
            cv=100*st.stdev(values)/st.mean(values)
            cells.append(dict(model=model,batch_size=batch,processed_images_per_run=ref['measured_images'],repeats=3,run_ids=[r['run_id'] for r in rr],
                energy_values_j_per_image=values,mean_j_per_image=st.mean(values),sample_sd_j_per_image=st.stdev(values),energy_cv_percent=cv,energy_cv_review_flag=cv>10,
                pipeline_values_ms_per_image=times,mean_pipeline_ms_per_image=st.mean(times),pipeline_cv_percent=100*st.stdev(times)/st.mean(times)))
    return cells

def audit(ds):
    p=c.check(ds);ref=c.PROTOCOLS[ds];out=c.OUT/ds;require(not out.exists(),'Preserve existing GPU raw audit;no replacement')
    folder=c.RESULTS/ds;summary=c.read(folder/'summary.json');cp=c.REG/'claims'/f'{ds}-test.json';claim=c.read(cp);binding=c.read(c.PREP/'bindings'/f'{ds}.json')
    require(summary['version']==c.VERSION and summary['dataset']==ds and summary['stage']=='test' and summary['status']=='completed','Complete correct GPU test stage required')
    require([summary[k] for k in ('completed_count','failed_count','not_attempted_count')]==[ref['jobs'],0,0] and len(summary['attempts'])==len(p['schedule'])==ref['jobs'],'Full registered GPU grid required')
    require(claim['version']==c.VERSION and claim['dataset']==ds and claim['stage']=='test' and claim['applications_closed'] is True and claim['readiness_policy']==p['readiness_policy'] and claim['readiness_performed'] is False and claim['parent_energy_reads']==0,'Owner/readiness/source policy differs')
    require(summary['claim_sha256']==c.sha(cp) and claim['plan_sha256']==c.sha(c.REG/'plans'/f'{ds}.json') and claim['registration_seal_sha256']==c.sha(c.REG/'seal.json') and claim['forecast_lock_sha256']==p['forecast_lock_sha256'] and claim['binding_sha256']==p['binding_sha256'],'Claim/forecast/source linkage differs')
    if ds=='g_short':require(claim['prior_long_summary_sha256']==c.prior_long_complete(),'Prior complete LONG changed')
    numeric=c.load('gpu_independent_numeric_helpers',c.ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py')
    frozen=c.load('gpu_independent_result_validator',c.BASE/'runtime.py');identity={r['model']:r for r in c.read(c.original.DATA/'model-identities.json')['models']}
    ib=c.read(c.ROOT/p['runtime']['binding']);runs=[];api_records=[];continuity=[];previous=None;ids=set();claimed=datetime.fromisoformat(claim['claimed_at_utc']);temperatures=[];missing=0
    for stored,e in zip(summary['attempts'],p['schedule'],strict=True):
        directory=folder/f"attempt_{e['sequence_index']:03d}";o=c.read(directory/'outcome.json')
        require(stored['status']=='completed' and all(stored[k]==v for k,v in e.items()) and stored['outcome']==o and o['status']=='completed' and o['entry']==e,'Ordered summary/outcome differs')
        require(c.read(directory/'job.json')==dict(dataset=ds,stage='test',entry=e,claim_sha256=c.sha(cp)),'Wrong worker job')
        require(c.read(directory/'worker-claim.json')==dict(entry=e,claim_sha256=c.sha(cp),registration_seal_sha256=c.sha(c.REG/'seal.json')),'Wrong worker claim')
        require(c.read(directory/'environment.json')==dict(outside_measured_interval=True,environment=binding['environment'],binding_sha256=p['binding_sha256']),'Worker environment differs')
        jp,csvp=[Path(o[k]).resolve() for k in ('inference_json','inference_csv')];require(jp.parent==directory and csvp==jp.with_suffix('.csv'),'Raw files outside exclusive attempt')
        raw=c.read(jp);frozen.validate_result(p,e,raw);m=raw['runtime_metadata'];stats=raw['statistics'];bs=e['batch_size'];images=ref['measured_images']
        require(raw['run_id'] not in ids and datetime.fromisoformat(raw['started_at_utc'])>=claimed,'Duplicate/preclaim inference');ids.add(raw['run_id'])
        require(stats==o['statistics'] and m['config']==dict(batch_size=bs,warmup=e['warmup'],iterations=e['iterations'],threads=4,device='cuda',environment_label=c.VERSION+'-'+ds),'Full runtime config differs')
        require(m['parameter_count']==identity[e['model']]['parameter_count'] and m['input_shape_requested']==[bs,3,224,224],'Model size/input differs')
        for package,key in [('torch','torch_version'),('torchvision','torchvision_version'),('Pillow','pillow_version')]:require(m[key]==binding['environment']['packages'][package],'Package drift')
        for key in ('kernel','architecture','cpu_model'):require(m['system'][key]==binding['environment'][key],'Host drift')
        require(o['gpu_identity']==binding['environment']['gpu_identity'],'GPU UUID/driver differs')
        require(raw['dataset']['manifest_sha256']==c.sha(c.ROOT/p['runtime']['manifest']) and raw['dataset']['assignment_sha256']==ib['assignment_sha256'] and raw['dataset']['split_sha256']==ib['split_sha256'] and raw['dataset']['test_images']==4050,'Dataset identity differs')
        require(raw['preprocessing']==dict(resize=[224,224],interpolation='bilinear',antialias=True,crop=None,mean=[.485,.456,.406],std=[.229,.224,.225],input='PIL RGB -> float32 CHW / 255'),'Preprocessing differs')
        require([b['iteration'] for b in raw['batches']]==list(range(1,e['iterations']+1)) and [b['test_start_position'] for b in raw['batches']]==[(i*bs)%ref['panel_images'] for i in range(e['iterations'])],'Batch order/positions differ')
        numeric.check_statistics(raw,o['pipeline_anchors_ns']);numeric.check_csv(raw,csvp)
        obs=c.read(directory/'observer.json');inst=c.read(directory/'instrument-boundaries.json');logger=c.read(directory/'api-calls.json')
        require(logger['same_NVML_session_and_device_handle'] is True and logger['serialization_lock'] is False and logger['new_NVML_queries'] is False,'Original shared NVML session/handle/logger changed')
        api,power=check_g(o,obs,inst,logger['calls'],helpers(),images)
        require(len(raw['telemetry'])==3 and o['collector_protocol']=='nvml-g-collector-v1' and o['peak_allocated_bytes'] is None and o['peak_reserved_bytes'] is None,'Wrong temperature/memory probe scope')
        for t in inst['temperature_boundaries']:
            v=t['gpu_temperature_c']
            if v is None:missing+=1
            else:require(type(v) in (int,float) and math.isfinite(v) and 0<=v<=200,'Invalid descriptive temperature');temperatures.append(v)
        energy=o['energy'];lo,hi=o['pipeline_anchors_ns']
        if previous is not None:continuity.append(dict(previous_sequence_index=e['sequence_index']-1,next_sequence_index=e['sequence_index'],endpoint_counter_decrease=energy['start']['energy_mj']<previous['energy_mj'],serial_monotonic_windows=previous['read_after_ns']<energy['start']['read_before_ns']))
        previous=energy['end'];ratio=energy['energy_j']/power['energy_j'] if power.get('energy_j') else None
        runs.append(dict(sequence_index=e['sequence_index'],model=e['model'],batch_size=bs,repeat_index=e['repeat_index'],run_id=raw['run_id'],checkpoint_sha256=e['checkpoint_sha256'],
            processed_images=images,energy_j_per_image=energy['energy_j']/images,pipeline_ms_per_image=stats['wall_clock_measured_duration_s']*1000/images,
            inference_json=str(jp.relative_to(c.ROOT)),energy_file=str((directory/'outcome.json').relative_to(c.ROOT)),nominal_power_integral_j=power.get('energy_j'),nominal_power_integral_reason=power.get('reason'),counter_to_nominal_power_integral_ratio=ratio))
        api_records.append(dict(sequence_index=e['sequence_index'],api=api,power_integral=power))
    cells=aggregate(runs,ds);result=dict(version=c.VERSION,dataset=ds,status='verified_independent_eight_gpu_raw',completed_runs=len(runs),conditions=len(cells),architectures=8,
        readiness_policy=p['readiness_policy'],readiness_performed=False,forecast_lock_sha256=p['forecast_lock_sha256'],model_fits=0,physical_validation=False,
        original_short_bridge_status='review_required',inter_run_continuity=continuity,inter_run_counter_decreases=sum(r['endpoint_counter_decrease'] for r in continuity),
        nonserial_monotonic_windows=sum(not r['serial_monotonic_windows'] for r in continuity),temperature_boundary_range_c=[min(temperatures),max(temperatures)] if temperatures else None,
        missing_temperature_boundaries=missing,energy_cv_review_flags=[dict(model=r['model'],batch_size=r['batch_size'],energy_cv_percent=r['energy_cv_percent']) for r in cells if r['energy_cv_review_flag']],
        interpretation_deferred_until_all_three_tests=True,qualification='Independent cost targets;prior static/forecast/development exposure and family overlap retained. NVML source and nominal integrals uncalibrated;no correction,exclusion or inferred cause. Original SHORT bridge not waived.')
    out.mkdir(parents=True);c.save(out/'audit.json',dict(result,runs=runs,condition_means=cells,api_audits=api_records))
    (out/'REPORT.md').write_text(f"# {ds} independent-eight raw acquisition audit\n\nAll{len(runs)} genuine runs form{len(cells)} three-repeat means. Exact work/raw/statistics/CSV/G-query/endpoint/source accounting passed. Runtime readiness omitted by owner. No fitting or forecast change. Primary/comparison scoring and combined interpretation deferred until Intel,LONG,SHORT acquisitions are all available. All repeat values/CV/source discrepancies remain in audit.json. Original SHORT300 bridge remains review_required;no physical calibration or correction.\n")
    hashes={str(path.relative_to(c.ROOT)):c.sha(path) for directory in (folder,out) for path in directory.rglob('*') if path.is_file()}
    hashes.update({str(path.relative_to(c.ROOT)):c.sha(path) for path in (cp,c.REG/'plans'/f'{ds}.json',c.REG/'seal.json',c.FREG/'forecast-lock.json',c.FOUT/'predictions.json')})
    c.check();c.verify_files(hashes);c.save(out/'seal.json',dict(version=c.VERSION,dataset=ds,files=hashes))
    return dict(status=result['status'],dataset=ds,completed_runs=len(runs),conditions=len(cells),model_fits=0,interpretation_deferred=True,report=str(out/'REPORT.md'))

