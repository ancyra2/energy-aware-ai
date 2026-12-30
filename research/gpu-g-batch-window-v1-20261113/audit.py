"""Saved-record-only factorial audit and fixed descriptive contrasts; no fitting."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import math,statistics as st,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from factorial_support import *

def aggregate(runs):
    require(len({r['run_id'] for r in runs})==len(runs),'Duplicate genuine run IDs')
    cells=[]
    for model in MODELS:
        for b,n in CELLS:
            rr=sorted([r for r in runs if (r['model'],r['batch_size'],r['processed_images'])==(model,b,n)],key=lambda r:r['repeat_index'])
            if not rr:continue
            require(len({r['repeat_index'] for r in rr})==len(rr) and all(r['repeat_index'] in (1,2,3) for r in rr),'Invalid/duplicate repeats')
            e=[r['energy_j_per_image'] for r in rr];t=[r['pipeline_ms_per_image'] for r in rr]
            require(all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in e+t),'Invalid labels; no filtering/imputation')
            energy_cv=100*st.stdev(e)/st.mean(e) if len(e)>1 else None
            cells.append(dict(model=model,batch_size=b,processed_images=n,repeats=len(rr),complete=len(rr)==3,
                run_ids=[r['run_id'] for r in rr],repeat_indices=[r['repeat_index'] for r in rr],energy_values_j_per_image=e,
                mean_energy_j_per_image=st.mean(e),energy_sample_sd=st.stdev(e) if len(e)>1 else None,
                energy_cv_percent=energy_cv,energy_cv_review_flag=energy_cv>10 if energy_cv is not None else None,
                pipeline_values_ms_per_image=t,mean_pipeline_ms_per_image=st.mean(t),
                pipeline_cv_percent=100*st.stdev(t)/st.mean(t) if len(t)>1 else None,
                median_counter_integral_ratio=st.median([r['counter_integral_ratio'] for r in rr if r['counter_integral_ratio'] is not None]) if any(r['counter_integral_ratio'] is not None for r in rr) else None))
    return cells

def contrasts(runs,cells):
    lookup={(r['model'],r['batch_size'],r['processed_images'],r['repeat_index']):r for r in runs}
    means={(r['model'],r['batch_size'],r['processed_images']):r for r in cells if r['complete']}
    result=[]
    for model in MODELS:
        pairs=[('length',b,384,b,12288) for b in (4,32)]+[('batch',4,n,32,n) for n in (384,12288)]
        for kind,ba,na,bb,nb in pairs:
            a=means.get((model,ba,na));b=means.get((model,bb,nb))
            if a is None or b is None:continue
            result.append(dict(model=model,changed_factor=kind,reference=dict(batch_size=ba,images=na),comparison=dict(batch_size=bb,images=nb),
                energy_per_image_ratio=b['mean_energy_j_per_image']/a['mean_energy_j_per_image'],
                pipeline_per_image_ratio=b['mean_pipeline_ms_per_image']/a['mean_pipeline_ms_per_image'],
                paired_repeat_energy_ratios=[lookup[model,bb,nb,k]['energy_j_per_image']/lookup[model,ba,na,k]['energy_j_per_image'] for k in (1,2,3)],
                paired_repeat_pipeline_ratios=[lookup[model,bb,nb,k]['pipeline_ms_per_image']/lookup[model,ba,na,k]['pipeline_ms_per_image'] for k in (1,2,3)],
                note='Same repeat block, distinct fresh processes; descriptive, not randomized causal identification or calibrated physical accuracy'))
    return result

def audit():
    c=load('factorial_controller_for_offline_audit',HERE/'campaign.py');p=c.check();require(not OUT.exists(),'Audit already exists; preserve it')
    summary=read(RESULTS/'summary.json');claim=read(c.CLAIM);binding=read(REG/'bindings'/f'{DATASET}.json')
    require(summary['version']==VERSION and summary['dataset']==DATASET and summary['stage']=='factorial' and summary['status'] in ('completed','aborted'),'Wrong/unfinished campaign')
    require(summary['claim_sha256']==sha(c.CLAIM) and len(summary['attempts'])==48,'Summary claim/count differs')
    expected_statuses=['completed']*summary['completed_count']+['aborted']*summary['failed_count']+['not_attempted']*summary['not_attempted_count']
    require([r['status'] for r in summary['attempts']]==expected_statuses,'Violates serial first-failure stop')
    original=load('factorial_saved_G_audit_helpers',ROOT/'research/v9-local-blind8-gpu-test-v1-20261107/audit.py')
    numeric=load('factorial_saved_statistics_helpers',ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py')
    runtime=frozen_runtime();runs=[];api_records=[];continuity=[];previous=None;failures=[];not_attempted=0
    for stored,e in zip(summary['attempts'],p['schedule'],strict=True):
        require(all(stored[k]==v for k,v in e.items()),'Schedule order/identity changed')
        if stored['status']=='not_attempted':not_attempted+=1;continue
        directory=RESULTS/f"attempt_{e['sequence_index']:03d}";c.validate_worker(directory/'job.json',p)
        if stored['status']=='aborted':
            failures.append(dict(entry=e,reason=stored['reason'],raw_partial_files=[str(f.relative_to(ROOT)) for f in directory.rglob('*') if f.is_file()]));continue
        require(stored['status']=='completed','Unknown attempt status');o=read(directory/'outcome.json')
        require(o==stored['outcome'] and o['status']=='completed' and o['entry']==e,'Outcome differs')
        require(read(directory/'worker-claim.json')==dict(entry=e,claim_sha256=sha(c.CLAIM),registration_seal_sha256=sha(REG/'seal.json')),'Wrong worker claim')
        require(read(directory/'environment.json')==dict(outside_measured_interval=True,environment=binding['environment'],binding_sha256=sha(REG/'bindings'/f'{DATASET}.json')),'Environment differs')
        require('boot_id' in read(directory/'session-context.json'),'Missing outside-window session record')
        jp=Path(o['inference_json']).resolve();csvp=Path(o['inference_csv']).resolve()
        require(jp.parent==directory and csvp==jp.with_suffix('.csv'),'Raw files outside exclusive attempt')
        raw=read(jp);runtime.validate_result(job_plan(p,e),e,raw);m=raw['runtime_metadata'];images=e['processed_images'];bs=e['batch_size']
        require(raw['statistics']==o['statistics'] and m['config']==dict(batch_size=bs,warmup=e['warmup'],iterations=e['iterations'],threads=4,device='cuda',environment_label=VERSION+'-'+DATASET),'Statistics/config differs')
        require(datetime.fromisoformat(raw['started_at_utc'])>=datetime.fromisoformat(claim['claimed_at_utc']),'Result predates owner claim')
        require(m['parameter_count']==p['checkpoints'][e['model']]['parameter_count'] and m['input_shape_requested']==[bs,3,224,224],'Checkpoint/input shape differs')
        for package,key in [('torch','torch_version'),('torchvision','torchvision_version'),('Pillow','pillow_version')]:require(m[key]==binding['environment']['packages'][package],'Package drift')
        for key in ['kernel','architecture','cpu_model']:require(m['system'][key]==binding['environment'][key],'Host drift')
        require(o['gpu_identity']==binding['environment']['gpu_identity'],'NVML UUID/driver differs')
        ib=read(ROOT/p['runtime']['binding']);d=raw['dataset']
        require(d['manifest_sha256']==sha(ROOT/p['runtime']['manifest']) and d['assignment_sha256']==ib['assignment_sha256'] and d['split_sha256']==ib['split_sha256'] and d['test_images']==4050,'Input binding differs')
        require(raw['preprocessing']==dict(resize=[224,224],interpolation='bilinear',antialias=True,crop=None,mean=[.485,.456,.406],std=[.229,.224,.225],input='PIL RGB -> float32 CHW / 255'),'Preprocessing differs')
        require([r['iteration'] for r in raw['batches']]==list(range(1,e['iterations']+1)) and [r['test_start_position'] for r in raw['batches']]==[(i*bs)%128 for i in range(e['iterations'])],'Batch traversal differs')
        numeric.check_statistics(raw,o['pipeline_anchors_ns']);numeric.check_csv(raw,csvp)
        obs=read(directory/'observer.json');inst=read(directory/'instrument-boundaries.json');logger=read(directory/'api-calls.json')
        require(logger['same_NVML_session_and_device_handle'] is True and logger['serialization_lock'] is False and logger['new_NVML_queries'] is False,'Logger/session policy differs')
        api,integral=original.check_g(o,obs,inst,logger['calls'],original.helpers(),images)
        require(o['collector_protocol']=='nvml-g-collector-v1' and len(raw['telemetry'])==3 and o['peak_allocated_bytes'] is None and o['peak_reserved_bytes'] is None,'Added telemetry/memory probe')
        energy=o['energy'];lo,hi=o['pipeline_anchors_ns'];power=integral.get('energy_j')
        if previous:
            continuity.append(dict(previous_sequence_index=previous[0],next_sequence_index=e['sequence_index'],
                endpoint_counter_decrease=energy['start']['energy_mj']<previous[1]['energy_mj'],
                serial_monotonic_windows=previous[1]['read_after_ns']<energy['start']['read_before_ns']))
        previous=e['sequence_index'],energy['end']
        runs.append(dict(sequence_index=e['sequence_index'],model=e['model'],batch_size=bs,processed_images=images,repeat_index=e['repeat_index'],
            run_id=raw['run_id'],energy_j_per_image=energy['energy_j']/images,pipeline_ms_per_image=(hi-lo)/1e6/images,
            pipeline_s=(hi-lo)/1e9,nominal_power_integral_j=power,counter_integral_ratio=energy['energy_j']/power if power else None,
            nominal_integral_unavailable_reason=integral.get('reason'),temperature_boundaries=inst['temperature_boundaries'],
            inference_json=str(jp.relative_to(ROOT))))
        api_records.append(dict(sequence_index=e['sequence_index'],api=api,nominal_power_integral=integral))
    require([summary[k] for k in ['completed_count','failed_count','not_attempted_count']]==[len(runs),len(failures),not_attempted],'Counts differ')
    require(len(runs)+len(failures)+not_attempted==48 and len(failures)<=1,'Wrong coverage/first-failure policy')
    if summary['status']=='completed':require(len(runs)==48 and not failures and not not_attempted,'Incomplete completed campaign')
    cells=aggregate(runs);comparisons=contrasts(runs,cells)
    value=dict(version=VERSION,status='verified_complete_factorial' if len(runs)==48 else 'verified_partial_factorial',
        completed_count=len(runs),failed_count=len(failures),not_attempted_count=not_attempted,architectures=4,
        runs=runs,condition_means=cells,contrasts=comparisons,api_audits=api_records,failures=failures,inter_run_continuity=continuity,
        physical_validation=False,new_energy_fits=0,independent_architecture_test=False,historical_pooling=False,
        qualification='Known-model protocol contrasts; all CV/source discrepancies retained; nominal integrals share NVML provenance')
    OUT.mkdir(parents=True);save(OUT/'audit.json',value)
    text='# GPU batch/window factorial saved-record audit\n\n'
    text+=f"Verified {len(runs)} completed runs, {len(failures)} failures and {not_attempted} not attempted. Complete cells require all three genuine repeats.\n\n"
    text+='| CNN | Factor | Reference (batch/images) | Comparison | Energy/image ratio | Pipeline/image ratio |\n|---|---|---|---|---|---|\n'
    for r in comparisons:text+=f"| {r['model']} | {r['changed_factor']} | {r['reference']['batch_size']}/{r['reference']['images']} | {r['comparison']['batch_size']}/{r['comparison']['images']} | {r['energy_per_image_ratio']:.6f} | {r['pipeline_per_image_ratio']:.6f} |\n"
    text+='\nRatios compare the stated comparison with reference. Full repeat values, CV, nominal-integral disagreements, temperatures, failures and continuity remain in audit.json. These are descriptive protocol effects on known architectures, not physical calibration, a new blind prediction test or a new R².\n'
    with (OUT/'REPORT.md').open('x') as f:f.write(text)
    hashes={str(f.relative_to(ROOT)):sha(f) for folder in [RESULTS,OUT] for f in folder.rglob('*') if f.is_file()}
    hashes.update({str(f.relative_to(ROOT)):sha(f) for f in [c.CLAIM,REG/'plan.json',REG/'seal.json']})
    c.check();verify(hashes);save(OUT/'seal.json',dict(version=VERSION,files=hashes))
    return dict(status=value['status'],completed_count=len(runs),failed_count=len(failures),not_attempted_count=not_attempted,conditions=len(cells),contrasts=len(comparisons),report=str(OUT/'REPORT.md'),hardware_queries=0)
