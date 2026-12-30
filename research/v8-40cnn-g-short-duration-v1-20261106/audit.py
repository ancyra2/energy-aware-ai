"""Saved-data validation of the fixed-work-length diagnostic; no gate waiver."""
import csv, math, statistics as st, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import experiment as exp
OUT=exp.ROOT/'artifacts/analysis'/exp.VERSION

def summarize(rows):
    require=exp.require
    require(len(rows)==27,'All 27 duration records required')
    means=[]
    for model,batch in exp.CELLS:
        cell=[]
        for n in exp.LENGTHS:
            rs=[r for r in rows if (r['model'],r['batch_size'],r['measured_images'])==(model,batch,n)]
            require(len(rs)==3 and {r['repeat_index'] for r in rs}=={1,2,3},'Exactly three independent repeats per condition required')
            require(all(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>0 for r in rs for k in ['j_per_image','pipeline_s','counter_over_nominal_integral']),'Invalid diagnostic label')
            v=[r['j_per_image'] for r in rs];t=[r['pipeline_s'] for r in rs]
            cell.append(dict(model=model,batch_size=batch,measured_images=n,repeats=3,mean_j_per_image=st.mean(v),
                sample_sd_j_per_image=st.stdev(v),energy_cv_percent=100*st.stdev(v)/st.mean(v),
                mean_pipeline_s=st.mean(t),pipeline_cv_percent=100*st.stdev(t)/st.mean(t),
                median_counter_over_nominal_integral=st.median(r['counter_over_nominal_integral'] for r in rs)))
        for row in cell:row['j_per_image_ratio_to_300']=row['mean_j_per_image']/cell[0]['mean_j_per_image']
        means.extend(cell)
    return means

def audit():
    read,sha,require,save=exp.read,exp.sha,exp.require,exp.save
    require(not OUT.exists(),'Preserve audit outputs; use a new version')
    p=exp.check();cp=exp.REG/'claims/duration.json';claim=read(cp);s=read(exp.RESULTS/'summary.json')
    require(s['version']==exp.VERSION and s['dataset']==p['dataset'] and s['stage']==p['stage'] and s['status']=='completed','Diagnostic incomplete/wrong version')
    require(s['completed_count']==len(s['attempts'])==27 and s['failed_count']==s['not_attempted_count']==0,'All 27 registered jobs required without exclusions')
    require(s['claim_sha256']==sha(cp) and claim['version']==exp.VERSION and claim['dataset']==p['dataset'] and claim['stage']==p['stage'] and claim['applications_closed'] is True,'Wrong owner claim')
    require(claim['plan_sha256']==sha(exp.REG/'plan.json') and claim['registration_seal_sha256']==sha(exp.REG/'seal.json'),'Changed registration')
    for k,v in exp.prerequisite_paths().items():require(claim[k]==p[k]==sha(v),'Changed acquisition prerequisite')
    review=exp.load('duration_G_saved_review',exp.ROOT/'research/v8-40cnn-local-review-v1-20261106/review_g_short_bridge.py');helpers=review.load_helpers()
    numeric=exp.load('duration_numeric_checks',exp.ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py')
    from runtime import validate_result
    from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint,account_gpu_energy
    from energy_benchmark.measurement.nvidia_interval import QUERIES
    binding=read(exp.PREP/'bindings/g_short.json');files={};rows=[];run_ids=set();previous_end=None
    references=read(exp.PARITY/'audit.json')['runs']
    from datetime import datetime
    for attempt,e in zip(s['attempts'],p['schedule'],strict=True):
        f=exp.RESULTS/f"attempt_{e['sequence_index']:03d}";o=read(f/'outcome.json')
        require(attempt['status']=='completed' and all(attempt[k]==v for k,v in e.items()) and attempt['outcome']==o,'Changed ordered summary')
        require(o['entry']==e and o['status']=='completed' and o['diagnostic_version']==exp.VERSION and o['no_main_acceptance'] is True,'Wrong diagnostic outcome')
        require(read(f/'job.json')==dict(dataset=p['dataset'],stage=p['stage'],entry=e,claim_sha256=sha(cp)),'Wrong worker job')
        require(read(f/'worker-claim.json')==dict(entry=e,claim_sha256=sha(cp),registration_seal_sha256=sha(exp.REG/'seal.json')),'Wrong worker claim')
        require(read(f/'environment.json')==dict(outside_measured_interval=True,environment=binding['environment'],target_binding_sha256=p['target_binding_sha256']),'Environment changed')
        jp=Path(o['inference_json']).resolve();csvp=Path(o['inference_csv']).resolve()
        require(jp.parent==f and csvp==jp.with_suffix('.csv'),'Raw result outside exclusive worker folder')
        raw=read(jp);plan=exp.source_plan(p,e);validate_result(plan,e,raw)
        m=raw['runtime_metadata'];reference=next(r for r in references if r['model']==e['model'])['identity']
        require(m['config']==dict(batch_size=e['batch_size'],warmup=e['warmup'],iterations=e['iterations'],threads=4,device='cuda',environment_label='v8-40cnn-expansion-v1-20261106-g_short'),'Full runtime config changed')
        require(m['input_shape_requested']==[e['batch_size'],3,224,224],'Input dimensions changed')
        for k in ['checkpoint_sha256','dtype','device','torch_version','torchvision_version','pillow_version','cudnn_version','cuda_version','float32_matmul_precision']:
            require(m[k]==reference[k],'Runtime identity differs: '+k)
        require(raw['dataset']['manifest_sha256']==reference['manifest_sha256'] and raw['preprocessing']==reference['preprocessing'],'Manifest/preprocessing changed')
        require([b['iteration'] for b in raw['batches']]==list(range(1,e['iterations']+1)) and [b['test_start_position'] for b in raw['batches']]==[(i*e['batch_size'])%100 for i in range(e['iterations'])],'Batch positions/order changed')
        require(raw['run_id'] not in run_ids and datetime.fromisoformat(raw['started_at_utc'])>=datetime.fromisoformat(claim['claimed_at_utc']),'Duplicate/preclaim inference')
        run_ids.add(raw['run_id']);lo,hi=o['pipeline_anchors_ns'];energy=o['energy'];numeric.check_statistics(raw,[lo,hi]);numeric.check_csv(raw,csvp)
        require(raw['statistics']==o['statistics'],'Outcome statistics differ')
        require(account_gpu_energy(GpuCounterEndpoint(**energy['start']),GpuCounterEndpoint(**energy['end']),lo,hi,e['measured_images'])==energy and energy['energy_j']>0,'Counter/window arithmetic failed')
        require(o['gpu_identity']==binding['environment']['gpu_identity'],'GPU identity differs')
        require(previous_end is None or previous_end['read_after_ns']<energy['start']['read_before_ns'],'Nonserial windows/clock discontinuity')
        # A decrease across jobs invalidates this single-session diagnostic;
        # retain all raw data, never correct/reset/modulo the source.
        require(previous_end is None or previous_end['energy_mj']<=energy['start']['energy_mj'],'Inter-worker counter decrease; review session continuity')
        previous_end=energy['end']
        obs=read(f/'observer.json');inst=read(f/'instrument-boundaries.json');calls=read(f/'api-calls.json')['calls']
        require(obs['protocol']=='nvml-g-collector-v1' and obs['arm']=='G' and obs['completed'] and obs['failure'] is None and obs['interval_energy_queries'] is False and obs['period_requested_s']==.1 and obs['post_pipeline_tail_s']==1.2 and obs['query_order']==[q[0] for q in QUERIES],'G lifecycle/mask changed')
        require(inst['start']==energy['start'] and inst['end']==energy['end'] and inst['pipeline_anchors_ns']==[lo,hi] and len(inst['endpoint_call_envelopes_ns'])==2,'Boundary sidecar differs')
        require(len(inst['temperature_boundaries'])==3,'Three boundary temperatures required')
        api=helpers.audit_calls(calls,obs['rows'],'G',lo,hi)
        endpoints=[c for c in calls if c['role']=='main_endpoint']
        require([c['raw_value'] for c in endpoints]==[energy['start']['energy_mj'],energy['end']['energy_mj']],'Raw endpoint values differ')
        require(sum(c['api']=='nvmlDeviceGetTotalEnergyConsumption' for c in calls)==2,'Extra energy query')
        interval=[c for c in calls if c['role']=='interval_observer'];expected=[(r['fields'][q[0]],q) for r in obs['rows'] for q in QUERIES]
        require(all(list(r['fields'])==[q[0] for q in QUERIES] for r in obs['rows']),'Field order changed')
        for c,(field,q) in zip(interval,expected,strict=True):
            require(c['raw_value']==field['value'] and c['scalar_arguments']==list(q[3]) and field['before_ns']<=c['before_ns']<=c['after_ns']<=field['after_ns'],'Field/API value/order/arguments differ')
        power=helpers.power_integral(obs['rows'],lo,hi);require(power.get('energy_j') is not None and power['energy_j']>0,'Unbracketed/missing nominal integral')
        rows.append(dict(sequence_index=e['sequence_index'],model=e['model'],batch_size=e['batch_size'],repeat_index=e['repeat_index'],measured_images=e['measured_images'],
            energy_j=energy['energy_j'],j_per_image=energy['energy_j']/e['measured_images'],pipeline_s=(hi-lo)/1e9,
            nominal_power_integral_j=power['energy_j'],counter_over_nominal_integral=energy['energy_j']/power['energy_j'],
            boundary_gap_upper_s=energy['boundary_gap_upper_bound_s'],api_audit=api,folder=str(f.relative_to(exp.ROOT))))
        for path in f.rglob('*'):
            if path.is_file():files[str(path.relative_to(exp.ROOT))]=sha(path)
    means=summarize(rows);exp.check_gates()
    result=dict(version=exp.VERSION,status='verified_duration_diagnostic_only_main_remains_blocked',completed_runs=27,conditions=means,runs=rows,
        main_accepted=False,physical_validation=False,model_fits=0,old_labels_corrected=False,
        interpretation='All repeats retained. Duration changes sustained work/thermal behavior and source-window sensitivity together; no isolated mechanism/equivalence/physical calibration or automatic bridge waiver.')
    OUT.mkdir(parents=True);save(OUT/'audit.json',result)
    with (OUT/'conditions.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
    lines=['# Fixed-work-length G diagnostic — saved-data review','','All27 jobs passed the raw/runtime/query/work audit. Original SHORT bridge remainsreview_required; no main acceptance.','','| Model | Batch | Images | J/image | Energy CV % | Pipeline seconds | Counter / nominal integral median |','| --- | --- | --- | --- | --- | --- | --- |']
    for r in means:lines.append(f"| {r['model']} | {r['batch_size']} | {r['measured_images']} | {r['mean_j_per_image']:.6f} | {r['energy_cv_percent']:.2f} | {r['mean_pipeline_s']:.4f} | {r['median_counter_over_nominal_integral']:.4f} |")
    lines+=['',result['interpretation'],'','Longer work is a separate diagnostic condition, not a corrected SHORT observation. Counter/integral agreement would not physically validate either NVML source. All raw repeats and descriptive comparisons remain available; no selected-duration campaign is enabled.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    for d in [OUT,exp.REG]:
        for path in d.rglob('*'):
            if path.is_file():files[str(path.relative_to(exp.ROOT))]=sha(path)
    exp.verify_files(files);save(OUT/'seal.json',dict(version=exp.VERSION,files=files))
    return dict(status=result['status'],completed_runs=27,conditions=9,main_accepted=False,report=str(OUT/'REPORT.md'))
