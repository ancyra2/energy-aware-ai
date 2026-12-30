"""Saved-file Intel blind-target audit and frozen-forecast scoring; no fitting."""
from datetime import datetime
from pathlib import Path
import importlib.util,math,statistics as st
spec=importlib.util.spec_from_file_location('intel_independent_audit_controller',Path(__file__).with_name('campaign.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
from energy_benchmark.measurement.intel_rapl import CounterEndpoint,account_package_energy

def scores(rows):
    y=[r['actual'] for r in rows];errors=[r['predicted']-r['actual'] for r in rows];mu=st.mean(y)
    sse=math.fsum(x*x for x in errors);sst=math.fsum((x-mu)**2 for x in y)
    return dict(n=len(rows),architectures=len({r['model'] for r in rows}),mae=st.mean(abs(e) for e in errors),
        rmse=math.sqrt(sse/len(y)),mape_percent=st.mean(100*abs(e)/a for e,a in zip(errors,y,strict=True)),
        r2=1-sse/sst if sst else None,r2_sst=sst)

def aggregate(runs):
    c.require(len(runs)==72 and len({r['run_id'] for r in runs})==72,'72 genuine distinct runs required')
    cells=[]
    for model in c.HOLD:
        for batch in (1,2,4):
            rr=sorted([r for r in runs if (r['model'],r['batch_size'])==(model,batch)],key=lambda r:r['repeat_index'])
            c.require(len(rr)==3 and [r['repeat_index'] for r in rr]==[1,2,3],'Three genuine distinct repeat indices per cell')
            values=[r['energy_j_per_image'] for r in rr];times=[r['pipeline_ms_per_image'] for r in rr]
            c.require(all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in values+times),'Finite positive raw labels required')
            cells.append(dict(model=model,batch_size=batch,run_ids=[r['run_id'] for r in rr],energy_values_j_per_image=values,
                mean_j_per_image=st.mean(values),sample_sd_j_per_image=st.stdev(values),energy_cv_percent=100*st.stdev(values)/st.mean(values),
                energy_cv_review_flag=100*st.stdev(values)/st.mean(values)>10,pipeline_values_ms_per_image=times,mean_pipeline_ms_per_image=st.mean(times)))
    return cells

def audit():
    p=c.check();c.require(not c.OUT.exists(),'Preserve existing independent audit/evaluation')
    folder=c.RESULTS/'intel';summary=c.read(folder/'summary.json');cp=c.REG/'claims/intel-test.json';claim=c.read(cp);binding=c.read(c.PREP/'bindings/intel.json')
    c.require(summary['version']==c.VERSION and summary['dataset']=='intel' and summary['stage']=='test' and summary['status']=='completed','Complete independent test required')
    c.require([summary[k] for k in ('completed_count','failed_count','not_attempted_count')]==[72,0,0] and len(summary['attempts'])==len(p['schedule'])==72,'Full72 test jobs required')
    c.require(claim['version']==c.VERSION and claim['dataset']=='intel' and claim['stage']=='test' and claim['applications_closed'] is True and claim['readiness_policy']==p['readiness_policy'] and claim['readiness_performed'] is False,'Wrong owner claim/omitted-readiness disclosure')
    c.require(summary['claim_sha256']==c.sha(cp) and claim['plan_sha256']==c.sha(c.REG/'plan.json') and claim['registration_seal_sha256']==c.sha(c.REG/'seal.json') and claim['binding_sha256']==p['binding_sha256'] and claim['forecast_lock_sha256']==p['forecast_lock_sha256'],'Claim/forecast/registration linkage differs')
    capfile=c.ROOT/claim['source_capability_file'];c.require(c.sha(capfile)==claim['source_capability_sha256'],'Capability record changed');cap=c.read(capfile)
    c.require(cap['outside_workload'] is True and cap['energy_delta_or_label'] is None and cap['binding_sha256']==p['binding_sha256'],'Capability is not a target energy label')
    endpoint=cap['raw_endpoint'];c.require(endpoint['domain']=='package-0' and 0<=endpoint['energy_uj']<endpoint['max_energy_range_uj'] and endpoint['read_before_ns']<=endpoint['read_after_ns'],'Bad RAPL capability')
    numeric=c.load('intel_test_saved_numeric_helpers',c.ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py')
    frozen=c.load('intel_test_raw_validator',c.BASE/'runtime.py');identity={r['model']:r for r in c.read(c.original.DATA/'model-identities.json')['models']}
    imagebinding=c.read(c.ROOT/p['runtime']['binding']);runs=[];claimed=datetime.fromisoformat(claim['claimed_at_utc'])
    for stored,e in zip(summary['attempts'],p['schedule'],strict=True):
        directory=folder/f"attempt_{e['sequence_index']:03d}";o=c.read(directory/'outcome.json')
        c.require(stored['status']=='completed' and all(stored[k]==v for k,v in e.items()) and stored['outcome']==o and o['entry']==e and o['status']=='completed','Ordered outcome differs')
        c.require(c.read(directory/'job.json')==dict(dataset='intel',stage='test',entry=e,claim_sha256=c.sha(cp)),'Worker job differs')
        c.require(c.read(directory/'worker-claim.json')==dict(entry=e,claim_sha256=c.sha(cp),registration_seal_sha256=c.sha(c.REG/'seal.json')),'Worker claim differs')
        c.require(c.read(directory/'environment.json')==dict(outside_measured_interval=True,environment=binding['environment'],binding_sha256=p['binding_sha256']),'Bound worker environment differs')
        jp,csvp=[Path(o[k]).resolve() for k in ('inference_json','inference_csv')]
        c.require(jp.parent==directory and csvp==jp.with_suffix('.csv'),'Raw file outside attempt')
        raw=c.read(jp);frozen.validate_result(p,e,raw);m=raw['runtime_metadata'];cfg=m['config'];s=raw['statistics']
        c.require(o['run_id']==raw['run_id'] and o['statistics']==s and datetime.fromisoformat(raw['started_at_utc'])>=claimed,'Raw identity/time/statistics differs')
        c.require(cfg==dict(batch_size=e['batch_size'],warmup=e['warmup'],iterations=e['iterations'],threads=4,device='cpu',environment_label=c.VERSION+'-intel'),'Full runtime work differs')
        c.require(m['parameter_count']==identity[e['model']]['parameter_count'] and m['input_shape_requested']==[e['batch_size'],3,224,224],'Model size/input differs')
        for package,key in [('torch','torch_version'),('torchvision','torchvision_version'),('Pillow','pillow_version')]:c.require(m[key]==binding['environment']['packages'][package],'Package drift')
        for key in ('kernel','architecture','cpu_model'):c.require(m['system'][key]==binding['environment'][key],'Host drift')
        c.require(raw['dataset']['manifest_sha256']==c.sha(c.ROOT/p['runtime']['manifest']) and raw['dataset']['assignment_sha256']==imagebinding['assignment_sha256'] and raw['dataset']['split_sha256']==imagebinding['split_sha256'] and raw['dataset']['test_images']==4050,'Dataset/split differs')
        c.require(raw['preprocessing']==dict(resize=[224,224],interpolation='bilinear',antialias=True,crop=None,mean=[.485,.456,.406],std=[.229,.224,.225],input='PIL RGB -> float32 CHW / 255'),'Preprocessing differs')
        c.require([b['iteration'] for b in raw['batches']]==list(range(1,e['iterations']+1)) and [b['test_start_position'] for b in raw['batches']]==[(i*e['batch_size'])%100 for i in range(e['iterations'])],'Batch order differs')
        numeric.check_statistics(raw,o['pipeline_anchors_ns']);numeric.check_csv(raw,csvp);boundaries=c.read(directory/'instrument-boundaries.json')
        c.require(boundaries['energy_error'] is None and boundaries['pipeline_anchors_ns']==o['pipeline_anchors_ns'],'Energy boundary error/anchors differ')
        energy=account_package_energy(CounterEndpoint(**boundaries['start']),CounterEndpoint(**boundaries['end']),*o['pipeline_anchors_ns'],300)
        c.require(energy==o['energy'] and type(energy['energy_j']) in (int,float) and energy['energy_j']>0,'RAPL accounting differs')
        c.require(boundaries['endpoint_call_envelopes_ns']==o['endpoint_call_envelopes_ns'] and len(boundaries['endpoint_call_envelopes_ns'])==2 and boundaries['temperature_boundaries']==o['temperature_boundaries'],'Instrument sidecar differs')
        c.require(len(raw['telemetry'])==len(boundaries['temperature_boundaries'])==3,'Three temperature boundaries required')
        runs.append(dict(sequence_index=e['sequence_index'],model=e['model'],batch_size=e['batch_size'],repeat_index=e['repeat_index'],run_id=raw['run_id'],
            checkpoint_sha256=e['checkpoint_sha256'],energy_j_per_image=energy['energy_j']/300,pipeline_ms_per_image=s['wall_clock_measured_duration_s']*1000/300,
            inference_json=str(jp.relative_to(c.ROOT)),energy_file=str((directory/'outcome.json').relative_to(c.ROOT))))
    cells=aggregate(runs);forecasts={(r['model'],r['batch_size']):r for r in c.forecasts()};predictions=[]
    for cell in cells:
        f=forecasts[cell['model'],cell['batch_size']]
        for method,predicted in f['comparison_predictions'].items():
            predictions.append(dict(model=cell['model'],batch_size=cell['batch_size'],family_group=f['family_group'],method=method,actual=cell['mean_j_per_image'],predicted=predicted,route=f['primary_route'] if method=='V8_joint' else None))
    metrics=[]
    for method in sorted({r['method'] for r in predictions}):
        rr=[r for r in predictions if r['method']==method];c.require(len(rr)==24,'Incomplete frozen-comparison coverage')
        metrics.append(dict(method=method,scope='pooled',group='all',**scores(rr)))
        for scope,key in [('model','model'),('batch','batch_size')]:
            for group in sorted({r[key] for r in rr}):metrics.append(dict(method=method,scope=scope,group=group,**scores([r for r in rr if r[key]==group])))
    c.OUT.mkdir(parents=True);result=dict(version=c.VERSION,status='verified_independent_eight_intel_test',completed_runs=72,conditions=24,architectures=8,
        readiness_policy=p['readiness_policy'],readiness_performed=False,model_fits=0,physical_validation=False,forecast_lock_sha256=p['forecast_lock_sha256'],
        qualification='Independent cost targets with prior static/forecast exposure;not all unseen families. Three repeats form one condition mean;RAPL package includes background,without idle correction or physical calibration.')
    for name,value in [('audit.json',dict(result,runs=runs,condition_means=cells)),('predictions-vs-actuals.json',predictions),('metrics.json',metrics)]:c.save(c.OUT/name,value)
    primary=next(r for r in metrics if r['method']=='V8_joint' and r['scope']=='pooled')
    (c.OUT/'REPORT.md').write_text(f"# Independent eight-CNN Intel energy test\n\nAll72 genuine runs form24 three-repeat means. Runtime readiness was omitted by explicit owner instruction;no success receipt is claimed. Forecasts were frozen before acquisition and stay unchanged. No fit,exclusion,correction or source substitution.\n\nPrimary V8_joint independent-test R² {primary['r2']};MAE {primary['mae']} J/image;MAPE {primary['mape_percent']}%.\n\nAll methods and model/batch scores are retained in metrics.json;raw repeats/SD/CV remain in audit.json. RAPL package-0 is not physically calibrated whole-laptop/process-only energy. Prior static/development exposure and family overlap remain disclosed. GPU LONG then SHORT follow separately;Pi deferred.\n")
    hashes={str(path.relative_to(c.ROOT)):c.sha(path) for directory in (folder,c.OUT) for path in directory.rglob('*') if path.is_file()}
    hashes.update({str(path.relative_to(c.ROOT)):c.sha(path) for path in (cp,capfile,c.REG/'seal.json',c.REG/'plan.json',c.FREG/'forecast-lock.json',c.FOUT/'predictions.json')})
    c.check();c.verify_files(hashes);c.save(c.OUT/'seal.json',dict(version=c.VERSION,files=hashes))
    return dict(result,primary_test_metrics=primary,report=str(c.OUT/'REPORT.md'))
