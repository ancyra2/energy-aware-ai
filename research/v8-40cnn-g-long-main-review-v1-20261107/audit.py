"""Saved-data audit of72 owner-run G LONG main jobs; no hardware or fit."""
import csv, importlib.util, json, math, statistics as st, sys
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
VERSION=HERE.name;OUT=ROOT/'artifacts/analysis'/VERSION
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106'
sys.path[:0]=[str(BASE),str(ROOT/'src'),str(ROOT/'scripts')]
import campaign
from common import DEV,HOLD,PREP,read,save,sha,require,verify_files
from runtime import validate_result
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint,account_gpu_energy
from energy_benchmark.measurement.nvidia_interval import QUERIES

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def check_stage(s,p,claim_hash):
    require(s['version']==campaign.VERSION and s['dataset']=='g_long' and s['stage']=='main' and s['status']=='completed','Wrong/incomplete main stage')
    require([s[k] for k in ['completed_count','failed_count','not_attempted_count']]==[72,0,0] and len(s['attempts'])==len(p['schedule'])==72,'All72 main jobs required without exclusions')
    require(s['claim_sha256']==claim_hash,'Summary/claim linkage differs')
    require(tuple(p['models'])==DEV and not set(p['models'])&set(HOLD),'Only six new DEV models permitted')

def check_g(o,obs,inst,calls,helpers):
    lo,hi=o['pipeline_anchors_ns'];e=o['energy'];rows=obs['rows']
    require(obs['protocol']=='nvml-g-collector-v1' and obs['arm']=='G' and obs['completed'] and obs['failure'] is None and obs['interval_energy_queries'] is False and obs['period_requested_s']==.1 and obs['post_pipeline_tail_s']==1.2 and obs['query_order']==[q[0] for q in QUERIES],'G query mask/lifecycle changed')
    require(inst['energy_error'] is None and inst['pipeline_anchors_ns']==[lo,hi] and inst['start']==e['start'] and inst['end']==e['end'],'Instrument boundaries differ')
    require(len(inst['endpoint_call_envelopes_ns'])==2 and len(inst['temperature_boundaries'])==3,'Expected two endpoints/three temperatures')
    reconstructed=account_gpu_energy(GpuCounterEndpoint(**e['start']),GpuCounterEndpoint(**e['end']),lo,hi,12288)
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

def summarize_runs(runs):
    require(len(runs)==72,'All72 individual observations required')
    require({(r['model'],r['batch_size']) for r in runs}=={(m,b) for m in DEV for b in [8,16,32,64]},'Exact six-DEV/four-batch grid required')
    conditions=[]
    for model in DEV:
        for batch in [8,16,32,64]:
            rs=sorted([r for r in runs if (r['model'],r['batch_size'])==(model,batch)],key=lambda r:r['repeat_index'])
            require(len(rs)==3 and [r['repeat_index'] for r in rs]==[1,2,3],'Exactly three independent process repeats required')
            row=dict(model=model,batch_size=batch,repeats=3,processed_images_per_run=12288,run_ids=[r['run_id'] for r in rs])
            for metric in ['gpu_device_counter_j_per_image','forward_ms_per_image','pipeline_ms_per_image']:
                vs=[r[metric] for r in rs]
                require(all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in vs),'Invalid/missing condition label')
                row[metric]=st.mean(vs);row[metric+'_values']=vs;row[metric+'_sample_sd']=st.stdev(vs);row[metric+'_cv_percent']=100*st.stdev(vs)/st.mean(vs)
            ratios=[r['counter_to_nominal_power_integral_ratio'] for r in rs]
            row['counter_to_nominal_integral_ratio_values']=ratios
            row['counter_to_nominal_integral_ratio_median']=st.median(ratios) if all(x is not None for x in ratios) else None
            conditions.append(row)
    return conditions

def audit():
    p=campaign.check('g_long','main');folder=ROOT/p['result_directory'];s=read(folder/'summary.json')
    claimpath=PREP/'claims/g_long-main.json';claim=read(claimpath);bindingpath=PREP/'bindings/g_long.json';binding=read(bindingpath)
    check_stage(s,p,sha(claimpath))
    require(claim['version']==campaign.VERSION and claim['dataset']=='g_long' and claim['stage']=='main' and claim['applications_closed'] is True,'Wrong owner claim')
    require(claim['plan_sha256']==sha(PREP/'plans/g_long-main.json') and claim['binding_sha256']==sha(bindingpath) and claim['preparation_seal_sha256']==sha(PREP/'seal.json'),'Main claim links differ')
    links=[claimpath,bindingpath,PREP/'plans/g_long-main.json',PREP/'seal.json']
    for stage in ['readiness','bridge']:
        r=campaign.receipt(stage,'g_long');path=PREP/'receipts'/f'g_long-{stage}.json'
        require(not r['review_flags'] and claim['prerequisite_receipts'][stage]==sha(path),'Prerequisite receipt mismatch');links.append(path)
    review=load('long_main_saved_G_review',ROOT/'research/v8-40cnn-local-review-v1-20261106/review_g_short_bridge.py');helpers=review.load_helpers()
    numeric=load('long_main_saved_numeric_checks',ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py')
    manifestpath=ROOT/p['runtime']['manifest'];manifest=read(manifestpath);ib=read(ROOT/p['runtime']['binding'])
    panel=[x['sample_id'] for x in sorted((x for x in manifest['samples'] if x['split']=='test'),key=lambda x:x['split_position'])[:128]]
    require(panel==p['panel_sample_ids'] and p['workload']['measured_images']==12288 and p['workload']['panel_cycles']==96 and p['workload']['warmup_images']==256,'LONG work/panel differs')
    identities={r['model']:r for r in read(campaign.DATA/'model-identities.json')['models']}
    runs=[];api_audits=[];ids=set();temperatures=[];missing_temps=0;continuity=[];previous=None
    for stored,entry in zip(s['attempts'],p['schedule'],strict=True):
        f=folder/f"attempt_{entry['sequence_index']:03d}";o=read(f/'outcome.json')
        require(stored['status']=='completed' and all(stored[k]==v for k,v in entry.items()) and stored['outcome']==o and o['entry']==entry and o['status']=='completed','Ordered job/outcome mismatch')
        require(read(f/'job.json')==dict(dataset='g_long',stage='main',entry=entry,claim_sha256=sha(claimpath)),'Job linkage differs')
        require(read(f/'worker-claim.json')==dict(entry=entry,claim_sha256=sha(claimpath),preparation_seal_sha256=sha(PREP/'seal.json')),'Worker claim differs')
        require(read(f/'environment.json')==dict(outside_measured_interval=True,environment=binding['environment'],binding_sha256=sha(bindingpath)),'Worker target drift')
        jp=Path(o['inference_json']).resolve();cp=Path(o['inference_csv']).resolve()
        require(jp.parent==f and cp==jp.with_suffix('.csv'),'Raw paths outside exclusive attempt')
        raw=read(jp);validate_result(p,entry,raw);m=raw['runtime_metadata'];stats=raw['statistics'];bs=entry['batch_size']
        require(raw['run_id'] not in ids and datetime.fromisoformat(raw['started_at_utc'])>=datetime.fromisoformat(claim['claimed_at_utc']),'Duplicate/preclaim inference');ids.add(raw['run_id'])
        require(stats==o['statistics'] and m['config']==dict(batch_size=bs,warmup=entry['warmup'],iterations=entry['iterations'],threads=4,device='cuda',environment_label=campaign.VERSION+'-g_long'),'Full runtime config/statistics differs')
        require(m['parameter_count']==identities[entry['model']]['parameter_count'] and m['input_shape_requested']==[bs,3,224,224],'Model size/input shape differs')
        for package,key in [('torch','torch_version'),('torchvision','torchvision_version'),('Pillow','pillow_version')]:require(m[key]==binding['environment']['packages'][package],'Package drift: '+package)
        for key in ['kernel','architecture','cpu_model']:require(m['system'][key]==binding['environment'][key],'Host identity drift: '+key)
        require(o['gpu_identity']==binding['environment']['gpu_identity'],'GPU identity drift')
        require(raw['dataset']['manifest_sha256']==sha(manifestpath) and raw['dataset']['assignment_sha256']==ib['assignment_sha256'] and raw['dataset']['split_sha256']==ib['split_sha256'] and raw['dataset']['test_images']==4050,'Manifest/split differs')
        require(raw['preprocessing']=={'resize':[224,224],'interpolation':'bilinear','antialias':True,'crop':None,'mean':[.485,.456,.406],'std':[.229,.224,.225],'input':'PIL RGB -> float32 CHW / 255'},'Preprocessing differs')
        require([b['iteration'] for b in raw['batches']]==list(range(1,entry['iterations']+1)) and [b['test_start_position'] for b in raw['batches']]==[(i*bs)%128 for i in range(entry['iterations'])],'Batch positions/order differs')
        numeric.check_statistics(raw,o['pipeline_anchors_ns']);numeric.check_csv(raw,cp)
        inst=read(f/'instrument-boundaries.json');api,power=check_g(o,read(f/'observer.json'),inst,read(f/'api-calls.json')['calls'],helpers)
        require(len(raw['telemetry'])==3 and o['collector_protocol']=='nvml-g-collector-v1','Boundary telemetry/collector differs')
        for t in inst['temperature_boundaries']:
            v=t['gpu_temperature_c']
            if v is None:missing_temps+=1
            else:require(type(v) in (int,float) and math.isfinite(v) and 0<=v<=200,'Invalid recorded temperature');temperatures.append(v)
        e=o['energy'];lo,hi=o['pipeline_anchors_ns']
        if previous is not None:
            continuity.append(dict(previous_sequence_index=entry['sequence_index']-1,next_sequence_index=entry['sequence_index'],
                endpoint_counter_decrease=e['start']['energy_mj']<previous['energy_mj'],
                serial_monotonic_windows=previous['read_after_ns']<e['start']['read_before_ns']))
        previous=e['end'];ratio=e['energy_j']/power['energy_j'] if power.get('energy_j') else None
        runs.append(dict(sequence_index=entry['sequence_index'],model=entry['model'],batch_size=bs,repeat_index=entry['repeat_index'],
            checkpoint_sha256=entry['checkpoint_sha256'],run_id=raw['run_id'],started_at_utc=raw['started_at_utc'],inference_json=str(jp.relative_to(ROOT)),processed_images=12288,
            gpu_device_counter_j_per_image=e['energy_j']/12288,forward_ms_per_image=stats['summed_inference_duration_s']*1000/12288,
            pipeline_ms_per_image=stats['wall_clock_measured_duration_s']*1000/12288,pipeline_s=(hi-lo)/1e9,energy_j=e['energy_j'],
            counter_boundary_gap_upper_s=e['boundary_gap_upper_bound_s'],nominal_power_integral_j=power.get('energy_j'),
            nominal_power_integral_reason=power.get('reason'),counter_to_nominal_power_integral_ratio=ratio))
        api_audits.append(dict(sequence_index=entry['sequence_index'],api=api,power_integral=power))
    conditions=summarize_runs(runs)
    hashes={str(f.relative_to(ROOT)):sha(f) for f in folder.rglob('*') if f.is_file()}
    hashes.update({str(f.relative_to(ROOT)):sha(f) for f in links})
    return dict(version=VERSION,status='verified_72_owner_run_g_long_main',dataset='g_long',stage='main',completed_runs=72,condition_means=24,architectures=6,
        measured_image_occurrences=72*12288,warmup_image_occurrences=72*256,runs=runs,conditions=conditions,raw_files=hashes,api_audits=api_audits,
        temperature_boundary_range_c=[min(temperatures),max(temperatures)] if temperatures else None,missing_temperature_boundaries=missing_temps,
        inter_run_continuity=continuity,inter_run_counter_decreases=sum(c['endpoint_counter_decrease'] for c in continuity),nonserial_monotonic_windows=sum(not c['serial_monotonic_windows'] for c in continuity),
        physical_validation=False,model_fits=0,holdout_costs_used=False,old_labels_corrected=False,
        qualification='Six new DEV CNNs, not independent holdout validation. Counter source labels remain uncalibrated; nominal integrals are descriptive. All repeats/CV/source discrepancies retained; no retrospective precision exclusion or R2/model fit. Inter-run continuity observations do not prove boot/session continuity.')

def main():
    require(not OUT.exists(),'Preserve main review; use a new version')
    result=audit();OUT.mkdir(parents=True);save(OUT/'audit.json',result)
    for name,rows in [('runs.csv',result['runs']),('conditions.csv',result['conditions'])]:
        with (OUT/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    source_paths=[*HERE.glob('*.py'),ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py',ROOT/'research/v8-40cnn-local-review-v1-20261106/review_g_short_bridge.py',ROOT/'research/gpu-query-isolation-v1-20261105/review_results.py',ROOT/'src/energy_benchmark/measurement/nvidia_nvml.py',ROOT/'src/energy_benchmark/measurement/nvidia_interval.py',ROOT/'src/energy_benchmark/benchmark/nvidia_collector.py',BASE/'campaign.py',BASE/'runtime.py']
    save(OUT/'source-links.json',{str(p.relative_to(ROOT)):sha(p) for p in source_paths})
    lines=['# G LONG expansion main — saved-data review','','All72 owner-run jobs pass the raw/runtime/input/statistics/CSV/counter/G API audit: six new DEV CNNs,batches8/16/32/64,three repeats,24 condition means. Accepted runtime readiness and bridge receipts remain hash-linked. No new device job,correction,exclusion or model fit.','','| Model | Batch | Counter J/image | Energy CV % | Pipeline ms/image |','| --- | --- | --- | --- | --- |']
    for c in result['conditions']:lines.append(f"| {c['model']} | {c['batch_size']} | {c['gpu_device_counter_j_per_image']:.6f} | {c['gpu_device_counter_j_per_image_cv_percent']:.3f} | {c['pipeline_ms_per_image']:.6f} |")
    lines+=['',result['qualification'],'',f"Measured image occurrences:{result['measured_image_occurrences']}; warm-up occurrences:{result['warmup_image_occurrences']}. Temperature boundary range:{result['temperature_boundary_range_c']}C; missing:{result['missing_temperature_boundaries']}. Inter-run endpoint counter decreases:{result['inter_run_counter_decreases']}; nonserial monotonic windows:{result['nonserial_monotonic_windows']}. All individual values and repeat statistics remain in audit.json/CSVs. No precision gate is introduced after observing main data.",'','Intel expansion main is separately verified; SHORT original300-image bridge and new12000-image qualification remainreview_required. No pooling across those protocols,Pi5 work,holdout cost disclosure,operator-feature coverage repair,new32-DEV predictor or thesis document edit occurs here. The next modeling stage requires its own feature/data/evaluation plan.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    files={**result['raw_files'],**read(OUT/'source-links.json')}
    for p in OUT.iterdir():files[str(p.relative_to(ROOT))]=sha(p)
    verify_files(files);save(OUT/'seal.json',dict(version=VERSION,files=files))
    print(json.dumps(dict(status=result['status'],completed_runs=72,conditions=24,raw_and_link_files_checked=len(result['raw_files']),energy_cv_percent_range=[min(c['gpu_device_counter_j_per_image_cv_percent'] for c in result['conditions']),max(c['gpu_device_counter_j_per_image_cv_percent'] for c in result['conditions'])],inter_run_counter_decreases=result['inter_run_counter_decreases'],report=str(OUT/'REPORT.md')),indent=2))
if __name__=='__main__':main()
