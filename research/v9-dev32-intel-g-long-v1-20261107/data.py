"""Protocol/checkpoint/raw-repeat joins; no bridge/readiness/holdout targets."""
import math,statistics as st
from pathlib import Path
import core as c
from energy_benchmark.measurement.intel_rapl import CounterEndpoint,account_package_energy
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint,account_gpu_energy

V7=c.ROOT/'artifacts/analysis/v7-energy-v1-20261104'
GOLD=c.ROOT/'artifacts/analysis/gpu-g-large-batch-review-v1-20261105'
GSIX=c.ROOT/'artifacts/analysis/gpu-g-six-transfer-review-v1-20261105'
INEW=c.ROOT/'artifacts/analysis/v8-40cnn-intel-main-review-v1-20261106'
GNEW=c.ROOT/'artifacts/analysis/v8-40cnn-g-long-main-review-v1-20261107'

def validate_rows(rows,dataset):
    plan=c.read(c.PLAN);batches=(1,2,4) if dataset=='intel' else (8,16,32,64)
    c.require(len(rows)==32*len(batches) and {(r['model'],r['batch_size']) for r in rows}=={(m,b) for m in plan['development_models'] for b in batches},'Incomplete32-DEV target grid')
    c.require(len({r['condition_id'] for r in rows})==len(rows),'Duplicate condition ID')
    ids=[]
    for r in rows:
        c.require(r['dataset_id']==dataset and r['role']=='development32' and r['family_group']==plan['family_groups'][r['model']],'Protocol/role/family mismatch')
        c.require(len(r['repeat_run_ids'])==len(set(r['repeat_run_ids']))==3,'Three unique repeats required');ids.extend(r['repeat_run_ids'])
        for target in (c.ENERGY,c.TIME):
            t=r['targets'][target];c.require(len(t['values'])==3 and all(math.isfinite(x) and x>0 for x in t['values']),'Invalid repeat target')
            c.require(math.isclose(st.mean(t['values']),t['mean'],rel_tol=1e-12),'Mean target differs')
        c.require(math.isclose(r['targets'][c.QUOTIENT]['mean'],r['targets'][c.ENERGY]['mean']/(r['targets'][c.TIME]['mean']/1000),rel_tol=1e-12),'Statistical quotient differs')
    c.require(len(ids)==len(set(ids)),'A raw repeat is used in more than one condition')

def adapt():
    # A source index may contain other historical protocols. Only the explicitly
    # filtered Intel records are consumed; no SHORT/Pi target enters a join.
    c.require((c.REG/'design-lock.json').is_file(),'Design must be locked before target adaptation')
    features={(r['model'],r['batch_size']):r for r in c.read(c.FEATURE/'development-model-batch.json')}
    plan=c.read(c.PLAN);raw_records=[];sources={};expected=[]
    def read(path):
        path=Path(path);sources[str(path.relative_to(c.ROOT))]=c.sha(path);return c.read(path)
    def add(dataset,cohort,model,batch,repeat,jp,op,source_id):
        jp=Path(jp);op=Path(op);raw=read(jp);o=read(op);energy=o['energy'];n=300 if dataset=='intel' else 12288
        c.require(model in plan['development_models'] and model not in plan['holdout_models'],'Unknown/holdout target forbidden')
        f=features[model,batch];m=raw['runtime_metadata'];s=raw['statistics'];cfg=m['config']
        c.require(raw['status']==o['status']=='completed' and m['checkpoint_sha256']==f['checkpoint_sha256'] and m['model_name']==model,'Raw model/checkpoint/status mismatch')
        c.require(s['measured_images']==energy['processed_images']==sum(b['batch_size_actual'] for b in raw['batches'])==n,'Wrong measured denominator')
        c.require(cfg['batch_size']==batch and cfg['iterations']*batch==n and cfg['warmup']*batch==(40 if dataset=='intel' else 256),'Raw work configuration differs')
        panel=100 if dataset=='intel' else 128
        c.require(raw['dataset']['panel_images']==panel and raw['dataset']['completed_panel_cycles']==n//panel,'Wrong panel/cycles')
        c.require([x for b in raw['batches'] for x in b['sample_ids']]==raw['dataset']['panel_sample_ids']*(n//panel),'Raw input traversal differs')
        lo,hi=energy['pipeline_start_ns'],energy['pipeline_end_ns']
        if dataset=='intel':reconstructed=account_package_energy(CounterEndpoint(**energy['start']),CounterEndpoint(**energy['end']),lo,hi,n)
        else:
            reconstructed=account_gpu_energy(GpuCounterEndpoint(**energy['start']),GpuCounterEndpoint(**energy['end']),lo,hi,n)
            calls=read(jp.parent/'api-calls.json')['calls']
            c.require(sum(q['api']=='nvmlDeviceGetTotalEnergyConsumption' for q in calls)==2 and not any(q['role']=='interval_observer' and q['api']=='nvmlDeviceGetTotalEnergyConsumption' for q in calls),'Wrong G energy-query treatment')
        c.require(reconstructed==energy and energy['energy_j'] is not None and energy['energy_j']>0,'Raw source arithmetic differs')
        c.require(math.isclose(s['wall_clock_measured_duration_s'],(hi-lo)/1e9,rel_tol=1e-12),'Pipeline window differs')
        raw_records.append(dict(dataset_id=dataset,cohort=cohort,model=model,batch_size=batch,repeat_index=repeat,
            run_id=raw['run_id'],source_job_id=source_id,checkpoint_sha256=f['checkpoint_sha256'],processed_images=n,
            energy_j_per_image=energy['energy_j']/n,pipeline_ms_per_image=s['wall_clock_measured_duration_s']*1000/n,
            inference_file=str(jp.relative_to(c.ROOT)),energy_file=str(op.relative_to(c.ROOT))))
    for r in read(V7/'runs.json'):
        if r['dataset']!='intel':continue
        add('intel',r['cohort'],r['model'],r['batch_size'],r['repeat_index'],c.ROOT/r['inference_file'],c.ROOT/r['energy_file'],r['run_id'])
    for r in read(INEW/'audit.json')['runs']:
        jp=c.ROOT/r['inference_json'];add('intel','new6',r['model'],r['batch_size'],r['repeat_index'],jp,jp.parent/'outcome.json',r['run_id'])
    for directory,rawdir,cohort in [(GOLD,c.ROOT/'artifacts/diagnostics/gpu-g-large-batch-v1-20261105','historical20'),(GSIX,c.ROOT/'artifacts/diagnostics/gpu-g-six-transfer-v1-20261105','known6')]:
        for r in read(directory/'runs.json'):
            job=r['job'];e=job['entry'];op=rawdir/job['id']/'outcome.json';o=read(op)
            add('g_long',cohort,e['model'],e['batch_size'],e['repeat_index'],Path(o['inference_json']),op,job['id'])
    for r in read(GNEW/'audit.json')['runs']:
        jp=c.ROOT/r['inference_json'];add('g_long','new6',r['model'],r['batch_size'],r['repeat_index'],jp,jp.parent/'outcome.json',r['run_id'])
    rows=[]
    for dataset in c.DATASETS:
        batchset=(1,2,4) if dataset=='intel' else (8,16,32,64)
        for model in plan['development_models']:
            for batch in batchset:
                rr=sorted([r for r in raw_records if (r['dataset_id'],r['model'],r['batch_size'])==(dataset,model,batch)],key=lambda r:r['repeat_index'])
                c.require(len(rr)==3 and [r['repeat_index'] for r in rr]==[1,2,3],'Missing/repeated raw observation')
                f=features[model,batch];targets={}
                for target in (c.ENERGY,c.TIME):
                    vals=[r[target] for r in rr];targets[target]=dict(mean=st.mean(vals),values=vals,sample_sd=st.stdev(vals),sample_cv_percent=100*st.stdev(vals)/st.mean(vals))
                targets[c.QUOTIENT]=dict(mean=targets[c.ENERGY]['mean']/(targets[c.TIME]['mean']/1000),meaning='Statistical counter-energy/pipeline quotient,not calibrated physical power')
                rows.append(dict(condition_id=f'{dataset}::{model}:batch={batch}',dataset_id=dataset,model=model,batch_size=batch,role='development32',family_group=plan['family_groups'][model],
                    cohort=rr[0]['cohort'],checkpoint_sha256=f['checkpoint_sha256'],repeat_run_ids=[r['run_id'] for r in rr],features=f['v6_features'],v6_features=f['v6_features'],new_features=f['new_features'],targets=targets,
                    original_source_files=[r['inference_file'] for r in rr],source_domain='RAPL package-0' if dataset=='intel' else 'G NVML device cumulative counter'))
        validate_rows([r for r in rows if r['dataset_id']==dataset],dataset)
    # Reconcile exact previously audited historical means without importing fits.
    by={(r['dataset_id'],r['model'],r['batch_size']):r for r in rows}
    for r in read(V7/'conditions.json'):
        if r['dataset_id']=='intel':
            rr=by['intel',r['model'],r['batch_size']]
            c.require(math.isclose(rr['targets'][c.ENERGY]['mean'],r['targets'][c.ENERGY]['mean'],rel_tol=1e-12),'Old Intel target mean mismatch')
    for r in read(c.ROOT/'artifacts/analysis/gpu-g-modeling-v1-20261105/rows.json'):
        rr=by['g_long',r['model'],r['batch_size']]
        c.require(math.isclose(rr['targets'][c.ENERGY]['mean'],r['targets']['gpu_device_counter_j_per_image']['mean'],rel_tol=1e-12),'Old G target mean mismatch')
    c.require(len(rows)==224 and len(raw_records)==672,'Exact two-protocol data coverage required')
    return sorted(rows,key=lambda r:r['condition_id']),raw_records,sources
