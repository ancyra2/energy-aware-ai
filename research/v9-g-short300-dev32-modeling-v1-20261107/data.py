"""Pinned latest26 plus new6: genuine three-repeat, same-work SHORT300 join."""
import math,statistics as st
from pathlib import Path
import core as c
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint,account_gpu_energy

SUPREG=c.ROOT/'artifacts/registrations/v9-g-short300-new6-v1-20261107'
SUP=c.ROOT/'artifacts/analysis/v9-g-short300-new6-v1-20261107'

def validate_rows(rows,dataset):
    plan=c.read(c.PLAN)
    c.require(dataset==c.DATASETS[0] and len(rows)==96,'Exact separate96-condition SHORT300 grid required')
    c.require({(r['model'],r['batch_size']) for r in rows}=={(m,b) for m in plan['development_models'] for b in (1,2,4)},'Exact32-DEV grid required')
    c.require(len({r['condition_id'] for r in rows})==96,'Duplicate condition')
    ids=[]
    for r in rows:
        c.require(r['dataset_id']==dataset and r['role']=='development32' and r['family_group']==plan['family_groups'][r['model']],'Protocol/role/family differs')
        c.require(len(r['repeat_run_ids'])==len(set(r['repeat_run_ids']))==3,'Three genuine distinct repeats required')
        ids.extend(r['repeat_run_ids'])
        for key in (c.ENERGY,c.TIME):
            t=r['targets'][key];values=t['values']
            c.require(len(values)==3 and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in values),'Three positive finite observations required')
            for actual,expected in [(t['mean'],st.mean(values)),(t['sample_sd'],st.stdev(values)),(t['sample_cv_percent'],100*st.stdev(values)/st.mean(values))]:
                c.require(actual is not None and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-14),'Repeat summary differs')
        c.require(math.isclose(r['targets'][c.QUOTIENT]['mean'],r['targets'][c.ENERGY]['mean']/(r['targets'][c.TIME]['mean']/1000),rel_tol=1e-12),'Quotient differs')
    c.require(len(ids)==len(set(ids))==288,'Duplicated raw observation')

def adapt():
    c.require((c.REG/'design-lock.json').is_file(),'Lock design before target adaptation')
    sources={};pins=c.read(c.REG/'design-lock.json')['source_pins'];c.verify_hashes(pins);sources.update(pins)
    def read(path):
        path=Path(path);sources[str(path.relative_to(c.ROOT))]=c.sha(path);return c.read(path)
    for directory in ['gpu-g-short-twenty-review-v1-20261106','gpu-g-short-six-review-v1-20261106']:
        hashes=read(c.ROOT/'artifacts/analysis'/directory/'source-hashes.json');c.verify_hashes(hashes);sources.update(hashes)
    audit=read(SUP/'audit.json');seal=read(SUP/'seal.json');c.verify_hashes(seal['files']);sources.update(seal['files'])
    c.require(audit['status']=='verified_supplement_raw_with_retained_drift_review' and audit['completed_runs']==54 and audit['main_accepted'] is False,'Reviewed supplement required; no original gate waiver')
    manifest=read(SUPREG/'latest26-contract.json');c.require(manifest['raw_runs']==234 and manifest['measured_images']==300,'Latest26 SHORT300 contract required')
    features={(r['model'],r['batch_size']):r for r in read(c.FEATURE/'development-model-batch.json')};plan=c.read(c.PLAN);runs=[]
    records=list(manifest['runs'])+[dict(r,cohort='new6_SHORT300',outcome_json=str(Path(r['inference_json']).parent/'outcome.json')) for r in audit['runs']]
    for r in records:
        raw=read(c.ROOT/r['inference_json']);o=read(c.ROOT/r['outcome_json']);e=o['energy'];m=raw['runtime_metadata'];s=raw['statistics'];cfg=m['config'];model=r['model'];batch=r['batch_size'];f=features[model,batch]
        c.require(model in plan['development_models'] and model not in plan['holdout_models'],'Only fixed32 DEV targets allowed')
        c.require(raw['status']==o['status']=='completed' and raw['run_id']==r['run_id'] and m['model_name']==model and m['checkpoint_sha256']==r['checkpoint_sha256']==f['checkpoint_sha256'],'Raw identity/status differs')
        c.require(s['measured_images']==e['processed_images']==sum(b['batch_size_actual'] for b in raw['batches'])==300,'No12000-image labels or wrong work')
        c.require(cfg['batch_size']==batch and cfg['iterations']*batch==300 and cfg['warmup']*batch==40 and cfg['threads']==m['torch_num_threads']==4,'Wrong work/thread configuration')
        c.require(m['device']=='cuda' and m['dtype']=='float32' and not m['autocast'] and not m['cuda_matmul_allow_tf32'] and not m['cudnn_allow_tf32'],'Wrong nativeFP32 protocol')
        c.require(raw['preprocessing']==manifest['preprocessing'] and raw['dataset']['panel_images']==100 and raw['dataset']['completed_panel_cycles']==3,'Wrong transform/panel')
        c.require([i for b in raw['batches'] for i in b['sample_ids']]==raw['dataset']['panel_sample_ids']*3,'Wrong panel traversal')
        reconstructed=account_gpu_energy(GpuCounterEndpoint(**e['start']),GpuCounterEndpoint(**e['end']),e['pipeline_start_ns'],e['pipeline_end_ns'],300)
        c.require(reconstructed==e and e['energy_j'] is not None and e['energy_j']>0,'Raw counter accounting differs')
        c.require(math.isclose(s['wall_clock_measured_duration_s'],(e['pipeline_end_ns']-e['pipeline_start_ns'])/1e9,rel_tol=1e-12),'Pipeline window differs')
        calls=read(c.ROOT/Path(r['inference_json']).parent/'api-calls.json')['calls']
        c.require(sum(q['api']=='nvmlDeviceGetTotalEnergyConsumption' for q in calls)==2 and not any(q['role']=='interval_observer' and q['api']=='nvmlDeviceGetTotalEnergyConsumption' for q in calls),'G treatment requires exactly two energy endpoints and no interval energy polling')
        runs.append(dict(dataset_id=c.DATASETS[0],cohort=r['cohort'],model=model,batch_size=batch,repeat_index=r['repeat_index'],run_id=raw['run_id'],checkpoint_sha256=f['checkpoint_sha256'],processed_images=300,
                         energy_j_per_image=e['energy_j']/300,pipeline_ms_per_image=s['wall_clock_measured_duration_s']*1000/300,inference_file=r['inference_json'],energy_file=r['outcome_json']))
    rows=[]
    for model in plan['development_models']:
        for batch in (1,2,4):
            rr=sorted([r for r in runs if (r['model'],r['batch_size'])==(model,batch)],key=lambda r:r['repeat_index']);f=features[model,batch]
            c.require(len(rr)==3 and [r['repeat_index'] for r in rr]==[1,2,3] and len({r['cohort'] for r in rr})==1,'Missing/reused/mixed cohort repeats')
            targets={}
            for key in (c.ENERGY,c.TIME):
                vals=[r[key] for r in rr];targets[key]=dict(mean=st.mean(vals),values=vals,sample_sd=st.stdev(vals),sample_cv_percent=100*st.stdev(vals)/st.mean(vals),n=3)
            targets[c.QUOTIENT]=dict(mean=targets[c.ENERGY]['mean']/(targets[c.TIME]['mean']/1000),meaning='Statistical counter/pipeline quotient,not calibrated physical power')
            rows.append(dict(condition_id=f'{c.DATASETS[0]}::{model}:batch={batch}',dataset_id=c.DATASETS[0],model=model,batch_size=batch,role='development32',family_group=plan['family_groups'][model],cohort=rr[0]['cohort'],checkpoint_sha256=f['checkpoint_sha256'],
                             repeat_run_ids=[r['run_id'] for r in rr],features=f['v6_features'],v6_features=f['v6_features'],new_features=f['new_features'],targets=targets,original_source_files=[r['inference_file'] for r in rr],source_domain='G NVML counter;300 images;three repeats;retained inter-session drift'))
    rows=sorted(rows,key=lambda x:x['condition_id']);validate_rows(rows,c.DATASETS[0])
    for version in ['v9-dev32-intel-g-long-v1-20261107','v9-g-short12000-dev32-modeling-v1-20261107']:
        for name in ['seal.json','model-seal.json','final-models.json']:
            p=c.ROOT/'artifacts/analysis'/version/name;sources[str(p.relative_to(c.ROOT))]=c.sha(p)
    for p in [c.ROOT/'artifacts/registrations/v9-local-blind8-v2-20261107/seal.json',c.ROOT/'artifacts/registrations/v9-local-blind8-v2-20261107/forecast-lock.json',c.ROOT/'artifacts/analysis/v9-local-blind8-v2-20261107/predictions.json']:
        sources[str(p.relative_to(c.ROOT))]=c.sha(p)
    return rows,runs,sources
