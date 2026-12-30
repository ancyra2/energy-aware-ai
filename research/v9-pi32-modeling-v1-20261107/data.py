"""Audited old26 plus newly acquired6 Pi conditional estimates only."""
import math,statistics as st
from pathlib import Path
import core as c
ASSETS=c.ROOT/'artifacts/analysis/v9-pi-direct-preparation-v1-20261107'
MAIN=c.ROOT/'artifacts/analysis/v9-pi-direct-v1-20261107/main'

def validate_rows(rows,dataset):
    p=c.read(c.PLAN);c.require(dataset=='pi' and len(rows)==96 and {(r['model'],r['batch_size']) for r in rows}=={(m,b) for m in p['development_models'] for b in (1,2,4)},'Exact32-DEV Pi grid')
    ids=[]
    for r in rows:
        c.require(r['dataset_id']=='pi' and r['role']=='development32' and r['family_group']==p['family_groups'][r['model']],'Pi roles/families differ')
        c.require(len(r['repeat_run_ids'])==len(set(r['repeat_run_ids']))==3,'Three genuine Pi repeats required');ids.extend(r['repeat_run_ids'])
        for key in (c.ENERGY,c.TIME):
            t=r['targets'][key];values=t['values'];c.require(len(values)==3 and all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in values),'Three positive finite values')
            for actual,expected in [(t['mean'],st.mean(values)),(t['sample_sd'],st.stdev(values)),(t['sample_cv_percent'],100*st.stdev(values)/st.mean(values))]:c.require(actual is not None and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-14),'Pi repeat summaries differ')
        c.require(math.isclose(r['targets'][c.QUOTIENT]['mean'],r['targets'][c.ENERGY]['mean']/(r['targets'][c.TIME]['mean']/1000),rel_tol=1e-12),'Statistical quotient mismatch')
    c.require(len(ids)==len(set(ids))==288,'No repeated/cross-protocol raw IDs')

def adapt():
    c.require((c.REG/'design-lock.json').is_file(),'Lock Pi modeling design first');sources={}
    for directory in (ASSETS,MAIN):
        seal=c.read(directory/'seal.json');c.verify_hashes(seal['files']);sources.update(seal['files']);sources[str((directory/'seal.json').relative_to(c.ROOT))]=c.sha(directory/'seal.json')
    old=c.read(ASSETS/'old26-runs.json');new=c.read(MAIN/'audit.json');c.require(len(old)==234 and new['completed_runs']==54 and new['status']=='verified_pi_conditional_estimate_stage','Audited26+6 source required')
    features={(r['model'],r['batch_size']):r for r in c.read(c.FEATURE/'development-model-batch.json')};plan=c.read(c.PLAN);runs=[]
    for r in [*old,*new['runs']]:
        inf=c.read(c.ROOT/r['inference_file']);estimate=c.read(c.ROOT/r['energy_file']);f=features[r['model'],r['batch_size']]
        c.require(inf['run_id']==r['run_id'] and inf['runtime_metadata']['checkpoint_sha256']==r['checkpoint_sha256']==f['checkpoint_sha256'],'Pi checkpoint/identity mismatch')
        c.require(inf['statistics']['measured_images']==estimate['window']['measured_images']==300 and estimate['source_kind']=='model_estimate' and estimate['local_physical_validation'] is False,'Pi300 conditional estimate source required')
        energy=estimate['metrics']['estimated_total_energy_j']/300;time=inf['statistics']['wall_clock_measured_duration_s']*1000/300
        c.require(math.isclose(energy,r['energy_j_per_image'],rel_tol=1e-11),'Recorded Pi normalization mismatch')
        runs.append(dict(dataset_id='pi',model=r['model'],batch_size=r['batch_size'],repeat_index=r['repeat_index'],run_id=r['run_id'],checkpoint_sha256=r['checkpoint_sha256'],
            processed_images=300,energy_j_per_image=energy,pipeline_ms_per_image=time,inference_file=r['inference_file'],energy_file=r['energy_file']))
    rows=[]
    for model in plan['development_models']:
        for batch in (1,2,4):
            rr=sorted([r for r in runs if (r['model'],r['batch_size'])==(model,batch)],key=lambda r:r['repeat_index']);c.require(len(rr)==3 and [r['repeat_index'] for r in rr]==[1,2,3],'Missing/reused Pi repeats')
            f=features[model,batch];targets={}
            for key in (c.ENERGY,c.TIME):
                values=[r[key] for r in rr];targets[key]=dict(mean=st.mean(values),values=values,sample_sd=st.stdev(values),sample_cv_percent=100*st.stdev(values)/st.mean(values))
            targets[c.QUOTIENT]=dict(mean=targets[c.ENERGY]['mean']/(targets[c.TIME]['mean']/1000),meaning='Estimator-energy/pipeline statistical quotient;not calibrated physical power')
            rows.append(dict(condition_id=f'pi::{model}:batch={batch}',dataset_id='pi',model=model,batch_size=batch,role='development32',family_group=plan['family_groups'][model],
                checkpoint_sha256=f['checkpoint_sha256'],repeat_run_ids=[r['run_id'] for r in rr],features=f['v6_features'],v6_features=f['v6_features'],new_features=f['new_features'],targets=targets,
                original_source_files=[r['inference_file'] for r in rr],source_domain='PowerJoular conditional software estimate;nominal write time'))
    rows=sorted(rows,key=lambda r:r['condition_id']);validate_rows(rows,'pi');return rows,runs,sources
