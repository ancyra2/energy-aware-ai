"""One actual observation per condition, not three copied repeats."""
import math
import core as c
SOURCE=c.ROOT/'artifacts/analysis/v9-g-short12000-single-pass-v1-20261107'
AUDIT=c.ROOT/'artifacts/analysis/v9-g-smallbatch12000-dev32-v1-20261107/round1'

def validate_rows(rows,dataset):
    plan=c.read(c.PLAN)
    c.require(dataset==c.DATASETS[0] and len(rows)==96,'Complete separate96-condition SHORT grid required')
    c.require({(r['model'],r['batch_size']) for r in rows}=={(m,b) for m in plan['development_models'] for b in (1,2,4)},'Exact32-DEV/small-batch grid required')
    c.require(len({r['condition_id'] for r in rows})==96,'Duplicate condition')
    ids=[]
    for r in rows:
        c.require(r['dataset_id']==dataset and r['role']=='development32' and r['family_group']==plan['family_groups'][r['model']],'Role/protocol/family differs')
        c.require(len(r['repeat_run_ids'])==1,'Exactly one genuine run per condition; no duplication')
        ids.extend(r['repeat_run_ids'])
        for key in (c.ENERGY,c.TIME):
            t=r['targets'][key]
            c.require(len(t['values'])==1 and type(t['mean']) in (int,float) and math.isfinite(t['mean']) and t['mean']>0
                      and t['values']==[t['mean']] and t['sample_sd'] is None and t['sample_cv_percent'] is None,
                      'Single observation must retain null SD/CV')
        c.require(math.isclose(r['targets'][c.QUOTIENT]['mean'],r['targets'][c.ENERGY]['mean']/(r['targets'][c.TIME]['mean']/1000),rel_tol=1e-12),'Quotient differs')
    c.require(len(set(ids))==96,'Raw observation duplicated')

def adapt():
    c.require((c.REG/'design-lock.json').is_file(),'Lock design before target adaptation')
    sources={}
    def read(path):
        sources[str(path.relative_to(c.ROOT))]=c.sha(path);return c.read(path)
    adoption=read(SOURCE/'adoption.json');read(SOURCE/'seal.json')
    c.require(adoption['status']=='adopted_single_pass_development_dataset' and adoption['repeats_per_condition']==1,'Owner-adopted one-pass dataset required')
    saved=read(SOURCE/'dataset.json');audit=read(AUDIT/'audit.json')
    c.require(audit['status']=='verified_round_for_separate_12000_dataset' and not audit['review_flags'],'Raw audit required')
    for name,h in read(AUDIT/'seal.json')['files'].items():
        c.require(c.sha(c.ROOT/name)==h,'Raw evidence drift');sources[name]=h
    rows=[];runs=[]
    for r in saved:
        inf=read(c.ROOT/r['inference_file']);o=read(c.ROOT/r['outcome_file']);e=o['energy'];stats=inf['statistics']
        c.require(r['dataset_id']==c.DATASETS[0] and r['repeats']==len(r['run_ids'])==1,'Wrong adopted identity')
        c.require(e['processed_images']==stats['measured_images']==r['measured_images']==12000,'Wrong denominator')
        c.require(inf['run_id']==r['run_ids'][0] and inf['runtime_metadata']['checkpoint_sha256']==r['checkpoint_sha256'],'Raw identity differs')
        energy=(e['end']['energy_mj']-e['start']['energy_mj'])/1000/12000
        timing=stats['wall_clock_measured_duration_s']*1000/12000
        c.require(math.isclose(energy,r['targets'][c.ENERGY]['value'],rel_tol=1e-12)
                  and math.isclose(timing,r['targets'][c.TIME]['value'],rel_tol=1e-12),'Raw normalization differs')
        targets={}
        for key,value in [(c.ENERGY,energy),(c.TIME,timing)]:
            targets[key]=dict(mean=value,values=[value],sample_sd=None,sample_cv_percent=None,
                              n=1,meaning='Observed single-run value; mean is an internal compatibility key, not three-repeat averaging')
        targets[c.QUOTIENT]=dict(mean=energy/(timing/1000),meaning='Statistical counter/pipeline quotient,not calibrated power')
        rows.append(dict(condition_id=r['condition_id'],dataset_id=c.DATASETS[0],model=r['model'],batch_size=r['batch_size'],
                         role='development32',family_group=r['family_group'],checkpoint_sha256=r['checkpoint_sha256'],
                         repeat_run_ids=r['run_ids'],features=r['v6_features'],v6_features=r['v6_features'],new_features=r['new_features'],
                         targets=targets,original_source_files=[r['inference_file']],source_domain='G NVML device counter;12000 images;single pass'))
        runs.append(dict(dataset_id=c.DATASETS[0],model=r['model'],batch_size=r['batch_size'],repeat_index=1,run_id=r['run_ids'][0],
                         checkpoint_sha256=r['checkpoint_sha256'],processed_images=12000,energy_j_per_image=energy,pipeline_ms_per_image=timing,
                         inference_file=r['inference_file'],energy_file=r['outcome_file']))
    rows=sorted(rows,key=lambda x:x['condition_id']);validate_rows(rows,c.DATASETS[0])
    for name in ['seal.json','model-seal.json','final-models.json']:
        p=c.ROOT/'artifacts/analysis/v9-dev32-intel-g-long-v1-20261107'/name;sources[str(p.relative_to(c.ROOT))]=c.sha(p)
    return rows,runs,sources
