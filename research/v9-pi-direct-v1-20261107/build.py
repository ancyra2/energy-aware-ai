"""Laptop file-only portable assets builder;no Pi process or model inference."""
from copy import deepcopy
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import support as s
sys.path[:0]=[str(s.BASE),str(s.ROOT/'src'),str(s.ROOT/'scripts')]

def build():
    s.require(not s.ASSETS.exists(),'Preserve previous portable assets')
    base=s.ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106';original=s.read(base/'preparation/plans/pi-main.json')
    identities=s.read(base/'model-identities.json');models=[r for r in identities['models'] if r['model'] in s.DEV+s.HOLD]
    s.require(len(models)==14,'Fixed14 checkpoint metadata required');paths=set()
    def add(p):
        p=Path(p);s.require(p.is_file() and not p.is_symlink(),'Regular support file required:'+str(p));paths.add(p)
    add(s.ROOT/'configs/powerjoular.lock.json');add(s.ROOT/'artifacts/tools/powerjoular/1.1.1/powerjoular')
    dep=s.ROOT/'artifacts/preparation/v6-prospective-deps-v1-20261104'
    for p in dep.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:add(p)
    oldreg=s.ROOT/'artifacts/analysis/v6-prospective-preparation-v1-20261104/registration.json';add(oldreg)
    timm=s.read(oldreg)['timm_source_hashes'];s.verify(timm)
    for path in (s.ROOT/original['runtime']['manifest'],s.ROOT/original['runtime']['binding'],s.ROOT/'docs/analysis/pi5-v4-prospective-plan-20261014/environment.json'):add(path)
    for filename in ('development-model-batch.json','holdout-static-model-batch.json','verification-seal.json'):
        add(s.ROOT/'artifacts/analysis/v8-static-coverage-v2-20261107'/filename)
    add(base/'modeling32-plan.json');add(base/'model-identities.json')
    v7=s.ROOT/'artifacts/analysis/v7-energy-v1-20261104';seal=s.read(v7/'seal.json');sourcefile=v7/'runs.json'
    s.require(s.sha(sourcefile)==seal['files'][str(sourcefile.relative_to(s.ROOT))],'Old26 Pi source index changed')
    sourcehashes=s.read(v7/'source-hashes.json');old=[r for r in s.read(sourcefile) if r['dataset']=='pi'];s.require(len(old)==234 and len({r['model'] for r in old})==26,'Exact old26 Pi records')
    runs=[];auditor=s.load('pi_v9_old_raw_replay',s.HERE/'audit.py')
    for r in old:
        jp=s.ROOT/r['inference_file'];ep=s.ROOT/r['energy_file']
        for p in (jp,ep):s.require(s.sha(p)==sourcehashes[str(p.relative_to(s.ROOT))],'Old Pi audited source drift')
        summary,estimate,recorded,window=auditor.replay(ep.parent)
        raw=s.read(jp);s.require(raw['run_id']==r['run_id'] and raw['runtime_metadata']['checkpoint_sha256']==r['checkpoint_sha256'] and raw['statistics']['measured_images']==300,'Old Pi identity/work differs')
        s.require(s.close(estimate['metrics']['estimated_total_energy_j']/300,r['energy_j_per_image']),'Old Pi source normalization differs')
        runs.append(dict(model=r['model'],batch_size=r['batch_size'],repeat_index=r['repeat_index'],run_id=r['run_id'],checkpoint_sha256=r['checkpoint_sha256'],processed_images=300,
            energy_j_per_image=r['energy_j_per_image'],pipeline_ms_per_image=raw['statistics']['wall_clock_measured_duration_s']*1000/300,inference_file=r['inference_file'],energy_file=r['energy_file']))
        for p in ep.parent.rglob('*'):
            if p.is_file():add(p)
    # Sources pinned independently of Git and without laptop-only registrations.
    for p in (s.ROOT/'src').rglob('*.py'):
        if p.name not in ('v7_energy.py','nvidia_collector.py','nvidia_interval.py'):add(p)
    for p in [*s.HERE.glob('*.py'),*s.HERE.glob('*.md'),*list((s.ROOT/'research'/s.MVERSION).glob('*.py')),*list((s.ROOT/'research'/s.MVERSION).glob('*.md')),
        *[s.BASE/n for n in ('common.py','runtime.py','campaign.py','prepare.py')],s.ROOT/'research/v8-energy-v1-20261106/models.py',
        s.ROOT/'research/v8-operator-aware-v1-20261105/modeling.py',s.ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py',
        s.ROOT/'scripts/prospective_v6_input_adapter_v2.py',s.ROOT/'scripts/audit_v6_intel_prospective_v1.py']:add(p)
    scheduler=s.load('pi_v9_original_rotated_scheduler',s.BASE/'prepare.py');cps={r['model']:dict(path=r['checkpoint_path'],sha256=r['checkpoint_sha256']) for r in models}
    for stage,names in [('main',s.DEV),('test',s.HOLD)]:
        p=deepcopy(original);p.update(version=s.VERSION,stage=stage,models=list(names),checkpoints={n:cps[n] for n in names},readiness_performed=False,
            readiness_policy='omitted_by_explicit_owner_instruction',holdout_execution_allowed=stage=='test',result_directory=str((s.RESULTS/stage).relative_to(s.ROOT)))
        p['workload']['models']=list(names);p['runtime']['checkpoint_audit']=str((s.ASSETS/'checkpoint-reference.json').relative_to(s.ROOT))
        p['schedule']=scheduler.schedule(names,(1,2,4),p['workload'],3)
        for e in p['schedule']:e['checkpoint_sha256']=cps[e['model']]['sha256']
        s.save(s.ASSETS/'plans'/f'{stage}.json',p)
    config=s.read(s.ROOT/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json')['runs'][0]['config_json']
    s.save(s.ASSETS/'historical-config.json',{'runs':[{'config_json':config}]})
    s.save(s.ASSETS/'identities.json',{'models':models});s.save(s.ASSETS/'old26-runs.json',runs)
    s.save(s.ASSETS/'environment-reference.json',s.read(s.ROOT/'docs/analysis/pi5-v4-prospective-plan-20261014/environment.json'))
    reference=deepcopy(s.read(base/'preparation/checkpoint-reference.json'));reference['checkpoints']=[dict(sha256=r['checkpoint_sha256'],training_metadata=dict(model_name=r['model'])) for r in models]
    s.save(s.ASSETS/'checkpoint-reference.json',reference)
    s.save(s.ASSETS/'provenance.json',dict(old26_index_sha256=s.sha(sourcefile),old26_raw_replayed=234,checkpoint14_owner_supplied=True,
        classification_weights_or_images_included=False,prior_local_architecture_costs_exposed=True,native_hardware_jobs=0))
    paths.update(p for p in s.ASSETS.rglob('*') if p.is_file());s.save(s.ASSETS/'seal.json',dict(version=s.VERSION,files={str(p.relative_to(s.ROOT)):s.sha(p) for p in sorted(paths)}))
    return s.check_assets()
if __name__=='__main__':print(json.dumps(build(),indent=2))
