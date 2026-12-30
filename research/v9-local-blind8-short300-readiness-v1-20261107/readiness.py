"""Owner-terminal runtime-only readiness after the complete80 forecast lock."""
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime,UTC
from pathlib import Path
from types import SimpleNamespace
import argparse,importlib.util,json,signal,sys

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;VERSION=HERE.name
REG=ROOT/'artifacts/registrations'/VERSION;RESULTS=ROOT/'artifacts/results'/VERSION;MODULE='research.'+VERSION+'.readiness'
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106'
sys.path[:0]=[str(BASE),str(ROOT/'src'),str(ROOT/'scripts')]
import campaign as original
from common import PREP,HOLD,read,save,sha,require,verify_files
from prospective_v6_input_adapter_v2 import bind
def load(name,p):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
FREG=ROOT/'artifacts/registrations/v9-local-blind8-short300-v1-20261107'
FOUT=ROOT/'artifacts/analysis/v9-local-blind8-short300-v1-20261107'
DATASETS=('intel','g_short','g_long')

def forecast_check():
    seal=read(FREG/'seal.json');verify_files(seal['files'])
    lock=read(FREG/'forecast-lock.json');predictions=read(FOUT/'predictions.json')
    require(lock['conditions']==len(predictions)==80 and lock['predictions_sha256']==sha(FOUT/'predictions.json'),'Complete80 frozen forecasts required')
    require({(r['dataset'],r['model'],r['batch_size']) for r in predictions}=={(ds,m,b) for ds in DATASETS for m in HOLD for b in ([8,16,32,64] if ds=='g_long' else [1,2,4])},'Forecast grid differs')
    require(all(r['actual_j_per_image'] is None for r in predictions),'Forecast actuals must stay null')

def register():
    require(not REG.exists(),'Preserve existing readiness registration')
    forecast_check();original.check()
    identities={r['model']:r for r in read(original.DATA/'model-identities.json')['models'] if r['model'] in HOLD}
    require(set(identities)==set(HOLD),'Eight fixed identities required')
    cps={m:dict(path=r['checkpoint_path'],sha256=r['checkpoint_sha256']) for m,r in identities.items()}
    reference=deepcopy(read(PREP/'checkpoint-reference.json'))
    reference['checkpoints']=[dict(sha256=cps[m]['sha256'],training_metadata=dict(model_name=m)) for m in HOLD]
    scheduler=load('blind_ready_original_scheduler',BASE/'prepare.py');plans={}
    for ds in DATASETS:
        p=deepcopy(original.check(ds,'main'));n=128 if ds=='g_long' else 8 if ds=='g_short' else 300
        p.update(version=VERSION,dataset=ds,stage='readiness',models=list(HOLD),checkpoints=cps,
                 group=ds,base_dataset=ds,panel_images=p['workload']['panel_images'],measured_images=n,
                 forecast_lock_sha256=sha(FREG/'forecast-lock.json'),forecast_seal_sha256=sha(FREG/'seal.json'),
                 binding_sha256=sha(PREP/'bindings'/f'{ds}.json'),energy_labels_produced=False,
                 result_directory=str((RESULTS/ds).relative_to(ROOT)))
        p['runtime']['checkpoint_audit']=str((REG/'checkpoint-reference.json').relative_to(ROOT))
        p['workload'].update(models=list(HOLD),measured_images=n,panel_cycles=n//p['panel_images'],repeats=1)
        p['schedule']=scheduler.schedule(HOLD,p['workload']['batch_sizes'],p['workload'],1)
        for job in p['schedule']:job['checkpoint_sha256']=cps[job['model']]['sha256']
        plans[ds]=p
    files={**read(PREP/'inputs.json')}
    paths=[*HERE.glob('*.py'),*HERE.glob('*.md'),FREG/'seal.json',FREG/'forecast-lock.json',FOUT/'verification.json',
           ROOT/'scripts/prospective_v6_local_readiness_v2.py',ROOT/'scripts/prospective_v6_input_adapter_v2.py',
           BASE/'runtime.py',BASE/'prepare.py',BASE/'campaign.py',PREP/'seal.json',*[PREP/'bindings'/f'{ds}.json' for ds in DATASETS]]
    files.update({str(p.relative_to(ROOT)):sha(p) for p in paths});files.update({cp['path']:cp['sha256'] for cp in cps.values()});verify_files(files)
    REG.mkdir(parents=True);save(REG/'checkpoint-reference.json',reference)
    for ds,p in plans.items():save(REG/'plans'/f'{ds}.json',p)
    save(REG/'inputs.json',files)
    save(REG/'seal.json',dict(version=VERSION,files={str(p.relative_to(REG)):sha(p) for p in REG.rglob('*') if p.is_file()}))
    return check()

def check(dataset=None):
    forecast_check();original.check();seal=read(REG/'seal.json');require(seal['version']==VERSION,'Wrong readiness version')
    for n,h in seal['files'].items():require(sha(REG/n)==h,'Readiness registration changed')
    verify_files(read(REG/'inputs.json'))
    for ds in DATASETS:
        p=read(REG/'plans'/f'{ds}.json');expected=32 if ds=='g_long' else 24
        require(p['version']==VERSION and p['dataset']==ds and p['stage']=='readiness' and tuple(p['models'])==HOLD
                and len(p['schedule'])==expected and p['energy_labels_produced'] is False,'Wrong readiness grid')
        require(p['forecast_lock_sha256']==sha(FREG/'forecast-lock.json') and p['forecast_seal_sha256']==sha(FREG/'seal.json')
                and p['binding_sha256']==sha(PREP/'bindings'/f'{ds}.json'),'Forecast/binding linkage changed')
        require({(e['model'],e['batch_size']) for e in p['schedule']}=={(m,b) for m in HOLD for b in p['workload']['batch_sizes']}
                and all(e['iterations']*e['batch_size']==p['measured_images'] and e['warmup']*e['batch_size']==p['workload']['warmup_images'] for e in p['schedule']),'Readiness work differs')
    if dataset:
        require(dataset in DATASETS,'Unknown/Pi dataset');return read(REG/'plans'/f'{dataset}.json')
    return dict(status='verified_runtime_readiness_files_only',cells=dict(intel=24,g_short=24,g_long=32),energy_labels=False,actual_device_jobs=0)

def strict_loader(path,*,device,root=ROOT):
    require(Path(root).resolve()==ROOT,'Wrong checkpoint root')
    frozen=load('blind_ready_frozen_loader',BASE/'runtime.py')
    return bind(frozen.load_checkpoint,DEV=HOLD)(path,device=device,allowed=HOLD)

def adapted_acquire(plan):
    import prospective_v6_local_readiness_v2 as legacy
    from energy_benchmark.benchmark.prospective_v6_campaign import fp32_policy
    def base_check(root,ds):
        require(Path(root).resolve()==ROOT and ds==plan['dataset'],'Wrong readiness target');return plan
    def bound_read(path):
        require(Path(path)==PREP/'target_bindings'/f"{plan['dataset']}.json",'Unexpected legacy binding path')
        return read(PREP/'bindings'/f"{plan['dataset']}.json")
    proxy=SimpleNamespace(check=base_check,REGISTRATION=PREP.relative_to(ROOT),fp32_policy=fp32_policy)
    return bind(legacy.acquire,main=proxy,read=bound_read,load_checkpoint=strict_loader,VERSION=VERSION)

def run(ds,*,applications_closed=False,launch=None,capture=None,capability=None):
    require(applications_closed is True,'Owner --run --applications-closed required')
    p=check(ds);claimpath=REG/'claims'/f'{ds}.json';folder=RESULTS/ds
    require(not claimpath.exists() and not folder.exists(),'Already claimed; no retry/resume/replacement')
    if capture is None:original.bound(ds)
    else:original.bound(ds,capture=capture)
    if capability is None:
        from energy_benchmark.benchmark.prospective_v6_campaign import source_capability_check
        capability=lambda p:source_capability_check(p,ROOT)
    endpoint=capability(p);endpoint=asdict(endpoint) if hasattr(endpoint,'__dataclass_fields__') else endpoint
    capfile=REG/'capabilities'/f'{ds}.json';save(capfile,dict(dataset=ds,outside_workload=True,raw_endpoint=endpoint,energy_delta_or_label=None,binding_sha256=p['binding_sha256']))
    claim=dict(version=VERSION,dataset=ds,stage='readiness',applications_closed=True,claimed_at_utc=datetime.now(UTC).isoformat(),
        plan_sha256=sha(REG/'plans'/f'{ds}.json'),registration_seal_sha256=sha(REG/'seal.json'),forecast_lock_sha256=p['forecast_lock_sha256'],
        binding_sha256=p['binding_sha256'],source_capability_file=str(capfile.relative_to(ROOT)),source_capability_sha256=sha(capfile))
    save(claimpath,claim)
    if launch is None:
        from energy_benchmark.benchmark.observer_pilot import launch_worker
        launch=launch_worker
    def interrupted(signum,frame):raise KeyboardInterrupt('Stop owned worker; preserve partial readiness')
    previous=signal.signal(signal.SIGTERM,interrupted)
    try:return bind(original.dispatch,VERSION=VERSION,MODULE=MODULE)(p,folder,sha(claimpath),launch=launch)
    finally:signal.signal(signal.SIGTERM,previous)

def worker(path,*,capture=None,acquisition=None):
    path=Path(path).resolve();job=read(path);ds=job['dataset'];p=check(ds);entry=job['entry'];cp=REG/'claims'/f'{ds}.json';claim=read(cp)
    require(job['stage']=='readiness' and entry in p['schedule'] and path==(RESULTS/ds/f"attempt_{entry['sequence_index']:03d}"/'job.json').resolve(),'Wrong worker/path')
    require(claim['version']==VERSION and claim['dataset']==ds and claim['applications_closed'] is True and claim['stage']=='readiness','Missing owner claim')
    require(job['claim_sha256']==sha(cp) and claim['plan_sha256']==sha(REG/'plans'/f'{ds}.json') and claim['registration_seal_sha256']==sha(REG/'seal.json')
            and claim['forecast_lock_sha256']==sha(FREG/'forecast-lock.json') and claim['binding_sha256']==p['binding_sha256'],'Worker/forecast/registration linkage differs')
    require(sha(ROOT/claim['source_capability_file'])==claim['source_capability_sha256'],'Capability evidence changed')
    expected_env=ROOT/('.venv' if ds=='intel' else '.venv-cuda');require(Path(sys.prefix).resolve()==expected_env.resolve(),'Wrong native environment')
    bound=original.bound(ds) if capture is None else original.bound(ds,capture=capture)
    save(path.parent/'worker-claim.json',dict(entry=entry,claim_sha256=sha(cp),registration_seal_sha256=sha(REG/'seal.json')))
    save(path.parent/'environment.json',dict(outside_measured_interval=True,environment=bound['environment'],binding_sha256=p['binding_sha256']))
    return (acquisition or adapted_acquire(p))(p,entry,path.parent,ROOT)

def audit(ds):
    p=check(ds);folder=RESULTS/ds;cp=REG/'claims'/f'{ds}.json';claim=read(cp);summary=read(folder/'summary.json')
    target=REG/'receipts'/f'{ds}.json';require(not target.exists(),'Preserve existing readiness receipt')
    require(summary['version']==VERSION and summary['dataset']==ds and summary['stage']=='readiness' and summary['status']=='completed'
            and summary['completed_count']==len(summary['attempts'])==len(p['schedule']) and summary['failed_count']==summary['not_attempted_count']==0,'Complete readiness grid required')
    require(summary['claim_sha256']==sha(cp) and claim['applications_closed'] is True and claim['forecast_lock_sha256']==sha(FREG/'forecast-lock.json')
            and claim['plan_sha256']==sha(REG/'plans'/f'{ds}.json') and claim['registration_seal_sha256']==sha(REG/'seal.json'),'Claim/forecast differs')
    cap=read(ROOT/claim['source_capability_file']);require(sha(ROOT/claim['source_capability_file'])==claim['source_capability_sha256']
        and cap['energy_delta_or_label'] is None and cap['outside_workload'] is True and cap['binding_sha256']==p['binding_sha256'],'Wrong capability scope/linkage')
    rawcap=cap['raw_endpoint'];require(rawcap['read_before_ns']<=rawcap['read_after_ns'],'Bad capability timestamps')
    binding=read(PREP/'bindings'/f'{ds}.json')
    if ds=='intel':require(rawcap['domain']=='package-0' and 0<=rawcap['energy_uj']<rawcap['max_energy_range_uj'],'Bad RAPL capability')
    else:require(type(rawcap['energy_mj']) is int and rawcap['energy_mj']>=0 and rawcap['device_uuid']==binding['environment']['gpu_identity']['uuid']
                 and rawcap['driver_version']==binding['environment']['gpu_identity']['driver'],'Bad GPU capability')
    frozen=load('blind_ready_result_validator',BASE/'runtime.py');numeric=load('blind_ready_numeric',ROOT/'research/v8-40cnn-local-review-v1-20261106/audit_intel_main.py')
    ids=set();cells=[]
    for stored,entry in zip(summary['attempts'],p['schedule'],strict=True):
        f=folder/f"attempt_{entry['sequence_index']:03d}";o=read(f/'outcome.json')
        require(stored['status']=='completed' and all(stored[k]==v for k,v in entry.items()) and stored['outcome']==o and o['entry']==entry and o['status']=='completed','Ordered runtime outcome differs')
        require(read(f/'job.json')==dict(dataset=ds,stage='readiness',entry=entry,claim_sha256=sha(cp)),'Job differs')
        require(read(f/'worker-claim.json')==dict(entry=entry,claim_sha256=sha(cp),registration_seal_sha256=sha(REG/'seal.json')),'Worker claim differs')
        require(read(f/'environment.json')==dict(outside_measured_interval=True,environment=binding['environment'],binding_sha256=p['binding_sha256']),'Target environment differs')
        verify_files(o['raw_files']);jp=(ROOT/o['inference_json']).resolve();csvp=(ROOT/o['inference_csv']).resolve()
        require(jp.parent==f and csvp==jp.with_suffix('.csv'),'Runtime raw outside worker')
        raw=read(jp);frozen.validate_result(p,entry,raw)
        require('energy' not in raw and 'energy' not in o and raw['run_id'] not in ids,'No energy label/duplicate permitted in readiness');ids.add(raw['run_id'])
        require(datetime.fromisoformat(raw['started_at_utc'])>=datetime.fromisoformat(claim['claimed_at_utc']),'Preclaim inference')
        require(raw['runtime_metadata']['config']==dict(batch_size=entry['batch_size'],warmup=entry['warmup'],iterations=entry['iterations'],threads=4,device='cpu' if ds=='intel' else 'cuda',environment_label=VERSION+'-'+ds),'Runtime config differs')
        require(raw['dataset']['manifest_sha256']==sha(ROOT/p['runtime']['manifest']),'Manifest differs')
        numeric.check_csv(raw,csvp)
        if ds!='intel':
            memory=o['memory_after'];require(type(memory['peak_tensor_allocated_bytes']) is int and memory['peak_tensor_allocated_bytes']>0
                and memory['peak_allocator_reserved_bytes']>=memory['peak_tensor_allocated_bytes'],'Invalid memory peak')
        cells.append(dict(model=entry['model'],batch_size=entry['batch_size'],run_id=raw['run_id'],status='completed'))
    hashes={str(path.relative_to(ROOT)):sha(path) for path in folder.rglob('*') if path.is_file()}
    hashes.update({str(path.relative_to(ROOT)):sha(path) for path in [cp,REG/'seal.json',REG/'plans'/f'{ds}.json',ROOT/claim['source_capability_file']]})
    save(target,dict(version=VERSION,dataset=ds,status='accepted_runtime_readiness_only',cells=cells,raw_hashes=hashes,forecast_lock_sha256=sha(FREG/'forecast-lock.json'),energy_labels=False,review_flags=[]))
    return dict(status='accepted_runtime_readiness_only',dataset=ds,conditions=len(cells),energy_labels=False,receipt=str(target))

def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);m=parser.add_mutually_exclusive_group()
    m.add_argument('--register',action='store_true');m.add_argument('--run',action='store_true');m.add_argument('--audit',action='store_true');m.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--dataset',choices=DATASETS);parser.add_argument('--applications-closed',action='store_true');a=parser.parse_args(argv)
    if a.run!=a.applications_closed:parser.error('Owner --run requires --applications-closed')
    if (a.run or a.audit) and not a.dataset:parser.error('Select one dataset')
    if a.worker and a.dataset:parser.error('Worker dataset comes from claimed job')
    r=register() if a.register else run(a.dataset,applications_closed=True) if a.run else audit(a.dataset) if a.audit else worker(a.worker) if a.worker else check(a.dataset)
    print(json.dumps(r,indent=2));return 1 if a.run and r['status']!='completed' else 0
if __name__=='__main__':raise SystemExit(cli())
