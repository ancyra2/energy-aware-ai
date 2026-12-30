"""Owner Pi54 development then72 independent-cost tests;no readiness campaign."""
from pathlib import Path
from datetime import datetime,UTC
from copy import deepcopy
import argparse,json,signal,sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import support as s
ROOT=s.ROOT;VERSION=s.VERSION;MODULE='research.'+VERSION+'.campaign'
sys.path[:0]=[str(s.BASE),str(ROOT/'src'),str(ROOT/'scripts')]
from prospective_v6_input_adapter_v2 import bind,real_data_adapter

def check(stage=None):
    s.require(stage is None or stage in ('main','test'),'Only fixed Pi main/test stages')
    s.check_assets()
    for r in s.read(s.ASSETS/'identities.json')['models']:
        s.require(s.sha(ROOT/r['checkpoint_path'])==r['checkpoint_sha256'],'Place the exact supplied14 checkpoints at registered paths:'+r['model'])
    if (s.REG/'seal.json').exists():
        seal=s.read(s.REG/'seal.json')
        s.require(seal['asset_seal_sha256']==s.sha(s.ASSETS/'seal.json'),'Native registration asset linkage changed')
        for n,h in seal['files'].items():s.require(s.sha(s.REG/n)==h,'Native registration changed:'+n)
    return s.read(s.ASSETS/'plans'/f'{stage}.json') if stage else dict(status='verified_pi_files_only',development_jobs=54,test_jobs=72,readiness_jobs=0,hardware_runs=0)

def environment():
    from energy_benchmark.benchmark import prospective_v6_campaign as old
    from energy_benchmark.benchmark import environment as env
    actual=old.target_environment('pi',ROOT);expected=s.read(s.ASSETS/'environment-reference.json');current=deepcopy(actual['pi_snapshot'])
    s.require(Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(),'Use existing native Pi CPU .venv')
    requested=current['signature']['python_executable']['requested_path']
    s.require(Path(requested).absolute()==(ROOT/'.venv/bin/python').absolute(),'Unexpected native interpreter path')
    # Checkout relocation only;binary hash,resolved interpreter and all hardware,
    # kernel,packages,governors and observer identities still compare exactly.
    current['signature']['python_executable']['requested_path']=expected['signature']['python_executable']['requested_path']
    current['signature_sha256']=env._digest(current['signature']);env.assert_environment_unchanged(expected,current)
    s.require(all(v is None for v in actual['runtime_environment'].values()),'Unregistered runtime override')
    return actual

def bound(*,capture=environment):
    actual=capture();path=s.REG/'target.json'
    if not path.exists():
        s.require(not s.REG.exists(),'Preserve partial native registration');s.REG.mkdir(parents=True)
        s.save(path,dict(version=VERSION,environment=actual,asset_seal_sha256=s.sha(s.ASSETS/'seal.json'),readiness_performed=False,
            root_relocation_policy='Only Python requested checkout prefix canonicalized;all other stable signature fields exact'))
        s.save(s.REG/'seal.json',dict(version=VERSION,asset_seal_sha256=s.sha(s.ASSETS/'seal.json'),files={'target.json':s.sha(path)}))
    check();stored=s.read(path);s.require(stored['environment']==actual,'Native Pi environment drift;stop without changing settings');return actual

def strict_loader(path,*,device='cpu',allowed=s.DEV):
    s.require(device=='cpu' and tuple(allowed) in (s.DEV,s.HOLD),'Fixed Pi CPU roles only')
    records=s.read(s.ASSETS/'identities.json')['models'];matches=[r for r in records if (ROOT/r['checkpoint_path']).resolve()==Path(path).resolve()]
    s.require(len(matches)==1 and matches[0]['model'] in allowed,'Checkpoint outside active Pi stage')
    frozen=s.load('pi_v9_frozen_strict_loader',s.BASE/'runtime.py')
    return bind(frozen.load_checkpoint,DEV=allowed)(path,device=device,allowed=allowed)

def acquire(p,e,directory,root=ROOT):
    s.require(Path(root).resolve()==ROOT,'Wrong Pi root');allowed=s.DEV if p['stage']=='main' else s.HOLD
    adapter=real_data_adapter(lambda path,*,device:strict_loader(path,device=device,allowed=allowed))
    from energy_benchmark.benchmark import prospective_v6_campaign as old
    frozen=s.load('pi_v9_frozen_result_validator',s.BASE/'runtime.py')
    def read(path):
        if Path(path)==ROOT/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json':return s.read(s.ASSETS/'historical-config.json')
        return s.read(path)
    return bind(old.acquire,real_data_adapter=lambda ignored:adapter,VERSION=VERSION,validate_result=frozen.validate_result,read=read)(p,e,directory,root)

def forecast_check():
    seal=s.read(s.MOUT/'forecast-seal.json');s.verify(seal['files']);lock=s.read(s.MOUT/'forecast-lock.json');rows=s.read(s.MOUT/'forecasts.json')
    s.require(lock['conditions']==len(rows)==24 and lock['predictions_sha256']==s.sha(s.MOUT/'forecasts.json'),'All24 Pi forecasts required before any test forward')
    s.require({(r['model'],r['batch_size']) for r in rows}=={(m,b) for m in s.HOLD for b in (1,2,4)} and all(r['actual_j_per_image'] is None for r in rows),'Fixed HOLD forecast grid and null actuals')
    return s.sha(s.MOUT/'forecast-lock.json')

def prepare_test(*,modeler=None):
    if not (s.OUT/'main/seal.json').exists():s.load('pi_v9_saved_development_audit',HERE/'audit.py').audit('main')
    if (s.MOUT/'forecast-seal.json').exists():return forecast_check()
    s.require(not s.MREG.exists() and not s.MOUT.exists(),'Preserve partial modeling;no automatic refit/resume')
    if modeler is None:
        import subprocess
        subprocess.run([sys.executable,'-m','research.'+s.MVERSION+'.run'],cwd=ROOT,check=True)
    else:modeler()
    return forecast_check()

def run(stage,*,applications_closed=False,launch=None,capture=environment,capability=None,modeler=None):
    s.require(applications_closed is True,'Owner --run --applications-closed required');p=check(stage)
    cp=s.REG/'claims'/f'{stage}.json';folder=s.RESULTS/stage
    s.require(not cp.exists() and not folder.exists(),'Already claimed;no retry/resume/replacement')
    forecast=prepare_test(modeler=modeler) if stage=='test' else None
    bound(capture=capture)
    if capability is None:
        from energy_benchmark.benchmark.prospective_v6_campaign import source_capability_check
        capability=lambda plan:source_capability_check(plan,ROOT)
    source=capability(p)
    s.save(cp,dict(version=VERSION,dataset='pi',stage=stage,applications_closed=True,claimed_at_utc=datetime.now(UTC).isoformat(),
        plan_sha256=s.sha(s.ASSETS/'plans'/f'{stage}.json'),registration_seal_sha256=s.sha(s.REG/'seal.json'),asset_seal_sha256=s.sha(s.ASSETS/'seal.json'),
        target_sha256=s.sha(s.REG/'target.json'),readiness_policy='omitted_by_explicit_owner_instruction',readiness_performed=False,
        forecast_lock_sha256=forecast,source_preflight=source))
    if launch is None:
        from energy_benchmark.benchmark.observer_pilot import launch_worker
        launch=launch_worker
    frozen=s.load('pi_v9_original_dispatch',s.BASE/'campaign.py')
    def interrupted(signum,frame):raise KeyboardInterrupt('Preserve partial Pi campaign')
    previous=signal.signal(signal.SIGTERM,interrupted)
    try:return bind(frozen.dispatch,VERSION=VERSION,MODULE=MODULE)(p,folder,s.sha(cp),launch=launch)
    finally:signal.signal(signal.SIGTERM,previous)

def worker(path,*,capture=environment,acquisition=acquire):
    path=Path(path).resolve();job=s.read(path);stage=job['stage'];p=check(stage);e=job['entry'];cp=s.REG/'claims'/f'{stage}.json';claim=s.read(cp)
    s.require(job['dataset']=='pi' and e in p['schedule'] and path==(s.RESULTS/stage/f"attempt_{e['sequence_index']:03d}"/'job.json').resolve(),'Invalid Pi worker path/entry')
    s.require(claim['version']==VERSION and claim['stage']==stage and claim['applications_closed'] is True and claim['readiness_performed'] is False,'Wrong owner claim')
    s.require(job['claim_sha256']==s.sha(cp) and claim['plan_sha256']==s.sha(s.ASSETS/'plans'/f'{stage}.json') and claim['registration_seal_sha256']==s.sha(s.REG/'seal.json') and claim['target_sha256']==s.sha(s.REG/'target.json') and claim['asset_seal_sha256']==s.sha(s.ASSETS/'seal.json'),'Pi worker seal linkage changed')
    if stage=='test':s.require(claim['forecast_lock_sha256']==forecast_check(),'Test forecasts changed')
    actual=bound(capture=capture);s.save(path.parent/'worker-claim.json',dict(entry=e,claim_sha256=s.sha(cp),registration_seal_sha256=s.sha(s.REG/'seal.json')))
    s.save(path.parent/'environment.json',dict(outside_measured_interval=True,environment=actual,target_sha256=s.sha(s.REG/'target.json')))
    try:
        result=acquisition(p,e,path.parent,ROOT);s.save(path.parent/'outcome.json',result);return result
    except BaseException as error:s.save(path.parent/'failure.json',dict(entry=e,status='aborted',reason=f'{type(error).__name__}: {error}'));raise

def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true');mode.add_argument('--audit',action='store_true');mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--stage',choices=['main','test']);parser.add_argument('--applications-closed',action='store_true');args=parser.parse_args(argv)
    if args.run!=args.applications_closed:parser.error('--run requires --applications-closed')
    if (args.run or args.audit) and not args.stage:parser.error('Select main or test')
    if args.worker and args.stage:parser.error('Worker stage comes from claimed job')
    result=run(args.stage,applications_closed=True) if args.run else worker(args.worker) if args.worker else s.load('pi_v9_raw_audit',HERE/'audit.py').audit(args.stage) if args.audit else check()
    print(json.dumps(result,indent=2));return 1 if args.run and result['status']!='completed' else 0
if __name__=='__main__':raise SystemExit(cli())
