"""Direct owner-terminal 48-run GPU batch/window campaign; file-only by default."""
from pathlib import Path
import argparse,datetime,json,signal,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from factorial_support import *

MODULE='research.'+VERSION+'.campaign'
CLAIM=REG/'claims/factorial.json'

def check(*,protection=True):
    seal=read(REG/'seal.json');require(seal['version']==VERSION,'Registration version differs')
    require(set(seal['files'])=={str(p.relative_to(REG)) for p in REG.rglob('*') if p.is_file() and 'claims' not in p.relative_to(REG).parts and p.name!='seal.json'},'Registration inventory differs')
    for name,h in seal['files'].items():require(sha(REG/name)==h,'Changed registration: '+name)
    verify(read(REG/'inputs.json'));p=read(REG/'plan.json');validate_plan(p)
    require(read(REG/'bindings'/f'{DATASET}.json')==read(PREP/'bindings/g_short.json'),'Original source binding differs')
    if protection:verify(read(REG/'protection-before.json'))
    return p

def target_environment():
    from energy_benchmark.benchmark.prospective_v6_campaign import target_environment as capture
    return capture('gpu_short',ROOT)

def bound(*,capture=None):
    actual=(capture or target_environment)();binding=read(REG/'bindings'/f'{DATASET}.json')
    require(actual==binding['environment'],'Historical environment/device binding changed; stop for review')
    return binding

def session_context():
    result=dict(recorded_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),scope='Read-only host context outside measurement; no power-state inference')
    for key,path in [('boot_id','/proc/sys/kernel/random/boot_id'),('uptime','/proc/uptime')]:
        try:result[key]=Path(path).read_text().strip()
        except OSError as error:result[key]=None;result[key+'_unavailable_reason']=str(error)
    return result

def run(*,applications_closed=False,launch=None,capture=None,session_note=None):
    require(applications_closed is True,'Explicit owner --run --applications-closed required')
    require(Path(sys.prefix).resolve()==(ROOT/'.venv-cuda').resolve(),'Use the pinned .venv-cuda interpreter')
    p=check();require(not CLAIM.exists() and not RESULTS.exists(),'Campaign already claimed; preserve partial results; no automatic retry/resume')
    bound(capture=capture)
    save(CLAIM,dict(version=VERSION,dataset=DATASET,stage='factorial',applications_closed=True,
        claimed_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),plan_sha256=sha(REG/'plan.json'),
        registration_seal_sha256=sha(REG/'seal.json'),binding_sha256=sha(REG/'bindings'/f'{DATASET}.json'),
        parent_energy_reads=0,readiness_performed=False,session_note=session_note,session=session_context()))
    if launch is None:
        from energy_benchmark.benchmark.observer_pilot import launch_worker
        launch=launch_worker
    original=load('factorial_original_dispatch',BASE/'campaign.py')
    def interrupted(signum,frame):raise KeyboardInterrupt('Preserve partial campaign and stop the owned worker')
    previous=signal.signal(signal.SIGTERM,interrupted)
    try:return bind(original.dispatch,VERSION=VERSION,MODULE=MODULE)(p,RESULTS,sha(CLAIM),launch=launch)
    finally:signal.signal(signal.SIGTERM,previous)

def validate_worker(path,p):
    path=Path(path).resolve();job=read(path);e=job['entry'];claim=read(CLAIM)
    require(job['dataset']==DATASET and job['stage']=='factorial' and e in p['schedule'],'Wrong worker identity')
    require(path==(RESULTS/f"attempt_{e['sequence_index']:03d}"/'job.json').resolve(),'Wrong worker directory')
    require(claim['version']==VERSION and claim['dataset']==DATASET and claim['stage']=='factorial' and claim['applications_closed'] is True and claim['parent_energy_reads']==0 and claim['readiness_performed'] is False,'Wrong owner/source claim')
    require(job['claim_sha256']==sha(CLAIM) and claim['plan_sha256']==sha(REG/'plan.json') and claim['registration_seal_sha256']==sha(REG/'seal.json') and claim['binding_sha256']==sha(REG/'bindings'/f'{DATASET}.json'),'Claim linkage differs')
    return e

def worker(path,*,capture=None,acquisition=None):
    require(Path(sys.prefix).resolve()==(ROOT/'.venv-cuda').resolve(),'Pinned native CUDA environment required')
    path=Path(path).resolve();p=check(protection=False);e=validate_worker(path,p);binding=bound(capture=capture)
    save(path.parent/'worker-claim.json',dict(entry=e,claim_sha256=sha(CLAIM),registration_seal_sha256=sha(REG/'seal.json')))
    save(path.parent/'environment.json',dict(outside_measured_interval=True,environment=binding['environment'],binding_sha256=sha(REG/'bindings'/f'{DATASET}.json')))
    save(path.parent/'session-context.json',session_context())
    try:
        outcome=(acquisition or acquire)(p,e,path.parent);save(path.parent/'outcome.json',outcome)
        require(outcome['status']=='completed','Energy unavailable; preserve raw evidence and stop')
        return outcome
    except BaseException as error:
        save(path.parent/'failure.json',dict(status='aborted',entry=e,reason=f'{type(error).__name__}: {error}'));raise

def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--run',action='store_true');mode.add_argument('--audit',action='store_true');mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--applications-closed',action='store_true');parser.add_argument('--session-note');a=parser.parse_args(argv)
    if a.run!=a.applications_closed:parser.error('--run requires --applications-closed')
    if a.session_note is not None and not a.run:parser.error('--session-note applies only to an owner launch')
    if a.run:result=run(applications_closed=True,session_note=a.session_note)
    elif a.worker:result=worker(a.worker)
    elif a.audit:result=load('factorial_saved_auditor',HERE/'audit.py').audit()
    else:
        p=check();result=dict(status='verified_files_only',planned_runs=len(p['schedule']),architectures=4,conditions=16,hardware_runs=0,energy_reads=0)
    print(json.dumps(result,indent=2));return 1 if a.run and result['status']!='completed' else 0

if __name__=='__main__':raise SystemExit(cli())
