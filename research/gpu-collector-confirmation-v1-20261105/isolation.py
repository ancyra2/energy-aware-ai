"""Prepared-only A/G/F collector confirmation. Explicit owner launch required."""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys
from types import FunctionType

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
VERSION='gpu-collector-confirmation-v1-20261105'
RESULTS=ROOT/'artifacts/diagnostics'/VERSION
BASE=ROOT/'research/gpu-query-isolation-v1-20261105'
spec=importlib.util.spec_from_file_location('frozen_query_isolation',BASE/'isolation.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
read,save,sha,require=legacy.read,legacy.save,legacy.sha,legacy.require
QUERIES=legacy.QUERIES
ARMS={'A':[],'G':[q[0] for q in legacy.QUERIES if q[0]!='energy_mj'],'F':[q[0] for q in legacy.QUERIES]}

def bind(function,**overrides):
    f=FunctionType(function.__code__,{**function.__globals__,**overrides},function.__name__,function.__defaults__,function.__closure__)
    f.__kwdefaults__=dict(function.__kwdefaults__ or {});return f

class Observer(legacy.Observer):
    __init__=bind(legacy.Observer.__init__,ARMS=ARMS)
    tick=bind(legacy.Observer.tick,ARMS=ARMS)

attach_observer=bind(legacy.attach_observer,Observer=Observer)
validate_result=bind(legacy.validate_result,VERSION=VERSION)
worker=bind(legacy.worker,VERSION=VERSION,ARMS=ARMS,attach_observer=attach_observer,validate_result=validate_result)

def schedule():
    return [{'id':f'block{b:02d}-pos{p:02d}-{arm}','block':b,'position':p,'arm':arm,'stage':'confirmation'}
            for b,arms in enumerate(['AGF','FGA'],1) for p,arm in enumerate(arms,1)]

def choose_stage(plan,stage):
    require(stage=='confirmation','Only the six-job confirmation is registered')
    require(plan['schedule']==schedule(),'Schedule differs');return plan['schedule']

def prepare():
    require(not (HERE/'plan.json').exists(),'No overwriting a plan')
    old=legacy.check();legacy.verify_protection()
    review=ROOT/'research/gpu-query-isolation-review-v1-20261105'
    receipt=read(review/'delivery-manifest.json')
    for n,h in receipt['files'].items():require(sha(ROOT/n)==h,'Review payload changed: '+n)
    prior=ROOT/'artifacts/diagnostics'/old['version'];summary=read(prior/'screen-summary.json')
    require(summary['status']=='completed' and summary['completed_count']==12,'Screen incomplete')
    require(not (prior/'extension-claim.json').exists(),'Unexpected extension: review before new registration')
    pins=dict(old['input_hashes']);protection=dict(read(BASE/'protection-before.json'))
    for folder in [BASE,prior,review,ROOT/'artifacts/analysis/gpu-query-isolation-review-v1-20261105']:
        for p in folder.rglob('*'):
            if p.is_file():protection[str(p.relative_to(ROOT))]=sha(p)
    for p in HERE.iterdir():
        if p.is_file() and p.suffix in ('.py','.md'):pins[str(p.relative_to(ROOT))]=sha(p)
    for p in [BASE/'isolation.py',BASE/'plan.json',BASE/'seal.json',review/'delivery-manifest.json']:
        pins[str(p.relative_to(ROOT))]=sha(p)
    ref=old['reference_job']
    raw=read(ROOT/'artifacts/analysis/gpu-query-isolation-review-v1-20261105/runs.json')
    baseline=[r['pipeline_s'] for r in raw if r['job']['arm']=='A']
    plan={'version':VERSION,'status':'prepared_only_owner_approval_required','schedule':schedule(),
          'arm_queries':ARMS,'reference_job':ref,'period_s':old['period_s'],'post_pipeline_tail_s':old['post_pipeline_tail_s'],
          'driver':old['driver'],'gpu_uuid':old['gpu_uuid'],'input_hashes':pins,'source_plan_sha256':sha(BASE/'plan.json'),
          'binding_method':'Private FunctionType globals; original code objects and sources unchanged',
          'estimated_pipeline_reference_s':6*sum(baseline)/len(baseline),'result_fields':None,
          'new_results_root':str(RESULTS.relative_to(ROOT)),'model':'convnext_tiny','automatic_followup':False}
    save(HERE/'protection-before.json',protection);save(HERE/'plan.json',plan)
    save(HERE/'seal.json',{'version':VERSION,'plan_sha256':sha(HERE/'plan.json'),'protection_sha256':sha(HERE/'protection-before.json'),'inputs':pins})
    for n in ['plan.json','seal.json','protection-before.json']:(HERE/n).chmod(0o444)
    return plan

def check():
    plan=read(HERE/'plan.json');seal=read(HERE/'seal.json')
    require(plan['version']==seal['version']==VERSION,'Version differs')
    require(sha(HERE/'plan.json')==seal['plan_sha256'] and sha(HERE/'protection-before.json')==seal['protection_sha256'],'Seal mismatch')
    require(plan['schedule']==schedule() and plan['arm_queries']==ARMS and plan['input_hashes']==seal['inputs'],'Registration differs')
    for n,h in seal['inputs'].items():
        p=(ROOT/n).resolve();require(p.is_relative_to(ROOT) and sha(p)==h,'Pinned source/input changed: '+n)
    return plan

def verify_protection():
    for n,h in read(HERE/'protection-before.json').items():require(sha(ROOT/n)==h,'Protected evidence changed: '+n)

run_stage=bind(legacy.run_stage,ROOT=ROOT,HERE=HERE,RESULTS=RESULTS,choose_stage=choose_stage,verify_protection=verify_protection)

def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    g=p.add_mutually_exclusive_group();g.add_argument('--prepare',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--worker',help=argparse.SUPPRESS)
    p.add_argument('--stage',choices=['confirmation'],default='confirmation');p.add_argument('--applications-closed',action='store_true');a=p.parse_args(argv)
    if a.run and not a.applications_closed:p.error('--run requires --applications-closed and owner approval')
    if a.applications_closed and not a.run:p.error('Acknowledgement applies only to --run')
    if a.prepare:
        plan=prepare();print(json.dumps({'status':'prepared_only','jobs':6,'pipeline_reference_s':plan['estimated_pipeline_reference_s'],'GPU_workloads':0}));return
    plan=check()
    if a.worker:
        jobs=[j for j in choose_stage(plan,a.stage) if j['id']==a.worker];require(len(jobs)==1,'Unregistered worker')
        claim=read(RESULTS/'confirmation-claim.json');require(claim['plan_sha256']==sha(HERE/'plan.json') and a.worker in claim['jobs'],'No matching owner stage claim')
        folder=RESULTS/a.worker;folder.mkdir(exist_ok=False)
        save(folder/'claim.json',{'plan_sha256':sha(HERE/'plan.json'),'job':jobs[0],'worker_pid':legacy.os.getpid()})
        try:worker(plan,jobs[0],folder)
        except BaseException as e:save(folder/'failure.json',{'reason':f'{type(e).__name__}: {e}'});raise
    elif a.run:
        verify_protection();previous=signal.signal(signal.SIGTERM,legacy.parent_interrupt)
        try:success=run_stage(plan,a.stage)
        finally:signal.signal(signal.SIGTERM,previous)
        check()
        if not success:raise SystemExit(1)
    else:
        verify_protection();print(json.dumps({'status':'verified_files_only','order':[j['arm'] for j in plan['schedule']],
                 'pipeline_reference_s':plan['estimated_pipeline_reference_s'],'GPU_workloads':0},indent=2))
if __name__=='__main__':cli()
