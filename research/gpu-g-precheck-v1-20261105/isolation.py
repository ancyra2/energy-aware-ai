"""Ten-run production G short precheck; default is file-only."""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys
from types import FunctionType

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
VERSION='gpu-g-precheck-v1-20261105'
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

from energy_benchmark.measurement.nvidia_interval import Utilization
audited_counter_class=bind(legacy.audited_counter_class,Utilization=Utilization)

validate_result=bind(legacy.validate_result,VERSION=VERSION)
worker_spec=importlib.util.spec_from_file_location('strict_collector_worker',HERE/'worker_impl.py')
worker_impl=importlib.util.module_from_spec(worker_spec);worker_spec.loader.exec_module(worker_impl)
worker=bind(worker_impl.worker,**{**legacy.worker.__globals__,'VERSION':VERSION,'ARMS':ARMS,'audited_counter_class':audited_counter_class,'validate_result':validate_result})

def schedule():
    return [{'id':f'precheck-{i:02d}-convmixer-G','block':i,'position':1,'arm':'G','stage':'confirmation'} for i in range(1,11)]

def choose_stage(plan,stage):
    require(stage=='confirmation','Only ten fixed precheck jobs are registered')
    require(plan['schedule']==schedule(),'Schedule differs');return plan['schedule']

def prepare():
    require(not (HERE/'plan.json').exists(),'No overwriting a plan')
    prior=ROOT/'research/gpu-energy-collector-transfer-v3-20261105'
    spec=importlib.util.spec_from_file_location('accepted_transfer',prior/'isolation.py')
    accepted=importlib.util.module_from_spec(spec);spec.loader.exec_module(accepted)
    old=accepted.check();accepted.verify_protection()
    pins=dict(old['input_hashes']);protection=dict(read(prior/'protection-before.json'))
    for base in [prior,accepted.RESULTS,
                 ROOT/'research/gpu-energy-collector-transfer-review-v3-20261105',
                 ROOT/'artifacts/analysis/gpu-energy-collector-transfer-review-v3-20261105',
                 ROOT/'research/gpu-g-acceptance-v1-20261105',
                 ROOT/'artifacts/diagnostics/gpu-g-acceptance-v1-20261105',
                 ROOT/'research/gpu-g-acceptance-review-v1-20261105',
                 ROOT/'artifacts/analysis/gpu-g-acceptance-review-v1-20261105',
                 ROOT/'docs/analysis/gpu-historical-regime-review-20261105']:
        for p in base.rglob('*'):
            if p.is_file():protection[str(p.relative_to(ROOT))]=sha(p)
    for p in list(HERE.glob('*.py'))+[
        ROOT/'src/energy_benchmark/measurement/nvidia_interval.py',
        ROOT/'src/energy_benchmark/benchmark/nvidia_collector.py']:
        pins[str(p.relative_to(ROOT))]=sha(p)
    plan={**old,'version':VERSION,'schedule':schedule(),'input_hashes':pins,
          'estimated_pipeline_reference_s':1050.0,'second_workload_only':False,
          'measurement_question':'Does the production G collector remain descriptively consistent across ten consecutive fresh-process fixed-workload runs?',
          'acceptance_scope':'Short-duration precheck only; does not cover the historical86-minute transition or152-minute campaign',
          'automatic_followup':False,'pool_prior_runs':False}
    save(HERE/'protection-before.json',protection);save(HERE/'plan.json',plan)
    save(HERE/'seal.json',{'version':VERSION,'plan_sha256':sha(HERE/'plan.json'),
        'protection_sha256':sha(HERE/'protection-before.json'),'inputs':pins})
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
        plan=prepare();print(json.dumps({'status':'prepared_only','jobs':10,'pipeline_reference_s':plan['estimated_pipeline_reference_s'],'GPU_workloads':0}));return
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
