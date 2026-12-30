"""240-run G large-batch campaign; default is file-only."""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys
from types import FunctionType

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
VERSION='gpu-g-large-batch-v1-20261105'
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

def validate_result(result,plan):
    ref=plan['reference_job'];cfg={**ref['config'],'environment_label':VERSION}
    m=result['runtime_metadata'];require(m['config']==cfg,'Workload config differs')
    require(m['checkpoint_sha256']==ref['checkpoint']['sha256'],'Checkpoint differs')
    require(result['dataset']['panel_sample_ids']==ref['panel_sample_ids'],'Panel differs')
    require(result['dataset']['completed_panel_cycles']==96,'Panel cycles differ')
    require([i for b in result['batches'] for i in b['sample_ids']]==ref['panel_sample_ids']*96,'Image traversal differs')
    require(result['statistics']['measured_images']==12288 and result['statistics']['measured_batches']==ref['config']['iterations'],'Image/batch denominator differs')
    require(m['dtype']=='float32' and m['device']=='cuda' and m['torch_num_threads']==4,'Runtime contract differs')
    require(all(m[k] is False for k in ('autocast','cudnn_benchmark','cudnn_deterministic','cuda_matmul_allow_tf32','cudnn_allow_tf32')),'FP32 policy differs')
    require(m['float32_matmul_precision']=='highest','FP32 matmul precision differs')


worker_spec=importlib.util.spec_from_file_location('strict_collector_worker',HERE/'worker_impl.py')
worker_impl=importlib.util.module_from_spec(worker_spec);worker_spec.loader.exec_module(worker_impl)
worker=bind(worker_impl.worker,**{**legacy.worker.__globals__,'VERSION':VERSION,'ARMS':ARMS,'audited_counter_class':audited_counter_class,'validate_result':validate_result})

OLD_PLAN=ROOT/'artifacts/registrations/nvidia-large-batch-device-campaign-v1/plan.json'

def schedule():
    old=read(OLD_PLAN)
    return [{'id':f"run-{j['sequence_index']:03d}-{j['model']}-b{j['batch_size']}-G",
             'block':j['round'],'position':j['sequence_index'],'arm':'G','stage':'confirmation','entry':j}
            for j in old['schedule']]

def choose_stage(plan,stage):
    require(stage=='confirmation','Only the registered240 jobs are enabled')
    require(plan['schedule']==schedule() and len(plan['schedule'])==240,'Schedule differs')
    return plan['schedule']

def prepare():
    require(not (HERE/'plan.json').exists(),'No overwriting a plan')
    prior=ROOT/'research/gpu-g-precheck-v1-20261105'
    spec=importlib.util.spec_from_file_location('accepted_precheck',prior/'isolation.py')
    accepted=importlib.util.module_from_spec(spec);spec.loader.exec_module(accepted)
    previous=accepted.check();accepted.verify_protection()
    old=read(OLD_PLAN)
    audit=read(ROOT/'artifacts/analysis/nvidia-large-batch-campaign-20261103/audit/audit.json')
    for n,h in audit['source_hashes'].items():require(sha(ROOT/n)==h,'Historical evidence changed: '+n)
    pins=dict(previous['input_hashes'])
    for n,h in old['input_hashes'].items():
        require(n not in pins or pins[n]==h,'Conflicting inherited source: '+n)
        pins[n]=h
    pins[str(OLD_PLAN.relative_to(ROOT))]=sha(OLD_PLAN)
    protection={**read(prior/'protection-before.json'),**audit['source_hashes']}
    for base in [prior,accepted.RESULTS,
                 ROOT/'research/gpu-g-precheck-review-v1-20261105',
                 ROOT/'artifacts/analysis/gpu-g-precheck-review-v1-20261105']:
        for f in base.rglob('*'):
            if f.is_file():protection[str(f.relative_to(ROOT))]=sha(f)
    for f in HERE.iterdir():
        if f.is_file() and f.suffix in ('.py','.md'):pins[str(f.relative_to(ROOT))]=sha(f)
    outcomes={}
    for n in audit['source_hashes']:
        if n.endswith('/outcome.json'):
            o=read(ROOT/n);outcomes[o['entry']['sequence_index']]=o
    require(len(outcomes)==240,'Historical outcomes incomplete')
    references={}
    for job in schedule():
        j=job['entry'];o=outcomes[j['sequence_index']];require(o['entry']==j,'Historical schedule mismatch')
        raw=read(o['inference_json']);cp=old['checkpoints'][j['model']]
        references[job['id']]={'model':j['model'],'reference_inference':o['inference_json'],
            'config':raw['runtime_metadata']['config'],'runtime':old['runtime'],'checkpoint':cp,
            'checkpoint_audit':cp['audit'],'panel_images':128,'panel_sample_ids':raw['dataset']['panel_sample_ids']}
    plan={**previous,'version':VERSION,'schedule':schedule(),'input_hashes':pins,'references':references,
          'reference_job':references[schedule()[0]['id']],'estimated_pipeline_reference_s':sum(r['pipeline_s'] for r in audit['runs']),
          'model':'twenty_registered_models','measurement_question':'Repeat the240-job four-batch campaign with audited production G telemetry',
          'acceptance_scope':'Full new campaign authorized by owner; no physical calibration claim',
          'automatic_followup':False,'pool_prior_runs':False}
    save(HERE/'protection-before.json',protection);save(HERE/'plan.json',plan)
    save(HERE/'seal.json',{'version':VERSION,'plan_sha256':sha(HERE/'plan.json'),
        'protection_sha256':sha(HERE/'protection-before.json'),'inputs':pins})
    return plan

def check():
    from energy_benchmark.benchmark.nvidia_large_batch_campaign import environment,validate_environment
    validate_environment(environment(),read(OLD_PLAN)['environment'])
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
        plan=prepare();print(json.dumps({'status':'prepared_only','jobs':240,'pipeline_reference_s':plan['estimated_pipeline_reference_s'],'GPU_workloads':0}));return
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
