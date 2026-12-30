"""72-run held-out G transfer test; default is file-only."""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys
from types import FunctionType

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
VERSION='gpu-g-six-transfer-v1-20261105'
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

SIX_EVALUATION=ROOT/'artifacts/analysis/v6-gpu-large-prospective-evaluation-v1-20261104/evaluation.json'

def schedule():
    return [{'id':f"test-{r['sequence_index']:03d}-{r['model']}-b{r['batch_size']}-G",
        'block':r['repeat_index'],'position':r['sequence_index'],'arm':'G','stage':'confirmation',
        'entry':{k:r[k] for k in ['sequence_index','model','batch_size','repeat_index']}}
        for r in read(SIX_EVALUATION)['runs']]

def choose_stage(plan,stage):
    require(stage=='confirmation','Only the72 test jobs are registered')
    require(plan['schedule']==schedule() and len(plan['schedule'])==72,'Schedule differs')
    return plan['schedule']

def prepare():
    require(not (HERE/'plan.json').exists(),'No overwriting a plan')
    prior=ROOT/'research/gpu-g-large-batch-v1-20261105'
    spec=importlib.util.spec_from_file_location('accepted_g_campaign',prior/'isolation.py')
    accepted=importlib.util.module_from_spec(spec);spec.loader.exec_module(accepted)
    previous=accepted.check();accepted.verify_protection()
    evidence=read(SIX_EVALUATION)
    protection={**read(prior/'protection-before.json'),**evidence['source_links'],**evidence['raw_files']}
    for n,h in protection.items():require(sha(ROOT/n)==h,'Prior evidence changed: '+n)
    pins=dict(previous['input_hashes'])
    for f in [SIX_EVALUATION,HERE/'forecast-seal.json',HERE/'frozen-predictions.json',HERE/'test-features.json']:
        pins[str(f.relative_to(ROOT))]=sha(f)
    forecast=read(HERE/'forecast-seal.json')
    for n,h in {**forecast['files'],**forecast['model_archives']}.items():
        require(sha(ROOT/n)==h,'Forecast source changed');pins[n]=h
    for base in [prior,accepted.RESULTS,ROOT/'research/gpu-g-large-batch-review-v1-20261105',
                 ROOT/'artifacts/analysis/gpu-g-large-batch-review-v1-20261105',
                 ROOT/'research/gpu-g-modeling-v1-20261105',ROOT/'artifacts/analysis/gpu-g-modeling-v1-20261105']:
        for f in base.rglob('*'):
            if f.is_file():protection[str(f.relative_to(ROOT))]=sha(f)
    for f in HERE.iterdir():
        if f.is_file() and f.suffix in ('.py','.md'):pins[str(f.relative_to(ROOT))]=sha(f)
    identities={x['model']:x for x in read(ROOT/'artifacts/analysis/v6-prospective-preparation-v1-20261104/model-identities.json')['models']}
    common=read(ROOT/'research/gpu-energy-collector-transfer-v3-20261105/plan.json')['reference_job']
    references={};duration=0
    for job,old in zip(schedule(),evidence['runs'],strict=True):
        rawpath=ROOT/old['inference_json'];raw=read(rawpath);identity=identities[old['model']]
        require(raw['runtime_metadata']['checkpoint_sha256']==identity['checkpoint_sha256'],'Checkpoint differs')
        references[job['id']]={'model':old['model'],'reference_inference':str(rawpath),
            'config':raw['runtime_metadata']['config'],'runtime':common['runtime'],
            'checkpoint':{'path':identity['checkpoint_path'],'sha256':identity['checkpoint_sha256']},
            'checkpoint_audit':common['checkpoint_audit'],'panel_images':128,'panel_sample_ids':raw['dataset']['panel_sample_ids']}
        pins[identity['checkpoint_path']]=identity['checkpoint_sha256']
        duration+=raw['statistics']['wall_clock_measured_duration_s']
    plan={**previous,'version':VERSION,'schedule':schedule(),'references':references,
        'reference_job':references[schedule()[0]['id']],'input_hashes':pins,'estimated_pipeline_reference_s':duration,
        'model':'six_held_out_models','measurement_question':'Evaluate frozen20-train model forecasts on six held-out architectures under G',
        'acceptance_scope':'Separate72-run test; no test-driven fit or selection; known prior outcomes',
        'forecast_seal_sha256':sha(HERE/'forecast-seal.json'),'automatic_followup':False}
    save(HERE/'plan.json',plan);save(HERE/'protection-before.json',protection)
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
        plan=prepare();print(json.dumps({'status':'prepared_only','jobs':72,'pipeline_reference_s':plan['estimated_pipeline_reference_s'],'GPU_workloads':0}));return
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
