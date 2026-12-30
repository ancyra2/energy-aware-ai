"""File-only definitions for a separate owner-run G batch/window experiment."""
from pathlib import Path
from copy import deepcopy
from types import FunctionType
import hashlib,importlib.util,json,sys

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
VERSION=HERE.name
REG=ROOT/'artifacts/registrations'/VERSION
RESULTS=ROOT/'artifacts/results'/VERSION
OUT=ROOT/'artifacts/analysis'/VERSION
BASE=ROOT/'research/v8-40cnn-expansion-v1-20261106'
PREP=ROOT/'artifacts/analysis/v8-40cnn-expansion-v1-20261106/preparation'
DATASET='g_batch_window'
MODELS=('mobilenet_v3_small','convnext_tiny','regnety_008','convmixer_1024_20_ks9_p14')
CELLS=((4,384),(4,12288),(32,384),(32,12288))
sys.path[:0]=[str(HERE),str(BASE),str(ROOT/'src'),str(ROOT/'scripts')]

def require(ok,reason):
    if not ok:raise ValueError(reason)
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def bind(fn,**overrides):
    result=FunctionType(fn.__code__,{**fn.__globals__,**overrides},fn.__name__,fn.__defaults__,fn.__closure__)
    result.__kwdefaults__=dict(fn.__kwdefaults__ or {});return result
def verify(files):
    for name,h in files.items():
        p=(ROOT/name).resolve();require(p.is_relative_to(ROOT) and sha(p)==h,'Pinned file changed: '+name)
def source_contract():
    from energy_benchmark.measurement.nvidia_interval import QUERIES
    return dict(protocol='nvml-g-collector-v1',query_order=[q[0] for q in QUERIES],query_apis=[q[1] for q in QUERIES],
        query_arguments=[list(q[3]) for q in QUERIES],period_requested_s=.1,post_pipeline_tail_s=1.2,
        energy_endpoints_per_worker=2,interval_energy_queries=False,temperature_boundaries=3,
        shared_nvml_session_and_device_handle=True,parent_energy_reads=0)

def identities():
    old=read(PREP/'plans/g_short-bridge.json')['checkpoints']
    newer=read(PREP.parent/'model-identities.json')['models']
    six=read(ROOT/'artifacts/analysis/v6-prospective-preparation-v1-20261104/model-identities.json')['models']
    result={m:deepcopy(old[m]) for m in MODELS[:2]}
    for m,records,loader in [(MODELS[2],newer,'v8_timm'),(MODELS[3],six,'v6_timm')]:
        row=next(r for r in records if r['model']==m)
        result[m]=dict(path=row['checkpoint_path'],sha256=row['checkpoint_sha256'],loader=loader,parameter_count=row['parameter_count'])
    static=read(ROOT/'artifacts/analysis/v8-static-coverage-v2-20261107/development-model-batch.json')
    for m in MODELS[:2]:
        r=next(r for r in static if r['model']==m)
        result[m].update(loader='torchvision',parameter_count=r['v6_features']['parameter_count'])
    return result

def schedule(checkpoints):
    """Four Williams rows across each repeat; each model uses three rows."""
    rows=[]
    for repeat in (1,2,3):
        order=MODELS[repeat-1:]+MODELS[:repeat-1]
        for position,model in enumerate(order,1):
            row=(MODELS.index(model)+repeat-1)%4
            for within,cell in enumerate(((v+row)%4 for v in (0,1,3,2)),1):
                b,n=CELLS[cell]
                rows.append(dict(sequence_index=len(rows)+1,round=repeat,repeat_index=repeat,
                    model=model,model_position_in_round=position,cell_order_row=row,position_in_block=within,
                    cell_id=f'b{b}_n{n}',batch_size=b,processed_images=n,iterations=n//b,warmup=256//b,
                    checkpoint_sha256=checkpoints[model]['sha256']))
    return rows

def build_plan():
    short=read(PREP/'plans/g_short-main.json');long=read(PREP/'plans/g_long-main.json')
    require(short['runtime']==long['runtime'] and short['gpu_backend_reference']==long['gpu_backend_reference'],'Source runtime/policy mismatch')
    require(long['panel_sample_ids'][:100]==short['panel_sample_ids'],'Historical panel prefixes differ')
    runtime=deepcopy(long['runtime']);runtime['checkpoint_audit']=str((REG/'checkpoint-reference.json').relative_to(ROOT))
    cps=identities();work=deepcopy(long['workload'])
    for k in ['measured_images','panel_cycles']:work.pop(k)
    work.update(batch_sizes=[4,32],measurement_image_counts=[384,12288],models=list(MODELS),warmup_images=256,panel_images=128,repeats=3)
    return dict(schema_version='1.0',version=VERSION,dataset=DATASET,stage='factorial',models=list(MODELS),
        status='prepared_owner_execution_pending',known_architecture_diagnostic=True,new_independent_architecture_test=False,
        predictor_fitting_allowed=False,checkpoints=cps,runtime=runtime,workload=work,
        gpu_backend_reference=long['gpu_backend_reference'],panel_sample_ids=long['panel_sample_ids'],
        result_directory=str(RESULTS.relative_to(ROOT)),source_binding_dataset='g_short',
        g_source_contract=source_contract(),schedule=schedule(cps),
        readiness_policy='no_separate_readiness_campaign_owner_requested_direct_runs',readiness_performed=False,
        schedule_rule='Williams rows 0,1,3,2 modulo 4; row=(fixed model index+repeat-1)%4; rotate model order by repeat-1',
        source_qualification='NVML device-counter labels and same-driver nominal power integrals; not physically calibrated',
        historical_short_long_pooling_allowed=False,automatic_retry_resume_fallback_allowed=False)

def validate_plan(p):
    require(p==build_plan(),'Plan differs from the exact registered factorial design')
    jobs=p['schedule']
    require(len(jobs)==48 and len({(e['model'],e['batch_size'],e['processed_images'],e['repeat_index']) for e in jobs})==48,'Incomplete/duplicate grid')
    require(all(e['iterations']*e['batch_size']==e['processed_images'] and e['warmup']*e['batch_size']==256 for e in jobs),'Image denominators differ')
    require(len(p['panel_sample_ids'])==len(set(p['panel_sample_ids']))==128,'Exact unique 128-image panel required')

def job_plan(p,e):
    require(e in p['schedule'],'Entry outside schedule')
    result=deepcopy(p);result['workload'].update(measured_images=e['processed_images'],panel_cycles=e['processed_images']//128)
    return result

def frozen_runtime():
    # The accepted adapter imports its original common module. Fail on alias drift.
    common=sys.modules.get('common')
    require(common is None or Path(common.__file__).resolve()==BASE/'common.py','Unexpected historical common module alias')
    return load('factorial_frozen_G_runtime',BASE/'runtime.py')

def acquisition_function():
    old=frozen_runtime()
    return bind(old.acquire_g,VERSION=VERSION,PREP=REG)

def strict_loader(path,*,device='cuda'):
    require(device=='cuda','Registered CUDA only; no fallback')
    records=read(REG/'plan.json')['checkpoints'];path=Path(path).resolve()
    names=[m for m,r in records.items() if (ROOT/r['path']).resolve()==path]
    require(len(names)==1 and names[0] in MODELS,'Checkpoint outside four fixed identities')
    m=names[0];r=records[m];require(sha(path)==r['sha256'],'Checkpoint bytes changed')
    if r['loader']=='torchvision':
        from energy_benchmark.models.checkpoint import load_checkpoint
    elif r['loader']=='v6_timm':
        from energy_benchmark.models.prospective_v6 import load_checkpoint
    else:
        load_checkpoint=bind(frozen_runtime().load_checkpoint,DEV=(m,))
        loaded=load_checkpoint(path,device=device,allowed=(m,))
        require(loaded.sha256==r['sha256'] and loaded.metadata['model_name']==m,'Wrong strict reconstruction')
        return loaded
    loaded=load_checkpoint(path,device=device)
    require(loaded.sha256==r['sha256'] and loaded.metadata['model_name']==m,'Wrong strict reconstruction')
    return loaded

def acquire(p,e,directory):
    from prospective_v6_input_adapter_v2 import real_data_adapter
    return acquisition_function()(job_plan(p,e),e,Path(directory),real_data_adapter(strict_loader))
