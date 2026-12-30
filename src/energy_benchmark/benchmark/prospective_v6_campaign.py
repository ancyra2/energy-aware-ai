"""Separate six-CNN acquisition registration; default is file-only verification.

Actual dispatch additionally needs target binding, a verified readiness receipt
and the owner's explicit --run --applications-closed command. No fitting.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
from uuid import uuid4

from energy_benchmark.models.prospective_v6 import (
    ROOT, PREDICTIONS, NOTEBOOK, PREDICTION_SEAL, NOTEBOOK_SEAL, DEPENDENCIES,
    digest, read, require, identities, real_data_adapter, load_checkpoint,
)

VERSION='v6-prospective-hardware-v1-20261104'
REGISTRATION=Path('artifacts/registrations')/VERSION
DATASETS=('pi','intel','gpu_short','gpu_long','gpu_large')
MODULE='energy_benchmark.benchmark.prospective_v6_campaign'
PACKAGES=('torch','torchvision','numpy','PyYAML','Pillow')
ENV_KEYS=('CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF',
          'OMP_NUM_THREADS','MKL_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG')


def save(path,value):
    path=Path(path)
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def source_paths(root):
    paths=list((root/'src').rglob('*.py'))
    paths += [root/'tests/test_prospective_v6_runtime.py',root/'docs/PROSPECTIVE_V6_RUNTIME.md',
              root/'configs/powerjoular.lock.json',root/'notebooks/eurosat_v6_prospective_validation_colab_v1.ipynb',
              root/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json',
              root/'docs/analysis/pi5-v4-prospective-plan-20261014/environment.json']
    for name in ('nvidia-gpu-matched-300-campaign-v1','nvidia-gpu-device-campaign-v1','nvidia-large-batch-device-campaign-v1'):
        paths.append(root/'artifacts/registrations'/name/'plan.json')
    return sorted(set(paths))


def prepare(root=ROOT):
    """Files only: no model/timm/torch import, device query, observer or clock probe."""
    root=Path(root).resolve();rows=identities(root)
    source=read(root/PREDICTIONS/'hardware-validation-plan.json')
    image=read(root/PREDICTIONS/'validation-image-panel.json')
    manifest=root/image['manifest_path'];binding=root/'docs/analysis/colab-binding-20260921.json'
    require(digest(manifest)==image['manifest_sha256'] and digest(binding)==image['binding_sha256'], 'Image binding changed')
    contract=read(root/'artifacts/eurosat_thesis_v6_prospective_models/training_contract.json')['contract']
    audit={'schema_version':'1.0','result_type':'six_timm_checkpoint_reference',
           'split':{'sha256':contract['split_sha256']},'checkpoints':[
               {'sha256':r['checkpoint_sha256'],'training_metadata':{'model_name':n}}
               for n,r in rows.items()]}
    files=source_paths(root)+[manifest,binding,root/PREDICTIONS/'seal.json',root/NOTEBOOK/'seal.json',
          root/PREDICTIONS/'predictions.json',root/PREDICTIONS/'hardware-validation-plan.json',
          root/PREDICTIONS/'model-identities.json',root/PREDICTIONS/'validation-image-panel.json']
    hashes={str(p.relative_to(root)):digest(p) for p in files}
    old=read(root/PREDICTIONS/'protection-before.json')['files']
    for name,h in hashes.items():
        if name in old:require(h==old[name],'Historical source changed: '+name)
    timm_sources=read(root/PREDICTIONS/'registration.json')['timm_source_hashes']
    for name,h in timm_sources.items():require(digest(root/name)==h,'Frozen timm source changed: '+name)
    for m in rows.values():
        require(digest(root/m['checkpoint_path'])==m['checkpoint_sha256'], 'CNN checkpoint changed')
    plans={}
    for ds in DATASETS:
        original=source['datasets'][ds]
        plans[ds]={'version':VERSION,'dataset':ds,'status':'registered_waiting_for_target_and_readiness',
                   'workload':original['workload'],'schedule':original['schedule'],
                   'historical_environment_reference':original['historical_environment_reference'],
                   'historical_protocol':original['historical_protocol'],
                   'runtime':{'manifest':image['manifest_path'],'binding':str(binding.relative_to(root)),
                              'dataset_root':image['dataset_root'],'checkpoint_audit':str(REGISTRATION/'assets/checkpoint_reference.json')},
                   'checkpoints':{n:{'path':r['checkpoint_path'],'sha256':r['checkpoint_sha256']} for n,r in rows.items()},
                   'input_hashes':hashes,'forecast_seal_sha256':PREDICTION_SEAL,'notebook_seal_sha256':NOTEBOOK_SEAL,
                   'environment_verified':False,'real_measurements_performed':False,
                   'result_directory':str(Path('artifacts/results')/VERSION/ds),
                   'source_qualifications':'Notebook recipe matches all35 fields; historical notebook hashes/Colab byte identity/hub revision unresolved'}
    return plans,audit


def register(root=ROOT):
    root=Path(root).resolve();folder=root/REGISTRATION
    if folder.exists():
        return check(root)
    plans,audit=prepare(root)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'plans').mkdir();(folder/'assets/inputs').mkdir(parents=True)
    (folder/'target_bindings').mkdir();(folder/'claims').mkdir()
    save(folder/'assets/checkpoint_reference.json',audit)
    for path,h in plans['intel']['input_hashes'].items():
        target=folder/'assets/inputs'/path;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/path,target)
        require(digest(target)==h,'Source changed while copying: '+path)
    for ds,plan in plans.items():save(folder/'plans'/f'{ds}.json',plan)
    files={str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    save(folder/'seal.json',{'version':VERSION,'forecast_seal_sha256':PREDICTION_SEAL,'files':files,
         'created_at_utc':datetime.now(UTC).isoformat(),'mutable_execution_sidecars':['target_bindings','claims']})
    for p in folder.rglob('*'):
        if p.is_file():p.chmod(0o444)
    for p in folder.rglob('*'):
        if p.is_dir() and (p==folder/'plans' or p.is_relative_to(folder/'assets')):p.chmod(0o555)
    return check(root)


def check(root=ROOT,dataset=None):
    root=Path(root).resolve();folder=root/REGISTRATION;seal=read(folder/'seal.json')
    require(seal['version']==VERSION and seal['forecast_seal_sha256']==PREDICTION_SEAL,'Registration linkage differs')
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()
            and not p.is_relative_to(folder/'target_bindings') and not p.is_relative_to(folder/'claims')}
    require(actual==set(seal['files'])|{'seal.json'},'Registration static inventory differs')
    for name,h in seal['files'].items():
        p=(folder/name).resolve();require(p.is_relative_to(folder.resolve()) and digest(p)==h,'Registration payload changed: '+name)
    plans,audit=prepare(root)
    require(read(folder/'assets/checkpoint_reference.json')==audit,'Generated checkpoint reference differs')
    for ds,plan in plans.items():require(read(folder/'plans'/f'{ds}.json')==plan,'Registered workload/source differs: '+ds)
    if dataset is not None:
        require(dataset in DATASETS,'Unknown dataset')
        return plans[dataset]
    return {'status':'verified_registration_only','registration':str(folder),'seal_sha256':digest(folder/'seal.json'),
            'datasets':{ds:len(p['schedule']) for ds,p in plans.items()},'planned_runs':288,
            'target_binding_present':{ds:(folder/'target_bindings'/f'{ds}.json').exists() for ds in DATASETS},
            'launch_claim_present':{ds:(folder/'claims'/f'{ds}.json').exists() for ds in DATASETS},
            'execution_performed':False,'measurements_launched_by_check':False}


def target_environment(dataset,root=ROOT):
    """Read-only host/library identity, not a thermal/energy/readiness measurement."""
    from energy_benchmark.telemetry.system_info import SystemInfoCollector
    root=Path(root).resolve()
    # Metadata path only; no torch/timm import or installation is required here.
    distributions=list(importlib.metadata.distributions(path=[str(root/DEPENDENCIES)]))
    timm=[d.version for d in distributions if d.metadata.get('Name','').lower()=='timm']
    require(timm==['1.0.30'],'Exact staged timm metadata missing')
    info=SystemInfoCollector().collect()
    value={'os':platform.system(),'architecture':platform.machine(),'kernel':platform.release(),
           'python':platform.python_version(),'cpu_model':info.cpu_model,
           'packages':{k:importlib.metadata.version(k) for k in PACKAGES},'timm':'1.0.30',
           'runtime_environment':{k:os.environ.get(k) for k in ENV_KEYS},
           'python_executable_sha256':digest(Path(sys.executable).resolve())}
    if dataset=='pi':
        from energy_benchmark.benchmark.environment import capture_environment
        lock=root/'configs/powerjoular.lock.json';spec=read(lock)
        binary=(lock.parent/spec['binary_path']).resolve()
        require(digest(binary)==spec['binary_sha256'],'Pi observer binary changed')
        value['pi_snapshot']=capture_environment(observer_binary_sha256=digest(binary),observer_lock_sha256=digest(lock))
    elif dataset.startswith('gpu_'):
        # NVML identity only: do not call energy/temperature/power APIs here.
        from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter
        counter=NvidiaCounter('NVIDIA GeForce RTX 3050 Laptop GPU')
        try:value['gpu_identity']={'name':counter.name,'uuid':counter.uuid,'driver':counter.driver}
        finally:counter.close()
    return value


def validate_target(plan,actual,root=ROOT):
    ds=plan['dataset']
    require(actual['os']=='Linux' and actual['timm']=='1.0.30','Unsupported target stack')
    if ds=='pi':
        from energy_benchmark.benchmark.environment import assert_environment_unchanged
        previous=read(Path(root)/'docs/analysis/pi5-v4-prospective-plan-20261014/environment.json')
        assert_environment_unchanged(previous,actual['pi_snapshot'])
    else:
        ref=plan['historical_environment_reference']
        for k in ('os','architecture','kernel','python','cpu_model','packages'):
            require(actual[k]==ref[k],'Target differs from historical protocol: '+k)
        require(actual['architecture'] in ('x86_64','AMD64'),'Native x86_64 target required')
        if ds.startswith('gpu_'):
            protocol={'gpu_short':'nvidia-gpu-matched-300-campaign-v1','gpu_long':'nvidia-gpu-device-campaign-v1',
                      'gpu_large':'nvidia-large-batch-device-campaign-v1'}[ds]
            ref_gpu=read(Path(root)/'artifacts/registrations'/protocol/'plan.json')['expected_gpu_identity']
            require(actual['gpu_identity']==ref_gpu,'GPU/driver identity drift')
            require(actual['runtime_environment']==ref['runtime_environment'],'CUDA/runtime environment drift')
        else:
            # Intel's old signature did not retain these variables. A new override
            # must not silently alter the runtime used for the fixed predictions.
            require(all(v is None for v in actual['runtime_environment'].values()),'Unregistered CPU runtime override')


def bind_target(dataset,root=ROOT,*,capture=target_environment):
    root=Path(root).resolve();plan=check(root,dataset);actual=capture(dataset,root)
    validate_target(plan,actual,root)
    path=root/REGISTRATION/'target_bindings'/f'{dataset}.json'
    value={'version':VERSION,'dataset':dataset,'plan_sha256':digest(root/REGISTRATION/'plans'/f'{dataset}.json'),
           'registration_seal_sha256':digest(root/REGISTRATION/'seal.json'),'environment':actual,
           'cost_readiness_checked':False,'model_forward_performed':False,'energy_counter_read':False}
    save(path,value);path.chmod(0o444)
    return {'status':'target_identity_bound_not_cost_readiness','file':str(path),'sha256':digest(path)}


def validate_readiness(plan,receipt,binding,root):
    """Receipt is from a later separately authorized, raw-linked diagnostic audit."""
    require(receipt.get('schema_version')=='v6-prospective-readiness-1.0','Missing compatible readiness receipt')
    ds=plan['dataset'];base=Path(root)/REGISTRATION
    require(receipt.get('dataset')==ds and receipt.get('status')=='verified_real_target_readiness', 'Readiness dataset/status differs')
    require(receipt.get('plan_sha256')==digest(base/'plans'/f'{ds}.json')
            and receipt.get('forecast_seal_sha256')==PREDICTION_SEAL
            and receipt.get('target_binding_sha256')==digest(binding),'Readiness linkage differs')
    grid={(j['model'],j['batch_size']) for j in plan['schedule']}
    cells=receipt.get('conditions',[])
    require(len(cells)==len(grid) and {(c['model'],c['batch_size']) for c in cells}==grid,'Incomplete readiness grid')
    for cell in cells:
        require(cell.get('status')=='completed' and cell.get('checkpoint_sha256')==plan['checkpoints'][cell['model']]['sha256'],
                'Readiness failure/mismatched checkpoint')
        require(cell.get('raw_files') and isinstance(cell['raw_files'],dict),'Readiness raw evidence missing')
        for name,h in cell['raw_files'].items():
            p=(Path(root)/name).resolve()
            require(p.is_relative_to(Path(root).resolve()) and digest(p)==h,'Readiness raw evidence changed')
        raw_name=cell.get('inference_json')
        require(isinstance(raw_name,str) and raw_name in cell['raw_files'],'Raw readiness inference JSON missing')
        raw=read(Path(root)/raw_name);meta=raw['runtime_metadata'];stats=raw['statistics'];config=meta['config']
        batch=cell['batch_size'];w=plan['workload'];work=128 if ds=='gpu_large' else 8 if ds.startswith('gpu_') else 300
        require(raw.get('status')=='completed' and meta['model_name']==cell['model']
                and meta['checkpoint_sha256']==cell['checkpoint_sha256'],'Readiness raw identity differs')
        require(meta['device']==('cuda' if ds.startswith('gpu_') else 'cpu') and meta['dtype']=='float32'
                and meta['autocast'] is False,'Readiness precision/backend differs')
        require(config['batch_size']==batch and config['threads']==4 and config['warmup']*batch==w['warmup_images']
                and config['iterations']*batch==work and stats['measured_images']==work,
                'Readiness workload differs from existing short feasibility protocol')
        require(raw['dataset']['panel_images']==w['panel_images'] and all(b['batch_size_actual']==batch for b in raw['batches']),
                'Readiness panel/partial batches differ')
    capability=receipt.get('source_capability_file');cap_hash=receipt.get('source_capability_sha256')
    require(isinstance(capability,str) and isinstance(cap_hash,str),'Source capability raw record missing')
    cap_path=(Path(root)/capability).resolve()
    require(cap_path.is_relative_to(Path(root).resolve()) and digest(cap_path)==cap_hash,'Source capability evidence differs')
    cap=read(cap_path)
    expected_source='powerjoular-1.1.1' if ds=='pi' else 'linux_powercap_intel_rapl' if ds=='intel' else 'nvidia_nvml_total_energy_consumption'
    require(cap.get('status')=='available' and cap.get('source')==expected_source
            and cap.get('target_binding_sha256')==digest(binding),'Source capability identity/link differs')
    require(receipt.get('source_capability_verified') is True and receipt.get('topology_unchanged') is True
            and receipt.get('environment_unchanged') is True,'Incomplete observer/topology/environment readiness')


def claim_once(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    save(path,value)
    return digest(path)


def validate_result(plan,entry,result):
    stats=result['statistics'];runtime=result['runtime_metadata'];data=result['dataset']
    require(result.get('status')=='completed','Inference failed')
    require(runtime['checkpoint_sha256']==entry['checkpoint_sha256'] and runtime['model_name']==entry['model'], 'Worker checkpoint identity differs')
    w=plan['workload'];b=entry['batch_size']
    require(stats['measured_images']==w['measured_images'] and stats['measured_batches']==entry['iterations'], 'Work denominator differs')
    require(data['unique_measured_images']==w['panel_images'] and data['completed_panel_cycles']==w['panel_cycles'], 'Panel work differs')
    require(all(x['batch_size_actual']==b for x in result['batches']), 'Partial batch not allowed')
    require([i for batch in result['batches'] for i in batch['sample_ids']]==data['panel_sample_ids']*w['panel_cycles'],'Actual traversal differs')
    for k in ('wall_clock_measured_duration_s','summed_inference_duration_s'):
        v=stats[k];require(type(v) in (float,int) and math.isfinite(v) and v>0,'Invalid measured duration')


@contextmanager
def fp32_policy(device):
    import torch
    old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
    try:
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
        with torch.autocast(device_type=device,enabled=False):yield
    finally:
        (torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)=old


def acquire(plan,entry,directory,root=ROOT):
    """Only called by a claimed worker after all launch/readiness gates pass."""
    root=Path(root).resolve();directory=Path(directory)
    from energy_benchmark.telemetry.system_info import SystemInfoCollector
    adapter=real_data_adapter(lambda path,*,device:load_checkpoint(path,device=device,root=root))
    runtime=plan['runtime'];cp=plan['checkpoints'][entry['model']];w=plan['workload'];ds=plan['dataset']
    if ds=='pi':
        from energy_benchmark.benchmark.energy_run import execute
        original=read(root/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json')['runs'][0]['config_json']
        config={**original,'protocol_id':VERSION+'-pi','model':entry['model'],'batch_size':entry['batch_size'],
                'environment_label':VERSION+'-pi'}
        lock_path=root/'configs/powerjoular.lock.json';lock=read(lock_path)
        binary=(lock_path.parent/lock['binary_path']).resolve()
        energy_plan={'config':config,'paths':{**{k:str(root/runtime[k]) for k in ('manifest','binding','dataset_root','checkpoint_audit')},
                      'checkpoint':str(root/cp['path']),'output_directory':str(directory)},'lock':lock,'binary':str(binary),
                     'input_hashes':{str(binary):lock['binary_sha256'],str(root/cp['path']):cp['sha256']}}
        with fp32_policy('cpu'):
            ret=execute(energy_plan,run_once=adapter,first_attempt=entry['sequence_index']==1)
        save(directory/'pi-summary-link.json',ret)
        summary=read(ret['summary_file'])
        require(ret['status']=='completed','Pi run/estimate failed: '+str(ret.get('reason') or ret.get('estimation_reason')))
        result=read(summary['files']['inference_json']);validate_result(plan,entry,result)
        return {'status':'completed','entry':entry,'inference_json':summary['files']['inference_json'],
                'inference_csv':summary['files']['inference_csv'],'energy_summary':ret['summary_file'],
                'run_id':result['run_id'],'statistics':result['statistics'],'source_kind':'model_estimate',
                'local_physical_validation':False}
    from energy_benchmark.benchmark.real_data import RealDataConfig
    from energy_benchmark.results.real_data import write_real_result
    from energy_benchmark.benchmark.intel_cpu_suite import power_context
    counter=None;telemetry=None;anchors=[]
    try:
        if ds=='intel':
            from energy_benchmark.measurement.intel_rapl import IntelPackageCounter,account_package_energy
            from energy_benchmark.benchmark.intel_cpu_suite import TreatmentTelemetry
            counter=IntelPackageCounter(w['rapl_zone']);telemetry=TreatmentTelemetry(counter)
            account=account_package_energy;device='cpu'
        else:
            import torch
            require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one CUDA GPU required; no fallback')
            require(torch.cuda.get_device_name(0)==w['expected_gpu_name'],'Unexpected CUDA device identity')
            from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter,account_gpu_energy
            from energy_benchmark.benchmark.nvidia_gpu_pilot import TreatmentTelemetry
            counter=NvidiaCounter(w['expected_gpu_name']);counter.read()  # original pre-load capability read
            telemetry=TreatmentTelemetry(counter,True);account=account_gpu_energy;device='cuda'
        config=RealDataConfig(entry['batch_size'],entry['warmup'],entry['iterations'],4,device,VERSION+'-'+ds)
        before_power=power_context()
        with fp32_policy(device):
            result=adapter(config,root/cp['path'],root/runtime['checkpoint_audit'],root/runtime['manifest'],
                           root/runtime['binding'],root/runtime['dataset_root'],telemetry,SystemInfoCollector().collect(),
                           panel_images=w['panel_images'],before_measured=telemetry.start_energy,
                           after_measured=lambda a,b:anchors.extend([a,b]))
        jp,csvp=write_real_result(result,directory)  # retain raw inference before accounting/validation failures
        validate_result(plan,entry,result)
        require(telemetry.count==3 and len(anchors)==2,'Callback lifecycle differs')
        energy=({'status':'unavailable','energy_j':None,'reason':telemetry.energy_error} if telemetry.end is None else
                account(telemetry.start,telemetry.end,*anchors,w['measured_images']))
        value=energy.get('energy_j')
        available=type(value) in (int,float) and math.isfinite(value) and value>0
        outcome={'status':'completed' if available else 'energy_unavailable','entry':entry,
                 'inference_json':str(jp),'inference_csv':str(csvp),'run_id':result['run_id'],
                 'statistics':result['statistics'],'energy':energy,'pipeline_anchors_ns':anchors,
                 'endpoint_call_envelopes_ns':telemetry.endpoint_calls,'temperature_boundaries':telemetry.boundaries,
                 'power_context_before':before_power,'power_context_after':power_context(),'local_physical_validation':False}
        if device=='cuda':outcome['gpu_identity']={'name':counter.name,'uuid':counter.uuid,'driver':counter.driver}
        return outcome
    finally:
        try:
            if telemetry is not None:
                save(directory/'instrument-boundaries.json',{
                    'pipeline_anchors_ns':anchors,'start':asdict(telemetry.start) if telemetry.start else None,
                    'end':asdict(telemetry.end) if telemetry.end else None,'energy_error':telemetry.energy_error,
                    'endpoint_call_envelopes_ns':telemetry.endpoint_calls,'temperature_boundaries':telemetry.boundaries})
        finally:
            if telemetry is not None:telemetry.close()
            if counter is not None and hasattr(counter,'close'):counter.close()


def worker(job_file,root=ROOT,*,capture=target_environment,acquisition=acquire):
    root=Path(root).resolve();job_file=Path(job_file).resolve();job=read(job_file);ds=job['dataset']
    plan=check(root,ds);entry=job['entry'];base=root/REGISTRATION
    require(entry in plan['schedule'],'Worker entry outside schedule')
    claim=read(base/'claims'/f'{ds}.json')
    require(claim['plan_sha256']==digest(base/'plans'/f'{ds}.json') and job['claim_sha256']==digest(base/'claims'/f'{ds}.json'), 'Launch/worker claim linkage differs')
    expected=root/claim['output_directory']/f"attempt_{entry['sequence_index']:03d}"/'job.json'
    require(job_file==expected.resolve(),'Worker path outside claimed output')
    binding=base/'target_bindings'/f'{ds}.json';bound=read(binding)
    require(job['target_binding_sha256']==digest(binding),'Target binding changed')
    require(claim['target_binding_sha256']==job['target_binding_sha256'],'Claim target binding differs')
    actual=capture(ds,root);validate_target(plan,actual,root)
    require(actual==bound['environment'],'Bound target environment changed')
    receipt_path=root/claim['readiness_receipt'];require(digest(receipt_path)==claim['readiness_sha256'],'Readiness receipt changed')
    validate_readiness(plan,read(receipt_path),binding,root)
    claim_once(job_file.parent/'worker_claim.json',{'plan_sha256':claim['plan_sha256'],'entry':entry,'pid':os.getpid()})
    save(job_file.parent/'environment.json',{'outside_measured_interval':True,'environment':actual,
         'forecast_seal_sha256':PREDICTION_SEAL,'target_binding_sha256':digest(binding)})
    try:
        outcome=acquisition(plan,entry,job_file.parent,root)
        outcome.update(forecast_seal_sha256=PREDICTION_SEAL,plan_sha256=claim['plan_sha256'])
        save(job_file.parent/'outcome.json',outcome)
        return outcome
    except BaseException as e:
        save(job_file.parent/'failure.json',{'status':'aborted','entry':entry,'reason':f'{type(e).__name__}: {e}'})
        raise


def dispatch(plan,folder,claim_hash,binding_hash,*,launch):
    """Fresh worker per cell, retain every unattempted cell and stop at first failure."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    attempts=[{**j,'status':'not_attempted'} for j in plan['schedule']]
    status='running'
    def publish():
        summary={'version':VERSION,'dataset':plan['dataset'],'status':status,'attempts':attempts,
                 'completed_count':sum(r['status']=='completed' for r in attempts),
                 'failed_count':sum(r['status']=='aborted' for r in attempts),
                 'not_attempted_count':sum(r['status']=='not_attempted' for r in attempts),
                 'forecast_seal_sha256':PREDICTION_SEAL}
        temp=folder/'summary.tmp';temp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');temp.replace(folder/'summary.json')
        return summary
    publish()
    for index,entry in enumerate(plan['schedule']):
        directory=folder/f"attempt_{entry['sequence_index']:03d}";directory.mkdir()
        save(directory/'job.json',{'dataset':plan['dataset'],'entry':entry,'claim_sha256':claim_hash,'target_binding_sha256':binding_hash})
        try:
            launch(directory/'job.json',plan['workload']['worker_timeout_seconds'],module=MODULE)
            result=read(directory/'outcome.json')
            require(result['entry']==entry and result['status']=='completed','Worker failed/unavailable')
            attempts[index].update(status='completed',outcome=result)
        except (Exception,KeyboardInterrupt) as e:
            attempts[index].update(status='aborted',reason=f'{type(e).__name__}: {e}')
            status='aborted';publish();break
        publish()
    else:status='completed'
    return publish()


def source_capability_check(plan,root):
    """Original parent pre-load capability check, only on an explicit real launch."""
    ds=plan['dataset']
    if ds=='pi':
        from energy_benchmark.measurement.observer import preflight
        lock_path=Path(root)/'configs/powerjoular.lock.json';lock=read(lock_path)
        return preflight((lock_path.parent/lock['binary_path']).resolve(),lock)
    if ds=='intel':
        from energy_benchmark.measurement.intel_rapl import IntelPackageCounter
        return IntelPackageCounter(plan['workload']['rapl_zone']).read()
    from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter
    counter=NvidiaCounter(plan['workload']['expected_gpu_name'])
    try:return counter.read()
    finally:counter.close()


def run(dataset,receipt_path,root=ROOT,*,applications_closed=False,capture=target_environment,launch=None,capability_check=None):
    require(applications_closed is True,'Explicit --applications-closed required for owner launch')
    root=Path(root).resolve();plan=check(root,dataset);base=root/REGISTRATION
    binding=base/'target_bindings'/f'{dataset}.json';bound=read(binding)
    require(bound['plan_sha256']==digest(base/'plans'/f'{dataset}.json')
            and bound['registration_seal_sha256']==digest(base/'seal.json'),'Target registration linkage differs')
    actual=capture(dataset,root);validate_target(plan,actual,root)
    require(actual==bound['environment'],'Bound environment drift')
    receipt_path=Path(receipt_path).resolve()
    require(receipt_path.is_relative_to(root),'Readiness receipt must be retained in project')
    validate_readiness(plan,read(receipt_path),binding,root)
    output=root/plan['result_directory']
    require(not output.exists(),'This version already has raw output; no retry/overwrite')
    require(not (base/'claims'/f'{dataset}.json').exists(),'This version is already claimed; no retry')
    (capability_check or source_capability_check)(plan,root)
    claim={'version':VERSION,'dataset':dataset,'plan_sha256':digest(base/'plans'/f'{dataset}.json'),
           'output_directory':plan['result_directory'],'forecast_seal_sha256':PREDICTION_SEAL,
           'readiness_receipt':str(receipt_path.relative_to(root)),'readiness_sha256':digest(receipt_path),
           'target_binding_sha256':digest(binding),'applications_closed_acknowledged':True,
           'claimed_at_utc':datetime.now(UTC).isoformat()}
    claim_hash=claim_once(base/'claims'/f'{dataset}.json',claim)
    if launch is None:
        from energy_benchmark.benchmark.observer_pilot import launch_worker
        launch=launch_worker
    return dispatch(plan,output,claim_hash,digest(binding),launch=launch)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--register',action='store_true',help='File-only registration; no hardware access')
    modes.add_argument('--bind-target',action='store_true',help='Read-only target identity only; no model/energy read')
    modes.add_argument('--run',action='store_true',help='Later owner-only launch; requires bound target and raw-linked readiness')
    modes.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--dataset',choices=DATASETS)
    parser.add_argument('--applications-closed',action='store_true')
    parser.add_argument('--readiness-receipt',type=Path)
    args=parser.parse_args(argv)
    if (args.bind_target or args.run) and not args.dataset:parser.error('Select --dataset explicitly')
    if args.run and (not args.applications_closed or not args.readiness_receipt):
        parser.error('--run requires --applications-closed and --readiness-receipt')
    if not args.run and (args.applications_closed or args.readiness_receipt):parser.error('Launch options apply only to --run')
    if args.register:result=register()
    elif args.bind_target:result=bind_target(args.dataset)
    elif args.run:result=run(args.dataset,args.readiness_receipt,applications_closed=args.applications_closed)
    elif args.worker:result=worker(args.worker)
    elif args.dataset:
        plan=check(dataset=args.dataset);result={'status':plan['status'],'dataset':args.dataset,'planned_runs':len(plan['schedule']),'execution_performed':False}
    else:result=check()
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
