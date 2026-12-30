"""Owner-run 60 short GPU memory checks; main campaign is a non-executable draft."""
import argparse
from datetime import UTC,datetime
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from uuid import uuid4

import yaml

from energy_benchmark.benchmark import intel_cpu_suite as inputs
from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario
from energy_benchmark.benchmark.nvidia_gpu_pilot import TreatmentTelemetry,POLICY
from energy_benchmark.benchmark.observer_pilot import launch_worker,save
from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter
from energy_benchmark.models.checkpoint import CHECKPOINT_MODELS

ROOT=Path(__file__).resolve().parents[3]
MODULE='energy_benchmark.benchmark.nvidia_gpu_feasibility'
EVIDENCE='artifacts/results/nvidia-gpu-batch-pilot/20261031T183733293932_5518d233e80846ccb7141e7de9b8cbe5/summary.json'


def schedules(config):
    fixed=dict(protocol_id='nvidia-gpu-memory-feasibility-v1',models=list(CHECKPOINT_MODELS),
        batch_sizes=[1,2,4],warmup_images=40,measured_images=8,panel_images=100,threads=4,
        worker_timeout_seconds=1800,thermal_admission=False,cooldown_seconds=0,
        output_directory='artifacts/results/nvidia-gpu-feasibility',draft_measured_images=12000,draft_repeats=3)
    if config!=fixed or any(type(config[k]) is not type(v) for k,v in fixed.items()):
        raise ValueError('Unregistered GPU feasibility protocol')
    if any(type(b) is not int for b in config['batch_sizes']):
        raise ValueError('Batch sizes must be integers')
    scan=[dict(sequence_index=i*3+j+1,model=name,batch_size=b,warmup=40//b,
        iterations=8//b,processed_images=8) for i,name in enumerate(config['models'])
        for j,b in enumerate(config['batch_sizes'])]
    options=SimpleNamespace(models=tuple(config['models']),repeats=3,panel_images=100,
        panel_cycles=120,order_strategy='rotate')
    draft=MultiModelBatchScenario((1,2,4),40).plan(options)
    return scan,draft


def prepare(root=ROOT):
    # Read-only transfer/checkpoint resolution; no CPU/GPU sensor or model access.
    base=inputs.prepare(root)
    config=yaml.safe_load((root/'configs/nvidia_gpu_feasibility.yaml').read_text())
    scan,draft=schedules(config)
    if list(base['checkpoints'])!=config['models'] or base['runtime']['precision_policy']!=POLICY:
        raise ValueError('Transferred models/runtime differ from registered GPU plan')
    evidence=json.loads((root/EVIDENCE).read_text())
    if evidence['status']!='completed' or evidence['completed_count']!=12:
        raise ValueError('Entry batch confirmation is incomplete')
    identities=[a['outcome']['gpu_identity'] for a in evidence['attempts']]
    if len(identities)!=12 or any(x!=identities[0] for x in identities):
        raise ValueError('Entry GPU identity mismatch')
    paths=[root/'configs/nvidia_gpu_feasibility.yaml',root/'docs/NVIDIA_GPU_FEASIBILITY.md',
        root/'docs/NVIDIA_GPU_CAMPAIGN_DRAFT.md',root/EVIDENCE,
        root/'docs/analysis/nvidia-gpu-batch-pilot-20261031/verification.json']
    hashes=dict(base['input_hashes'])
    hashes.update({str(p.relative_to(root)):inputs.digest(p) for p in paths})
    return dict(schema_version='1.0',protocol_id=config['protocol_id'],config=config,
        runtime=base['runtime'],checkpoints=base['checkpoints'],schedule=scan,
        expected_gpu_identity=identities[0],input_hashes=hashes,main_campaign_draft=draft,
        status='planned_only_no_hardware_workload',campaign_execution_enabled=False,
        energy_collection=False)


def verify(root,plan,entry):
    scan,draft=schedules(plan['config'])
    if plan['schedule']!=scan or plan['main_campaign_draft']!=draft or entry not in scan:
        raise ValueError('Unregistered GPU feasibility entry')
    if plan['protocol_id']!=plan['config']['protocol_id'] or plan['runtime']['precision_policy']!=POLICY:
        raise ValueError('Unexpected GPU runtime policy')
    for name,expected in plan['input_hashes'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or inputs.digest(p)!=expected:
            raise ValueError('Pinned input changed: '+name)
    cp=plan['checkpoints'][entry['model']]
    if inputs.digest(root/cp['path'])!=cp['sha256']:
        raise ValueError('Pinned checkpoint changed')


def memory_snapshot(torch):
    """Allocator peaks are not total device usage; global free is a boundary read."""
    record={}
    for name,call in [('peak_tensor_allocated_bytes',torch.cuda.max_memory_allocated),
                      ('peak_allocator_reserved_bytes',torch.cuda.max_memory_reserved),
                      ('global_free_total_bytes',torch.cuda.mem_get_info)]:
        try:
            value=call(0)
            record[name]=list(value) if isinstance(value,tuple) else int(value)
        except Exception as error:
            record[name]=None
            record[name+'_reason']=f'{type(error).__name__}: {error}'
    return record


def worker(job_path,root=ROOT):
    path=Path(job_path);job=json.loads(path.read_text());plan,entry=job['plan'],job['entry']
    counter=telemetry=torch=old=None
    memory_before=None
    memory_tracking_started=False
    outcome=dict(schema_version='1.0',result_type='nvidia_gpu_memory_feasibility_run',entry=entry,
        worker_pid=os.getpid(),status='aborted',reason=None,energy_collection=False,
        checkpoint_sha256=plan['checkpoints'][entry['model']]['sha256'],input_hashes=plan['input_hashes'])
    try:
        verify(root,plan,entry)
        import platform
        import torch
        from energy_benchmark.benchmark.real_data import RealDataConfig,run_real_data
        from energy_benchmark.results.real_data import write_real_result
        from energy_benchmark.telemetry.system_info import SystemInfoCollector
        if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
            raise ValueError('Requires native Linux x86_64')
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise ValueError('Requires exactly one CUDA GPU; no fallback')
        if str(torch.__version__)!='2.14.0+cu126' or torch.version.cuda!='12.6':
            raise ValueError('Unexpected CUDA build')
        if torch.cuda.get_device_name(0)!=plan['expected_gpu_identity']['name']:
            raise ValueError('Unexpected CUDA device')
        counter=NvidiaCounter(plan['expected_gpu_identity']['name'])
        identity=dict(name=counter.name,uuid=counter.uuid,driver=counter.driver)
        if identity!=plan['expected_gpu_identity']:
            raise ValueError('GPU identity/driver differs from registration')
        outcome['gpu_identity']=identity
        # Temperature only: no cumulative-energy capability/accounting reads.
        telemetry=TreatmentTelemetry(counter,False)
        old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=False
        memory_tracking_started=True
        memory_before=memory_snapshot(torch)
        torch.cuda.reset_peak_memory_stats(0)
        cfg=RealDataConfig(batch_size=entry['batch_size'],warmup=entry['warmup'],
            iterations=entry['iterations'],threads=4,device='cuda',environment_label=plan['protocol_id'])
        runtime=plan['runtime'];cp=plan['checkpoints'][entry['model']]
        outcome['power_context_before']=inputs.power_context()
        with torch.autocast(device_type='cuda',enabled=False):
            result=run_real_data(cfg,root/cp['path'],root/cp['audit'],root/runtime['manifest'],
                root/runtime['binding'],root/runtime['dataset_root'],telemetry,
                SystemInfoCollector().collect(),panel_images=100)
        jp,csvp=write_real_result(result,path.parent)
        outcome.update(inference_json=str(jp),inference_csv=str(csvp),run_id=result['run_id'])
        stats=result['statistics'];dataset=result['dataset']
        ids=[i for batch in result['batches'] for i in batch['sample_ids']]
        if (stats['measured_images']!=8 or stats['measured_batches']!=entry['iterations']
                or ids!=dataset['panel_sample_ids'][:8] or len(set(ids))!=8
                or any(b['batch_size_actual']!=entry['batch_size'] for b in result['batches'])):
            raise ValueError('Unexpected feasibility batch/image coverage; inference retained')
        outcome.update(status='completed',processed_images=8,measured_batches=entry['iterations'],
            output_shape_verified_by_runner=True,statistics_scope='development only; not energy/campaign evidence')
    except BaseException as error:
        oom=torch is not None and isinstance(error,torch.OutOfMemoryError)
        outcome.update(status='out_of_memory' if oom else 'aborted',reason=f'{type(error).__name__}: {error}')
        if not oom:
            raise
    finally:
        outcome['memory_before']=memory_before
        outcome['memory_after']=memory_snapshot(torch) if memory_tracking_started else None
        if outcome['status']=='completed' and any(outcome['memory_after'][k] is None for k in
                ('peak_tensor_allocated_bytes','peak_allocator_reserved_bytes')):
            outcome.update(status='memory_unavailable',reason='Allocator peak measurement unavailable; see per-field reasons')
        outcome['gpu_temperature_boundaries']=telemetry.boundaries if telemetry else []
        outcome['power_context_after']=inputs.power_context()
        if old is not None:
            (torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)=old
        if counter is not None:counter.close()
        save(path.parent/'outcome.json',outcome)
    return outcome


def execute(plan,root=ROOT,*,launch=launch_worker):
    scan,_=schedules(plan['config'])
    if plan['schedule']!=scan or len(scan)!=60:
        raise ValueError('Only the registered sixty short feasibility jobs are executable')
    verify(root,plan,scan[0])
    folder=root/plan['config']['output_directory']/(datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')+'_'+uuid4().hex)
    folder.mkdir(parents=True,exist_ok=False);save(folder/'plan.json',plan)
    for name,expected in plan['input_hashes'].items():
        dest=folder/'inputs'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,dest)
        if inputs.digest(dest)!=expected:raise ValueError('Source changed during snapshot: '+name)
    summary=dict(schema_version='1.0',result_type='nvidia_gpu_memory_feasibility',status='running',
        attempts=[],reason=None,energy_collection=False,main_campaign_enabled=False)
    def publish():
        summary['completed_count']=sum(a['status']=='completed' for a in summary['attempts'])
        summary['out_of_memory_count']=sum(a['status']=='out_of_memory' for a in summary['attempts'])
        summary['failed_count']=len(summary['attempts'])-summary['completed_count']
        summary['not_attempted_count']=60-len(summary['attempts'])
        temp=folder/'summary.tmp';temp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        temp.replace(folder/'summary.json')
    publish()
    for entry in scan:
        directory=folder/f"attempt_{entry['sequence_index']:03d}";directory.mkdir()
        save(directory/'job.json',dict(plan=plan,entry=entry))
        attempt=dict(**entry,status='aborted',reason=None)
        try:
            verify(root,plan,entry)
            print(f"GPU feasibility {entry['sequence_index']}/60: {entry['model']} batch {entry['batch_size']}",flush=True)
            launch(directory/'job.json',1800,module=MODULE)
            outcome=json.loads((directory/'outcome.json').read_text())
            if outcome['entry']!=entry or outcome.get('gpu_identity')!=plan['expected_gpu_identity']:
                raise ValueError('Worker identity differs')
            attempt.update(status=outcome['status'],reason=outcome['reason'],outcome=outcome)
        except (Exception,KeyboardInterrupt) as error:
            attempt.update(status='aborted',reason=f'{type(error).__name__}: {error}')
            if (directory/'outcome.json').is_file():
                attempt['outcome']=json.loads((directory/'outcome.json').read_text())
        summary['attempts'].append(attempt)
        if attempt['status'] not in ('completed','out_of_memory'):
            summary.update(status='aborted',reason=attempt['reason']);publish();break
        publish()
    else:
        summary['status']='completed' if summary['failed_count']==0 else 'completed_with_unavailable_conditions'
        publish()
    return {k:summary[k] for k in ('status','completed_count','failed_count','out_of_memory_count','not_attempted_count')} | dict(summary_file=str(folder/'summary.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS);args=parser.parse_args()
    if args.worker:worker(args.worker);return
    plan=prepare()
    result=execute(plan) if args.run else dict(status=plan['status'],job_count=60,
        measured_images_per_job=8,warmup_images_per_job=40,energy_collection=False,
        main_campaign_draft_job_count=len(plan['main_campaign_draft']),main_campaign_enabled=False)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
