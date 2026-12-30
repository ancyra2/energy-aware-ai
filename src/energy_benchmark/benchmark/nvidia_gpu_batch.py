"""Separately registered owner-run 12-job GPU batch confirmation pilot."""
from dataclasses import asdict
from datetime import UTC, datetime
import argparse
import json
import math
from pathlib import Path
import os
import shutil
import statistics
from uuid import uuid4

import yaml

from energy_benchmark.benchmark import nvidia_gpu_pilot as boundary
from energy_benchmark.benchmark.nvidia_gpu_pilot import TreatmentTelemetry, POLICY
from energy_benchmark.benchmark.intel_cpu_suite import digest, power_context
from energy_benchmark.benchmark.observer_pilot import launch_worker, save
from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter, account_gpu_energy
from energy_benchmark.results.writer import write_document

ROOT = Path(__file__).resolve().parents[3]
MODULE = 'energy_benchmark.benchmark.nvidia_gpu_batch'
EVIDENCE = 'artifacts/results/nvidia-gpu-window-pilot/20261031T182245390164_c31d3a1fe5334dfc88a5c1abd3863c14/summary.json'


def schedule(config):
    fixed=dict(protocol_id='nvidia-gpu-batch-confirmation-v1',
        expected_gpu_name='NVIDIA GeForce RTX 3050 Laptop GPU',
        models=['resnet18','mobilenet_v3_small'],batch_sizes=[2,4],
        measured_images=12000,repeats=3,threads=4,warmup_images=40,panel_images=100,
        worker_timeout_seconds=1800,thermal_admission=False,cooldown_seconds=0,
        output_directory='artifacts/results/nvidia-gpu-batch-pilot')
    if config!=fixed or any(type(config[k]) is not type(v) for k,v in fixed.items()):
        raise ValueError('Unregistered GPU batch protocol')
    if any(type(x) is not int for x in config['batch_sizes']):
        raise ValueError('Batch sizes must be integers')
    jobs=[]
    for round_index in range(3):
        batches=config['batch_sizes'] if round_index%2==0 else list(reversed(config['batch_sizes']))
        for block,batch in enumerate(batches):
            # Vary model order within each batch across rounds as well as batch order.
            models=config['models'] if (block+int(round_index==2))%2==0 else list(reversed(config['models']))
            for name in models:
                jobs.append(dict(sequence_index=len(jobs)+1,model=name,batch_size=batch,
                    warmup=40//batch,iterations=12000//batch,processed_images=12000,
                    panel_cycles=120,round=round_index+1,treatment='on'))
    return jobs


def prepare(root=ROOT):
    # Reuse checkpoint/runtime resolution only. Old pilot source and config remain intact.
    base=boundary.prepare(root)
    config=yaml.safe_load((root/'configs/nvidia_gpu_batch_pilot.yaml').read_text())
    jobs=schedule(config)
    evidence=json.loads((root/EVIDENCE).read_text())
    if evidence['status']!='completed' or evidence['completed_count']!=18:
        raise ValueError('Entry window pilot is incomplete')
    identities=[a['outcome']['gpu_identity'] for a in evidence['attempts']]
    if len(identities)!=18 or any(i!=identities[0] for i in identities):
        raise ValueError('Entry evidence GPU identity differs')
    paths=[root/'configs/nvidia_gpu_batch_pilot.yaml',root/'docs/NVIDIA_GPU_BATCH_PILOT.md',
           root/EVIDENCE,root/'docs/analysis/nvidia-gpu-window-pilot-20261031/verification.json']
    hashes=dict(base['input_hashes'])
    hashes.update({str(p.relative_to(root)):digest(p) for p in paths})
    return dict(schema_version='1.0',protocol_id=config['protocol_id'],config=config,
        runtime=base['runtime'],checkpoints=base['checkpoints'],schedule=jobs,
        expected_gpu_identity=identities[0],input_hashes=hashes,
        status='planned_only_no_hardware_workload',campaign_execution_enabled=False,
        sensor_update_latency_known=False,automatic_window_selection=False)


def verify(root,plan,entry):
    if plan['protocol_id']!=plan['config']['protocol_id'] or plan['schedule']!=schedule(plan['config']) or entry not in plan['schedule']:
        raise ValueError('Unregistered GPU batch job')
    if plan['runtime']['precision_policy']!=POLICY:
        raise ValueError('Unexpected FP32 policy')
    for name,expected in plan['input_hashes'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path)!=expected:
            raise ValueError('Pinned input changed: '+name)
    cp=plan['checkpoints'][entry['model']]
    if digest(root/cp['path'])!=cp['sha256']:
        raise ValueError('Pinned checkpoint changed')


def worker(job_path, root=ROOT):
    job_path = Path(job_path)
    job = json.loads(job_path.read_text())
    plan, entry = job['plan'], job['entry']
    counter = telemetry = None
    anchors, old = [], None
    started = datetime.now(UTC).isoformat()
    try:
        verify(root, plan, entry)
        import platform
        import torch
        from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
        from energy_benchmark.results.real_data import write_real_result
        from energy_benchmark.telemetry.system_info import SystemInfoCollector
        if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
            raise ValueError('Requires native Linux x86_64')
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('Requires exactly one CUDA GPU; no CPU fallback')
        if str(torch.__version__) != '2.14.0+cu126' or torch.version.cuda != '12.6':
            raise ValueError('Unexpected CUDA runtime build')
        if torch.cuda.get_device_name(0) != plan['config']['expected_gpu_name']:
            raise ValueError('Unexpected CUDA GPU')
        counter = NvidiaCounter(plan['config']['expected_gpu_name'])
        if dict(name=counter.name,uuid=counter.uuid,driver=counter.driver) != plan['expected_gpu_identity']:
            raise ValueError('GPU UUID/driver differs from registered entry evidence')
        # Capability access is checked before checkpoint loading, outside measured work.
        counter.read()
        telemetry = TreatmentTelemetry(counter, True)
        runtime, cp = plan['runtime'], plan['checkpoints'][entry['model']]
        cfg = RealDataConfig(batch_size=entry['batch_size'], warmup=entry['warmup'], iterations=entry['iterations'], threads=4,
            device='cuda', environment_label=f"{plan['protocol_id']}-batch-{entry['batch_size']}")
        old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
               torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        before_power = power_context()
        with torch.autocast(device_type='cuda', enabled=False):
            result = run_real_data(cfg, root/cp['path'], root/cp['audit'],
                root/runtime['manifest'], root/runtime['binding'], root/runtime['dataset_root'],
                telemetry, SystemInfoCollector().collect(), before_measured=telemetry.start_energy,
                after_measured=lambda a,b: anchors.extend([a,b]), panel_images=100)
        jp, csvp = write_real_result(result, job_path.parent)
        actual = result['statistics']['measured_images']
        if telemetry.count != 3 or len(anchors) != 2 or actual != entry['processed_images']:
            raise ValueError('Unexpected callback lifecycle/image denominator; inference retained')
        if (result['statistics']['measured_batches'] != entry['iterations']
                or any(b['batch_size_actual'] != entry['batch_size'] for b in result['batches'])
                or result['dataset']['unique_measured_images'] != 100
                or result['dataset']['completed_panel_cycles'] != 120):
            raise ValueError('Unexpected batch/panel coverage; inference retained')
        if [i for b in result['batches'] for i in b['sample_ids']] != result['dataset']['panel_sample_ids']*entry['panel_cycles']:
            raise ValueError('Unexpected ordered image identities; inference retained')
        if telemetry.end is None:
            energy = dict(status='unavailable', energy_j=None, reason=telemetry.energy_error,
                start=asdict(telemetry.start) if telemetry.start else None, end=None)
        else:
            energy = account_gpu_energy(telemetry.start, telemetry.end, *anchors, actual)
        outcome = dict(schema_version='1.0', result_type='nvidia_gpu_batch_confirmation_run',
            status='completed' if energy['energy_j'] is not None else 'energy_unavailable',
            entry=entry, worker_pid=os.getpid(), run_id=result['run_id'],
            inference_json=str(jp), inference_csv=str(csvp), energy=energy, statistics=result['statistics'],
            checkpoint_sha256=result['runtime_metadata']['checkpoint_sha256'],
            dataset={k:result['dataset'][k] for k in ('manifest_sha256','assignment_sha256',
                'split_sha256','panel_sample_ids','unique_measured_images','completed_panel_cycles')},
            temperatures_c=[x['gpu_temperature_c'] for x in telemetry.boundaries],
            gpu_temperature_boundaries=telemetry.boundaries, endpoint_call_envelopes_ns=telemetry.endpoint_calls,
            pipeline_anchors_ns=anchors, gpu_identity=dict(name=counter.name,uuid=counter.uuid,driver=counter.driver),
            power_context_before=before_power,power_context_after=power_context(),
            input_hashes=plan['input_hashes'], thermal_admission=False,local_physical_validation=False,
            processed_images=actual, unique_images=result['dataset']['unique_measured_images'],
            panel_cycles=entry['panel_cycles'])
        save(job_path.parent/'outcome.json',outcome)
        return outcome
    except BaseException as error:
        write_document(dict(schema_version='1.0',status='aborted',entry=entry,
            reason=f'{type(error).__name__}: {error}',pipeline_anchors_ns=anchors,
            start=asdict(telemetry.start) if telemetry and telemetry.start else None,
            end=asdict(telemetry.end) if telemetry and telemetry.end else None,
            gpu_temperature_boundaries=telemetry.boundaries if telemetry else []),
            job_path.parent,started,'aborted')
        raise
    finally:
        if old is not None:
            (torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)=old
        if counter is not None:
            counter.close()


def describe(values):
    if not values:
        return dict(n=0,values=[],mean=None,sample_sd=None,sample_cv_percent=None,
            reason='No completed values')
    if any(not math.isfinite(v) or v<=0 for v in values):
        raise ValueError('Nonpositive/nonfinite window metric')
    mean=statistics.mean(values)
    sd=statistics.stdev(values) if len(values)>1 else None
    return dict(n=len(values),values=values,mean=mean,sample_sd=sd,
        sample_cv_percent=100*sd/mean if sd is not None else None,
        reason=None if sd is not None else 'At least two completed repeats required for sample SD/CV')


def group_summary(attempts,config):
    groups=[]
    for name in config['models']:
        for batch in config['batch_sizes']:
            rows=[a['outcome'] for a in attempts if a['model']==name and a['batch_size']==batch
                  and a['status']=='completed']
            metrics={}
            for label,values in (
                ('device_energy_j_per_image',[r['energy']['energy_j_per_processed_image'] for r in rows]),
                ('pipeline_ms_per_image',[1000*r['statistics']['wall_clock_measured_duration_s']/12000 for r in rows]),
                ('mean_forward_batch_ms',[r['statistics']['mean_latency_ms'] for r in rows]),
                ('forward_ms_per_image',[1000*r['statistics']['summed_inference_duration_s']/12000 for r in rows])):
                metrics[label]=describe(values)
            groups.append(dict(model=name,batch_size=batch,processed_images=12000,unique_images=100,
                expected_repeats=3,completed_repeats=len(rows),
                status='completed' if len(rows)==3 else 'incomplete',metrics=metrics,
                runs=[dict(run_id=r['run_id'],round=r['entry']['round'],
                    pipeline_s=r['statistics']['wall_clock_measured_duration_s'],
                    energy_j=r['energy']['energy_j'],gpu_temperatures_c=r['temperatures_c'],
                    boundary_gap_upper_bound_s=r['energy']['boundary_gap_upper_bound_s'],
                    endpoint_callback_ms=[(c['after_ns']-c['before_ns'])/1e6 for c in r['endpoint_call_envelopes_ns']]) for r in rows]))
    return groups


def execute(plan,root=ROOT,*,launch=launch_worker):
    jobs=schedule(plan['config'])
    if len(jobs)!=12 or plan['schedule']!=jobs:
        raise ValueError('Only registered twelve-job batch pilot is executable')
    verify(root,plan,jobs[0])
    folder=root/plan['config']['output_directory']/(datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')+'_'+uuid4().hex)
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'plan.json',plan)
    for name,expected in plan['input_hashes'].items():
        destination=folder/'inputs'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,destination)
        if digest(destination)!=expected:
            raise ValueError('Source changed during snapshot: '+name)
    summary=dict(schema_version='1.0',result_type='nvidia_gpu_batch_confirmation',
        status='running',reason=None,schedule=jobs,attempts=[],groups=[],
        full_campaign_performed=False,thermal_admission=False,cooldown_seconds=0,
        automatic_window_selection=False,sensor_update_latency_known=False)
    def publish():
        summary['groups']=group_summary(summary['attempts'],plan['config'])
        summary['completed_count']=sum(a['status']=='completed' for a in summary['attempts'])
        summary['failed_count']=sum(a['status']!='completed' for a in summary['attempts'])
        summary['not_attempted_count']=len(jobs)-len(summary['attempts'])
        temporary=folder/'summary.tmp'
        temporary.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        temporary.replace(folder/'summary.json')
    publish()
    for entry in jobs:
        directory=folder/f"attempt_{entry['sequence_index']:03d}"
        directory.mkdir()
        save(directory/'job.json',dict(plan=plan,entry=entry))
        attempt=dict(**entry,status='aborted',reason=None)
        try:
            verify(root,plan,entry)
            print(f"GPU batch {entry['sequence_index']}/12: {entry['model']} batch {entry['batch_size']}, round {entry['round']}",flush=True)
            launch(directory/'job.json',plan['config']['worker_timeout_seconds'],module=MODULE)
            outcome=json.loads((directory/'outcome.json').read_text())
            if outcome['entry']!=entry or outcome['processed_images']!=entry['processed_images']:
                raise ValueError('Worker identity/count differs from scheduled entry')
            if outcome['gpu_identity']!=plan['expected_gpu_identity']:
                raise ValueError('Worker GPU UUID/driver differs from registration')
            attempt.update(status=outcome['status'],outcome=outcome,reason=outcome.get('energy',{}).get('reason'))
        except (Exception,KeyboardInterrupt) as error:
            attempt.update(status='aborted',reason=f'{type(error).__name__}: {error}')
        summary['attempts'].append(attempt)
        if attempt['status']!='completed':
            summary.update(status='aborted',reason=attempt['reason'])
            publish()
            break
        publish()
    else:
        summary['status']='completed'
        publish()
    return dict(status=summary['status'],completed_count=summary['completed_count'],
        failed_count=summary['failed_count'],not_attempted_count=summary['not_attempted_count'],
        summary_file=str(folder/'summary.json'),groups=summary['groups'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    plan=prepare()
    result=execute(plan) if args.run else dict(status=plan['status'],protocol_id=plan['protocol_id'],
        schedule=plan['schedule'],job_count=12,total_measured_images=144000,
        thermal_admission=False,cooldown_seconds=0,campaign_execution_enabled=False,
        automatic_window_selection=False)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()

