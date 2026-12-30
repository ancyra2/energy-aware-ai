"""Owner-run eight-job GPU endpoint pilot; default invocation only seals a plan."""
from dataclasses import asdict
from datetime import UTC, datetime
import argparse
import json
from pathlib import Path
import os
import shutil
import time
from uuid import uuid4

import yaml

from energy_benchmark.benchmark.intel_cpu_suite import digest, power_context, paired_summary
from energy_benchmark.benchmark.observer_pilot import launch_worker, save
from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter, account_gpu_energy
from energy_benchmark.results.writer import write_document
from energy_benchmark.telemetry.base import TelemetryProvider, TelemetrySample

ROOT = Path(__file__).resolve().parents[3]
MODULE = 'energy_benchmark.benchmark.nvidia_gpu_pilot'
POLICY = dict(dtype='float32', autocast=False, cuda_matmul_allow_tf32=False,
              cudnn_allow_tf32=False, cudnn_benchmark=False, cudnn_deterministic=False)


def schedule(config):
    fixed = dict(protocol_id='nvidia-gpu-endpoint-observer-pilot-v1',
        expected_gpu_name='NVIDIA GeForce RTX 3050 Laptop GPU',
        models=['resnet18', 'mobilenet_v3_small'], threads=4, warmup_images=40,
        panel_images=100, panel_cycles=3, thermal_admission=False, cooldown_seconds=0,
        worker_timeout_seconds=1800, output_directory='artifacts/results/nvidia-gpu-observer-pilot')
    if config != fixed or any(type(config[k]) is not type(v) for k, v in fixed.items()):
        raise ValueError('Unregistered GPU pilot configuration')
    jobs = []
    for round_index in range(2):
        models = config['models'] if round_index == 0 else list(reversed(config['models']))
        for model in models:
            for treatment in (('off', 'on') if round_index == 0 else ('on', 'off')):
                jobs.append(dict(sequence_index=len(jobs)+1, model=model, batch_size=1,
                    warmup=40, iterations=300, round=round_index+1,
                    pair_id=f'{model}-pair-{round_index+1}', treatment=treatment))
    return jobs


def prepare(root=ROOT):
    config = yaml.safe_load((root/'configs/nvidia_gpu_observer_pilot.yaml').read_text())
    jobs = schedule(config)
    runtime = yaml.safe_load((root/'configs/laptop_smoke.yaml').read_text())
    if runtime['precision_policy'] != POLICY:
        raise ValueError('Unexpected FP32 policy')
    transferred = json.loads((root/'docs/portability/laptop-transfer-20261019.json').read_text())['checkpoints']
    checkpoints = {}
    for name in config['models']:
        row, = [r for r in transferred if r['model'] == name]
        cp = root/row['path']
        if digest(cp) != row['sha256']:
            raise ValueError('Checkpoint changed: '+name)
        group, = [g for g in runtime['groups'] if root/g['checkpoint_root']/name/'best_checkpoint.pt' == cp]
        checkpoints[name] = dict(path=row['path'], sha256=row['sha256'], audit=group['checkpoint_audit'])
    paths = [root/'configs/nvidia_gpu_observer_pilot.yaml', root/'configs/laptop_smoke.yaml',
        root/'docs/portability/laptop-transfer-20261019.json', root/'docs/NVIDIA_GPU_OBSERVER_PILOT.md',
        root/runtime['manifest'], root/runtime['binding']]
    paths += [root/cp['audit'] for cp in checkpoints.values()]
    paths += list((root/'src').rglob('*.py'))
    return dict(schema_version='1.0', protocol_id=config['protocol_id'], config=config,
        runtime=runtime, checkpoints=checkpoints, schedule=jobs,
        input_hashes={str(p.relative_to(root)): digest(p) for p in sorted(set(paths))},
        status='planned_only_no_hardware_workload', campaign_execution_enabled=False)


def verify(root, plan, entry):
    if plan['schedule'] != schedule(plan['config']) or entry not in plan['schedule']:
        raise ValueError('Unregistered GPU job')
    if plan['runtime']['precision_policy'] != POLICY:
        raise ValueError('Unexpected FP32 policy')
    for name, expected in plan['input_hashes'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError('Pinned input changed: '+name)
    cp = plan['checkpoints'][entry['model']]
    if digest(root/cp['path']) != cp['sha256']:
        raise ValueError('Pinned checkpoint changed')


class TreatmentTelemetry(TelemetryProvider):
    """Both arms read GPU temperatures; only on reads measured energy endpoints."""
    def __init__(self, counter, enabled):
        self.counter, self.enabled = counter, enabled
        self.count = 0
        self.start = self.end = None
        self.energy_error = None
        self.boundaries, self.endpoint_calls = [], []

    @property
    def capabilities(self):
        # GPU temperature is a separate sidecar field, never CPU temperature.
        return {}

    def read_endpoint(self, phase):
        before = time.perf_counter_ns()
        try:
            return self.counter.read() if self.enabled else None
        finally:
            self.endpoint_calls.append(dict(phase=phase, before_ns=before,
                after_ns=time.perf_counter_ns(), counter_read_requested=self.enabled))

    def start_energy(self):
        self.start = self.read_endpoint('start')

    def sample(self):
        if self.count == 2:
            try:
                self.end = self.read_endpoint('end')
            except (OSError, ValueError) as error:
                self.energy_error = f'{type(error).__name__}: {error}'
        self.count += 1
        before = time.perf_counter_ns()
        try:
            temperature, reason = self.counter.temperature(), None
        except (OSError, ValueError) as error:
            temperature, reason = None, f'{type(error).__name__}: {error}'
        self.boundaries.append(dict(gpu_temperature_c=temperature, reason=reason,
            read_before_ns=before, read_after_ns=time.perf_counter_ns()))
        return TelemetrySample(timestamp_monotonic_s=time.monotonic(),
            timestamp_utc=datetime.now(UTC).isoformat())

    def close(self):
        pass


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
        if torch.cuda.get_device_name(0) != plan['config']['expected_gpu_name']:
            raise ValueError('Unexpected CUDA GPU')
        counter = NvidiaCounter(plan['config']['expected_gpu_name'])
        # Identical pre-load capability read in BOTH treatments, outside workload.
        counter.read()
        telemetry = TreatmentTelemetry(counter, entry['treatment'] == 'on')
        runtime, cp = plan['runtime'], plan['checkpoints'][entry['model']]
        cfg = RealDataConfig(batch_size=1, warmup=40, iterations=300, threads=4,
            device='cuda', environment_label=plan['protocol_id']+'-'+entry['treatment'])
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
        if telemetry.count != 3 or len(anchors) != 2 or result['statistics']['measured_images'] != 300:
            raise ValueError('Unexpected callback lifecycle/image denominator; inference retained')
        if [i for b in result['batches'] for i in b['sample_ids']] != result['dataset']['panel_sample_ids']*3:
            raise ValueError('Unexpected ordered image identities; inference retained')
        if not telemetry.enabled:
            energy = dict(status='not_requested_observer_off', energy_j=None)
        elif telemetry.end is None:
            energy = dict(status='unavailable', energy_j=None, reason=telemetry.energy_error,
                start=asdict(telemetry.start) if telemetry.start else None, end=None)
        else:
            energy = account_gpu_energy(telemetry.start, telemetry.end, *anchors, 300)
        outcome = dict(schema_version='1.0', result_type='nvidia_gpu_endpoint_pilot_run',
            status='completed' if not telemetry.enabled or energy['energy_j'] is not None else 'energy_unavailable',
            entry=entry, worker_pid=os.getpid(), run_id=result['run_id'],
            inference_json=str(jp), inference_csv=str(csvp), energy=energy, statistics=result['statistics'],
            checkpoint_sha256=result['runtime_metadata']['checkpoint_sha256'],
            dataset={k:result['dataset'][k] for k in ('manifest_sha256','assignment_sha256',
                'split_sha256','panel_sample_ids','unique_measured_images','completed_panel_cycles')},
            temperatures_c=[x['gpu_temperature_c'] for x in telemetry.boundaries],
            gpu_temperature_boundaries=telemetry.boundaries, endpoint_call_envelopes_ns=telemetry.endpoint_calls,
            pipeline_anchors_ns=anchors, gpu_identity=dict(name=counter.name,uuid=counter.uuid,driver=counter.driver),
            power_context_before=before_power,power_context_after=power_context(),
            input_hashes=plan['input_hashes'], thermal_admission=False,local_physical_validation=False)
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


def summarize_pairs(attempts):
    records = paired_summary(attempts)
    for record in records:
        if record['status'] != 'completed':
            continue
        outcomes = {a['treatment']: a['outcome'] for a in attempts if a['pair_id'] == record['pair_id']}
        if outcomes['off']['gpu_identity'] != outcomes['on']['gpu_identity']:
            record.update(status='invalid', reason='Paired GPU identity differs')
        record['gpu_identity'] = {k: v['gpu_identity'] for k,v in outcomes.items()}
        record['endpoint_callback_ms'] = {k: {
            c['phase']: (c['after_ns']-c['before_ns'])/1e6
            for c in v['endpoint_call_envelopes_ns']} for k,v in outcomes.items()}
        record['on_energy'] = outcomes['on']['energy']
    return records


def execute(plan, root=ROOT, *, launch=launch_worker):
    jobs = schedule(plan['config'])
    if plan['schedule'] != jobs:
        raise ValueError('Only registered eight-job pilot is executable')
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
    summary=dict(schema_version='1.0',result_type='nvidia_gpu_endpoint_pilot',status='running',
        reason=None,schedule=jobs,attempts=[],pairs=[],full_campaign_performed=False,
        thermal_admission=False,cooldown_seconds=0)
    def publish():
        summary['pairs']=summarize_pairs(summary['attempts'])
        summary['completed_count']=sum(a['status']=='completed' for a in summary['attempts'])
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
            print(f"GPU pilot {entry['sequence_index']}/8: {entry['model']} energy {entry['treatment']}",flush=True)
            launch(directory/'job.json',plan['config']['worker_timeout_seconds'],module=MODULE)
            outcome=json.loads((directory/'outcome.json').read_text())
            if outcome['entry']!=entry:
                raise ValueError('Worker identity differs from scheduled entry')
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
        summary_file=str(folder/'summary.json'),pairs=summary['pairs'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    plan=prepare()
    print(json.dumps(execute(plan) if args.run else plan,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
