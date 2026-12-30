"""Single-use, owner-run large-batch GPU memory pilot; no energy or main campaign."""
import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import yaml

from energy_benchmark.benchmark import nvidia_gpu_matched_campaign as base
from energy_benchmark.benchmark.nvidia_gpu_feasibility import memory_snapshot
from energy_benchmark.benchmark.nvidia_gpu_pilot import TreatmentTelemetry, POLICY
from energy_benchmark.benchmark.observer_pilot import launch_worker, save
from energy_benchmark.benchmark.intel_cpu_suite import digest, power_context
from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter
from energy_benchmark.models.checkpoint import CHECKPOINT_MODELS

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = 'nvidia-large-batch-memory-pilot-v2'
MODULE = 'energy_benchmark.benchmark.nvidia_large_batch_feasibility_v2'
REGISTRATION = Path('artifacts/registrations') / PROTOCOL
CONFIG = 'configs/nvidia_large_batch_feasibility_v2.yaml'
DOC = 'docs/NVIDIA_LARGE_BATCH_FEASIBILITY_V2.md'
REVIEW = 'docs/analysis/nvidia-large-batch-design-v2-20261103/REPORT.md'
BASE_PLAN_SHA256 = '076ad0286c50d36d15904543d31e977b1c5d51bb778f7f7974543b6d4daca6d8'


def fixed_config():
    return dict(protocol_id=PROTOCOL, models=list(CHECKPOINT_MODELS),
        batch_sizes=[8, 16, 32, 64], warmup_images=256,
        measured_images=128, panel_images=128, threads=4,
        worker_timeout_seconds=1800, thermal_admission=False, cooldown_seconds=0,
        energy_collection=False, output_directory='artifacts/results/nvidia-large-batch-memory-pilot-v2')


def schedule(config):
    fixed = fixed_config()
    if config != fixed or any(type(config[k]) is not type(v) for k, v in fixed.items()):
        raise ValueError('Unregistered large-batch memory configuration')
    if any(type(b) is not int for b in config['batch_sizes']):
        raise ValueError('Batch sizes must be integers')
    return [dict(sequence_index=i*4+j+1, model=name, batch_size=b,
                 warmup=256//b, iterations=128//b, processed_images=128)
            for i, name in enumerate(config['models']) for j, b in enumerate(config['batch_sizes'])]


def expected_schedule(plan):
    jobs = schedule(plan['config'])
    if (plan['protocol_id'] != PROTOCOL or plan['schedule'] != jobs
            or plan['runtime']['precision_policy'] != POLICY
            or plan['energy_collection'] is not False
            or plan['main_campaign_enabled'] is not False):
        raise ValueError('Only the registered 80 short memory jobs are executable')
    if len(plan['panel']) != 128 or len({s['sample_id'] for s in plan['panel']}) != 128:
        raise ValueError('Registered 128-image panel differs')
    return jobs


def prepare(root=ROOT):
    config = yaml.safe_load((root/CONFIG).read_text())
    jobs = schedule(config)
    old, seal = base.load_registration(root/base.REGISTRATION/'plan.json', root)
    if seal['plan_sha256'] != BASE_PLAN_SHA256:
        raise ValueError('Registered entry GPU evidence differs')
    base.verify(root, old, old['schedule'][0])
    base.validate_environment(base.environment(), old['environment'])
    manifest = json.loads((root/old['runtime']['manifest']).read_text())
    panel = sorted((s for s in manifest['samples'] if s['split'] == 'test'),
                   key=lambda s: s['split_position'])[:128]
    for s in panel:
        if digest(root/old['runtime']['dataset_root']/s['relative_path']) != s['file_sha256']:
            raise ValueError('Registered panel image changed')
    hashes = dict(old['input_hashes'])
    paths = [CONFIG, DOC, REVIEW,
             'src/energy_benchmark/benchmark/nvidia_large_batch_feasibility_v2.py',
             'tests/test_nvidia_large_batch_feasibility_v2.py',
             str(base.REGISTRATION/'plan.json'), str(base.REGISTRATION/'seal.json')]
    hashes.update({p: digest(root/p) for p in paths})
    plan = dict(schema_version='1.0', protocol_id=PROTOCOL,
        result_type='nvidia_large_batch_memory_plan', status='registered_preparation_only',
        config=config, schedule=jobs, runtime=old['runtime'], checkpoints=old['checkpoints'],
        expected_gpu_identity=old['expected_gpu_identity'], environment=old['environment'],
        input_hashes=hashes, panel=panel, base_plan_sha256=BASE_PLAN_SHA256,
        registered_at_utc=datetime.now(UTC).isoformat(), energy_collection=False,
        main_campaign_enabled=False,
        future_long_design=dict(status='non_executable_pending_memory_review',
            batch_sizes=[8,16,32,64], panel_images=128, panel_cycles=96,
            measured_images=12288, warmup_images=256, repeats=3, potential_jobs=240),
        scope=dict(development_only=True, temperature_gate=False, cooldown_seconds=0,
            no_energy_counter_reads=True, no_utilization_polling=True,
            memory_peak_scope='Since reset before checkpoint load, including warmup and measured pipeline',
            allocator_peaks_are_not_total_device_usage=True, no_allocator_intervention=True,
            warmup_stabilization_validated=False, short_success_not_long_run_guarantee=True,
            oom_policy='Retain OOM, continue exact predeclared jobs in fresh processes; no retry or fallback',
            non_oom_failure_policy='Stop, retain partial output and all unattempted cells',
            prior_workload_comparison='Owner omits fresh batch 4; new panel and warmup prevent identical-condition comparison with old small-batch studies'))
    expected_schedule(plan)
    return plan


def verify(root, plan, entry):
    if entry not in expected_schedule(plan):
        raise ValueError('Unregistered memory worker entry')
    for name, expected in plan['input_hashes'].items():
        p = (root/name).resolve()
        if not p.is_relative_to(root.resolve()) or digest(p) != expected:
            raise ValueError('Pinned input changed: '+name)
    cp = plan['checkpoints'][entry['model']]
    if digest(root/cp['path']) != cp['sha256']:
        raise ValueError('Pinned checkpoint changed')


def register(plan, root=ROOT):
    expected_schedule(plan)
    base.validate_environment(base.environment(), plan['environment'])
    verify(root, plan, plan['schedule'][0])
    for cp in plan['checkpoints'].values():
        if digest(root/cp['path']) != cp['sha256']:
            raise ValueError('Checkpoint changed during registration')
    folder = root/REGISTRATION
    folder.mkdir(parents=True, exist_ok=False)
    for name, expected in plan['input_hashes'].items():
        dest = folder/'inputs'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/name, dest)
        if digest(dest) != expected:
            raise ValueError('Input changed during registration')
    save(folder/'plan.json', plan)
    seal = dict(protocol_id=PROTOCOL, plan_sha256=digest(folder/'plan.json'))
    save(folder/'seal.json', seal)
    return dict(status='registered_not_executed', planned_jobs=80,
        plan_file=str(folder/'plan.json'), plan_sha256=seal['plan_sha256'])


def load_registration(path, root=ROOT):
    path = Path(path).resolve()
    if path != (root/REGISTRATION/'plan.json').resolve():
        raise ValueError('Use the canonical large-batch registration')
    seal = json.loads(path.with_name('seal.json').read_text())
    if seal['protocol_id'] != PROTOCOL or digest(path) != seal['plan_sha256']:
        raise ValueError('Registration seal changed')
    plan = json.loads(path.read_text())
    expected_schedule(plan)
    for name, expected in plan['input_hashes'].items():
        if digest(path.parent/'inputs'/name) != expected:
            raise ValueError('Registered snapshot changed: '+name)
    return plan, seal


def _run_worker(job_path,root=ROOT):
    path=Path(job_path);job=json.loads(path.read_text());plan,entry=job['plan'],job['entry']
    counter=telemetry=torch=old=None
    memory_before=None
    memory_tracking_started=False
    outcome=dict(schema_version='1.0',result_type='nvidia_large_batch_memory_run',entry=entry,
        worker_pid=os.getpid(),status='aborted',reason=None,energy_collection=False,
        checkpoint_sha256=plan['checkpoints'][entry['model']]['sha256'],input_hashes=plan['input_hashes'],
        registration_plan_sha256=job['plan_sha256'],memory_peak_scope=plan['scope']['memory_peak_scope'])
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
        outcome['power_context_before']=power_context()
        with torch.autocast(device_type='cuda',enabled=False):
            result=run_real_data(cfg,root/cp['path'],root/cp['audit'],root/runtime['manifest'],
                root/runtime['binding'],root/runtime['dataset_root'],telemetry,
                SystemInfoCollector().collect(),panel_images=128)
        jp,csvp=write_real_result(result,path.parent)
        outcome.update(inference_json=str(jp),inference_csv=str(csvp),run_id=result['run_id'])
        stats=result['statistics'];dataset=result['dataset']
        ids=[i for batch in result['batches'] for i in batch['sample_ids']]
        if (stats['measured_images']!=128 or stats['measured_batches']!=entry['iterations']
                or result['runtime_metadata']['config']!=cfg.__dict__
                or result['runtime_metadata']['checkpoint_sha256']!=cp['sha256']
                or result['runtime_metadata']['device']!='cuda' or result['runtime_metadata']['dtype']!='float32'
                or len(telemetry.boundaries)!=3
                or dataset['panel_sample_ids']!=[s['sample_id'] for s in plan['panel']]
                or ids!=[s['sample_id'] for s in plan['panel']] or len(set(ids))!=128
                or dataset['unique_measured_images']!=128 or dataset['completed_panel_cycles']!=1
                or any(b['batch_size_actual']!=entry['batch_size'] for b in result['batches'])):
            raise ValueError('Unexpected feasibility batch/image coverage; inference retained')
        outcome.update(status='completed',processed_images=128,measured_batches=entry['iterations'],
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
        outcome['power_context_after']=power_context()
        if old is not None:
            (torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)=old
        if counter is not None:counter.close()
        save(path.parent/'outcome.json',outcome)
    return outcome


def validate_outcome(plan, entry, outcome, seal):
    if (outcome['entry'] != entry or outcome['gpu_identity'] != plan['expected_gpu_identity']
            or outcome['registration_plan_sha256'] != seal['plan_sha256']
            or outcome['checkpoint_sha256'] != plan['checkpoints'][entry['model']]['sha256']
            or outcome['energy_collection'] is not False):
        raise ValueError('Returned worker identity or energy policy differs')
    if outcome['status'] == 'out_of_memory':
        if not outcome.get('reason'):
            raise ValueError('OOM must retain its reason')
        return
    if outcome['status'] != 'completed':
        raise ValueError(outcome.get('reason') or 'Memory worker failed')
    if outcome['processed_images'] != 128 or outcome['measured_batches'] != entry['iterations']:
        raise ValueError('Returned measured workload differs')
    for key in ('peak_tensor_allocated_bytes','peak_allocator_reserved_bytes'):
        v = outcome['memory_after'][key]
        if type(v) is not int or v <= 0:
            raise ValueError('Invalid/unavailable allocator memory peak')


def worker(path, root=ROOT):
    path = Path(path).resolve()
    job = json.loads(path.read_text())
    plan, seal = load_registration(job['registration_plan'], root)
    if plan != job['plan'] or seal['plan_sha256'] != job['plan_sha256']:
        raise ValueError('Worker registration linkage differs')
    entry = job['entry']
    verify(root, plan, entry)
    claim = json.loads((root/REGISTRATION/'claim.json').read_text())
    expected = Path(claim['output_directory'])/f"attempt_{entry['sequence_index']:03d}"/'job.json'
    if path != expected.resolve() or claim['plan_sha256'] != seal['plan_sha256']:
        raise ValueError('Worker outside claimed acquisition')
    base.validate_environment(base.environment(), plan['environment'])
    save(path.parent/'worker_claim.json', dict(entry=entry, plan_sha256=seal['plan_sha256'],
        worker_pid=os.getpid(), started_at_utc=datetime.now(UTC).isoformat()))
    return _run_worker(path, root)


def execute(plan_path, root=ROOT, *, launch=launch_worker):
    path = Path(plan_path).resolve()
    plan, seal = load_registration(path, root)
    if path.with_name('claim.json').exists():
        raise ValueError('Registration already claimed; review retained evidence, do not delete claims')
    base.validate_environment(base.environment(), plan['environment'])
    verify(root, plan, plan['schedule'][0])
    for cp in plan['checkpoints'].values():
        if digest(root/cp['path']) != cp['sha256']:
            raise ValueError('Registered checkpoint changed')
    folder = root/plan['config']['output_directory']/(datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')+'_'+uuid4().hex)
    save(path.with_name('claim.json'),dict(plan_sha256=seal['plan_sha256'],output_directory=str(folder),
        claimed_at_utc=datetime.now(UTC).isoformat(),protocol_id=PROTOCOL))
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'plan.json',plan)
    summary=dict(schema_version='1.0',protocol_id=PROTOCOL,status='running',reason=None,
        plan_sha256=seal['plan_sha256'],registration_plan=str(path),schedule=plan['schedule'],
        attempts=[],energy_collection=False,main_campaign_enabled=False,scope=plan['scope'])
    def publish():
        summary['completed_count']=sum(a['status']=='completed' for a in summary['attempts'])
        summary['out_of_memory_count']=sum(a['status']=='out_of_memory' for a in summary['attempts'])
        summary['failed_count']=len(summary['attempts'])-summary['completed_count']
        summary['infrastructure_failure_count']=summary['failed_count']-summary['out_of_memory_count']
        summary['not_attempted_count']=80-len(summary['attempts'])
        by={(a['model'],a['batch_size']):a for a in summary['attempts']}
        summary['conditions']=[dict(model=j['model'],batch_size=j['batch_size'],
            status=by[(j['model'],j['batch_size'])]['status'] if (j['model'],j['batch_size']) in by else 'not_attempted')
            for j in plan['schedule']]
        temp=folder/'summary.tmp'
        temp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');temp.replace(folder/'summary.json')
    publish()
    for entry in plan['schedule']:
        directory=folder/f"attempt_{entry['sequence_index']:03d}";directory.mkdir()
        save(directory/'job.json',dict(plan=plan,entry=entry,registration_plan=str(path),plan_sha256=seal['plan_sha256']))
        attempt=dict(**entry,status='aborted',reason=None)
        try:
            base.validate_environment(base.environment(),plan['environment']);verify(root,plan,entry)
            print(f"GPU memory {entry['sequence_index']}/80: {entry['model']} batch {entry['batch_size']}",flush=True)
            launch(directory/'job.json',1800,module=MODULE)
            outcome=json.loads((directory/'outcome.json').read_text())
            attempt.update(outcome=outcome,outcome_file=str(directory/'outcome.json'))
            validate_outcome(plan,entry,outcome,seal)
            attempt.update(status=outcome['status'],reason=outcome['reason'])
        except (Exception,KeyboardInterrupt) as error:
            attempt.update(status='aborted',reason=f'{type(error).__name__}: {error}')
            if 'outcome' not in attempt and (directory/'outcome.json').exists():
                attempt['outcome_file']=str(directory/'outcome.json')
                try:attempt['outcome']=json.loads((directory/'outcome.json').read_text())
                except (OSError,ValueError) as e:attempt['outcome_read_error']=f'{type(e).__name__}: {e}'
        summary['attempts'].append(attempt)
        if attempt['status'] not in ('completed','out_of_memory'):
            summary.update(status='aborted',reason=attempt['reason']);publish();break
        publish()
    else:
        summary['status']='completed' if summary['failed_count']==0 else 'completed_with_unavailable_conditions'
        publish()
    return {k:summary[k] for k in ('status','completed_count','failed_count','out_of_memory_count','infrastructure_failure_count','not_attempted_count')} | dict(summary_file=str(folder/'summary.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--register',action='store_true');group.add_argument('--run',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS);args=parser.parse_args()
    if args.worker:worker(args.worker);return
    if args.run:result=execute(ROOT/REGISTRATION/'plan.json')
    else:
        plan=prepare()
        result=register(plan) if args.register else dict(status='prepared_not_executed',jobs=80,
            batch_sizes=plan['config']['batch_sizes'],panel_images=128,warmup_images=256,
            measured_images_per_job=128,energy_collection=False,main_campaign_enabled=False)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
