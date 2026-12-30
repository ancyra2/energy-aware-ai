"""Registered owner-run large-batch 12288-image NVIDIA campaign; default is preparation only."""
from dataclasses import asdict
from datetime import UTC,datetime
import argparse
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
from uuid import uuid4

import yaml

from energy_benchmark.benchmark import nvidia_large_batch_feasibility_v2 as feasibility
from energy_benchmark.benchmark.nvidia_gpu_batch import describe
from energy_benchmark.benchmark.nvidia_gpu_pilot import TreatmentTelemetry,POLICY
from energy_benchmark.benchmark.intel_cpu_suite import digest,power_context
from energy_benchmark.benchmark.observer_pilot import launch_worker,save
from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter,account_gpu_energy
from energy_benchmark.results.writer import write_document
from energy_benchmark.telemetry.system_info import SystemInfoCollector

ROOT=Path(__file__).resolve().parents[3]
MODULE='energy_benchmark.benchmark.nvidia_large_batch_campaign'
PROTOCOL='nvidia-large-batch-device-campaign-v1'
REGISTRATION=Path('artifacts/registrations')/PROTOCOL
EVIDENCE='artifacts/results/nvidia-large-batch-memory-pilot-v2/20261103T100211280364_34e339cfe87246b4a2f5b2e461296f8f'
AUDIT='artifacts/analysis/nvidia-large-batch-memory-pilot-20261103/audit/audit.json'
PROOF='docs/analysis/nvidia-large-batch-memory-pilot-20261103/verification.json'
VERSIONS={'torch':'2.14.0+cu126','torchvision':'0.29.0+cu126','numpy':'2.5.2','PyYAML':'6.0.3','Pillow':'12.3.0'}
ENV_KEYS=('CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER','PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF',
          'OMP_NUM_THREADS','MKL_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG')


def environment():
    system=SystemInfoCollector().collect()
    return dict(os=platform.system(),architecture=platform.machine(),kernel=platform.release(),
        python=platform.python_version(),cpu_model=system.cpu_model,
        packages={k:importlib.metadata.version(k) for k in VERSIONS},
        runtime_environment={k:os.environ.get(k) for k in ENV_KEYS})


def validate_environment(actual,expected=None):
    if actual['os']!='Linux' or actual['architecture'] not in ('x86_64','AMD64') or not actual['python'].startswith('3.14.'):
        raise ValueError('Requires native Linux x86_64 Python 3.14')
    if actual['packages']!=VERSIONS:
        raise ValueError('Registered CUDA/analysis package versions differ')
    if expected is not None and actual!=expected:
        raise ValueError('Registered host/kernel/Python/packages/runtime environment changed')



def long_schedule(base_config):
    feasibility.schedule(base_config)  # Validates exact owner-approved four-batch scope.
    jobs=[]
    models=base_config['models'];batches=[8,16,32,64]
    for r in range(3):
        for wave in range(4):
            for position in range(len(models)):
                index=(position+4*r+wave)%len(models)
                b=batches[(index+r+wave)%4]
                jobs.append(dict(sequence_index=len(jobs)+1,round=r+1,wave=wave+1,
                    position_in_wave=position+1,model=models[index],batch_size=b,
                    repeat_index=r+1,warmup=256//b,iterations=12288//b,
                    treatment='on',processed_images=12288,panel_cycles=96))
    return jobs


def main_config(base_config,identity):
    return dict(protocol_id=PROTOCOL,expected_gpu_name=identity['name'],models=base_config['models'],
        batch_sizes=[8,16,32,64],threads=4,warmup_images=256,measured_images=12288,
        panel_images=128,panel_cycles=96,repeats=3,thermal_admission=False,cooldown_seconds=0,
        worker_timeout_seconds=1800,output_directory='artifacts/results/nvidia-large-batch-device-campaign')


def expected_schedule(plan):
    jobs=long_schedule(plan['base_protocol_config'])
    if (plan['protocol_id']!=PROTOCOL or plan['config']!=main_config(plan['base_protocol_config'],plan['expected_gpu_identity'])
            or plan['schedule']!=jobs or len(jobs)!=240 or plan['runtime']['precision_policy']!=POLICY):
        raise ValueError('Registered 240-job large-batch configuration/schedule differs')
    return jobs


def prepare(root=ROOT):
    config_path=root/'configs/nvidia_large_batch_campaign.yaml'
    config=yaml.safe_load(config_path.read_text())
    if config!=dict(protocol_id=PROTOCOL,base_protocol='configs/nvidia_large_batch_feasibility_v2.yaml',
            pilot_directory=EVIDENCE,output_directory='artifacts/results/nvidia-large-batch-device-campaign',worker_timeout_seconds=1800):
        raise ValueError('Unregistered large-batch acquisition config')
    base,base_seal=feasibility.load_registration(root/feasibility.REGISTRATION/'plan.json',root)
    feasibility.verify(root,base,base['schedule'][0])
    proof=json.loads((root/PROOF).read_text());audit=json.loads((root/AUDIT).read_text())
    if (proof['status']!='verified_large_batch_memory_pilot' or proof['completed_count']!=80
            or proof['failed_count']!=0 or proof['out_of_memory_count']!=0
            or proof['audit_sha256']!=digest(root/AUDIT)
            or audit['plan_sha256']!=base_seal['plan_sha256']):
        raise ValueError('Complete audited eighty-job memory pilot required')
    if digest((root/AUDIT).with_name('verify.py'))!=audit['analysis_source_sha256']:
        raise ValueError('Pilot audit source changed')
    for name,expected in audit['source_hashes'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or digest(p)!=expected:
            raise ValueError('Audited pilot evidence changed: '+name)
    if len(audit['runs'])!=80 or any(r['gpu_identity']!=base['expected_gpu_identity'] for r in audit['runs']):
        raise ValueError('Pilot identity/coverage mismatch')
    actual=environment();validate_environment(actual,base['environment'])
    hashes=dict(base['input_hashes'])
    paths=[config_path,root/'docs/NVIDIA_LARGE_BATCH_CAMPAIGN.md',root/PROOF,root/AUDIT,
        root/'docs/analysis/nvidia-large-batch-memory-pilot-20261103/REPORT.md',
        root/'src/energy_benchmark/benchmark/nvidia_large_batch_campaign.py',
        root/'tests/test_nvidia_large_batch_campaign.py',
        root/feasibility.REGISTRATION/'plan.json',root/feasibility.REGISTRATION/'seal.json',
        root/feasibility.REGISTRATION/'claim.json',(root/AUDIT).with_name('verify.py')]
    hashes.update({str(p.relative_to(root)):digest(p) for p in paths})
    plan=dict(schema_version='1.0',result_type='nvidia_large_batch_device_campaign_plan',protocol_id=PROTOCOL,
        status='prepared_not_executed',config=main_config(base['config'],base['expected_gpu_identity']),
        base_protocol_config=base['config'],runtime=base['runtime'],checkpoints=base['checkpoints'],
        schedule=long_schedule(base['config']),expected_gpu_identity=base['expected_gpu_identity'],
        input_hashes=hashes,environment=actual,evidence_hashes=audit['source_hashes'],
        campaign_execution_enabled=True,registered_at_utc=datetime.now(UTC).isoformat(),
        scope=dict(domain='nvml_device_energy',source='nvidia_nvml_total_energy_consumption',
            physical_validation=False,domain_locally_validated=False,whole_laptop_energy=False,
            process_attribution=False,idle_subtracted=False,sensor_update_latency_s=None,
            counter_continuity='No reset/driver reload or unobserved full wrap; unverified assumption',
            temperature_gate=False,cooldown_seconds=0,continuous_polling=False,
            pilot_limitation='VGG11-BN batch 64 reserved 3336 MiB in short pilot; no long-run memory or stabilization guarantee',
            small_batch_control_omitted_by_owner=True,
            historical_workload_difference='Old 1/2/4 study: 100 unique/40 warmup/12000 measured; this study: 128/256/12288',
            no_old_v5_batch_encoding=True,pi_intel_pooling=False,predictor_fit=False,word_edit=False))
    expected_schedule(plan)
    return plan


def verify(root,plan,entry):
    if entry not in expected_schedule(plan):raise ValueError('Unregistered GPU worker entry')
    for name,expected in plan['input_hashes'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root.resolve()) or digest(p)!=expected:
            raise ValueError('Pinned input changed: '+name)
    cp=plan['checkpoints'][entry['model']]
    if digest(root/cp['path'])!=cp['sha256']:raise ValueError('Pinned checkpoint changed')


def register(plan,root=ROOT):
    expected_schedule(plan);validate_environment(environment(),plan['environment'])
    for name in plan['checkpoints']:
        cp=plan['checkpoints'][name]
        if digest(root/cp['path'])!=cp['sha256']:raise ValueError('Checkpoint changed during registration')
    folder=root/REGISTRATION;folder.mkdir(parents=True,exist_ok=False)
    for name,expected in plan['input_hashes'].items():
        target=folder/'inputs'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/name,target)
        if digest(target)!=expected:raise ValueError('Input changed while registering: '+name)
    save(folder/'plan.json',plan)
    seal=dict(schema_version='1.0',protocol_id=PROTOCOL,plan_sha256=digest(folder/'plan.json'),registered_at_utc=plan['registered_at_utc'])
    save(folder/'seal.json',seal)
    return dict(status='registered_not_executed',plan_file=str(folder/'plan.json'),plan_sha256=seal['plan_sha256'],planned_runs=240)


def load_registration(path,root=ROOT):
    path=Path(path).resolve()
    if path!=(root/REGISTRATION/'plan.json').resolve():raise ValueError('Use canonical registered plan')
    seal=json.loads(path.with_name('seal.json').read_text())
    if seal['protocol_id']!=PROTOCOL or digest(path)!=seal['plan_sha256']:raise ValueError('Registration seal changed')
    plan=json.loads(path.read_text());expected_schedule(plan)
    for name,expected in plan['input_hashes'].items():
        if digest(path.parent/'inputs'/name)!=expected:raise ValueError('Registered snapshot changed: '+name)
    return plan,seal


def _run_worker(job_path, root=ROOT):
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
                after_measured=lambda a,b: anchors.extend([a,b]), panel_images=128)
        jp, csvp = write_real_result(result, job_path.parent)
        actual = result['statistics']['measured_images']
        if telemetry.count != 3 or len(anchors) != 2 or actual != entry['processed_images']:
            raise ValueError('Unexpected callback lifecycle/image denominator; inference retained')
        if (result['statistics']['measured_batches'] != entry['iterations']
                or any(b['batch_size_actual'] != entry['batch_size'] for b in result['batches'])
                or result['dataset']['unique_measured_images'] != 128
                or result['dataset']['completed_panel_cycles'] != 96):
            raise ValueError('Unexpected batch/panel coverage; inference retained')
        if [i for b in result['batches'] for i in b['sample_ids']] != result['dataset']['panel_sample_ids']*entry['panel_cycles']:
            raise ValueError('Unexpected ordered image identities; inference retained')
        if telemetry.end is None:
            energy = dict(status='unavailable', energy_j=None, reason=telemetry.energy_error,
                start=asdict(telemetry.start) if telemetry.start else None, end=None)
        else:
            energy = account_gpu_energy(telemetry.start, telemetry.end, *anchors, actual)
        outcome = dict(schema_version='1.0', result_type='nvidia_large_batch_campaign_run',
            registration_plan_sha256=job['plan_sha256'],registration_plan=job['registration_plan'],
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


def validate_outcome(plan,entry,outcome):
    if outcome['entry']!=entry or outcome['status']!='completed':
        raise ValueError(outcome.get('energy',{}).get('reason') or 'Worker did not complete with energy')
    if (outcome['gpu_identity']!=plan['expected_gpu_identity']
            or outcome['checkpoint_sha256']!=plan['checkpoints'][entry['model']]['sha256']):
        raise ValueError('Returned GPU/checkpoint identity differs')
    s,e,d=outcome['statistics'],outcome['energy'],outcome['dataset']
    if (outcome['processed_images']!=12288 or s['measured_images']!=12288
            or s['measured_batches']!=12288//entry['batch_size']
            or d['unique_measured_images']!=128 or d['completed_panel_cycles']!=96):
        raise ValueError('Returned actual workload differs')
    if e.get('status')!='available_under_counter_continuity_assumption' or e.get('domain')!='nvml_device_energy':
        raise ValueError('Unavailable/unexpected device-energy source')
    if e.get('source')!='nvidia_nvml_total_energy_consumption' or e.get('source_kind')!='hardware_reported_counter':
        raise ValueError('Incorrect GPU counter source')
    for value in (e['energy_j'],s['wall_clock_measured_duration_s'],s['summed_inference_duration_s'],s['mean_latency_ms']):
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError('Nonpositive/nonfinite counter or timing; no substitution')
    if not math.isclose(e['energy_j']/12288,e['energy_j_per_processed_image'],rel_tol=1e-12):
        raise ValueError('GPU per-image energy denominator differs')


def group_summary(attempts,config):
    groups=[]
    for name in config['models']:
        for batch in config['batch_sizes']:
            rows=[a['outcome'] for a in attempts if a['model']==name and a['batch_size']==batch
                  and a['status']=='completed']
            metrics={}
            for label,values in (
                ('device_energy_j_per_image',[r['energy']['energy_j_per_processed_image'] for r in rows]),
                ('pipeline_ms_per_image',[1000*r['statistics']['wall_clock_measured_duration_s']/12288 for r in rows]),
                ('mean_forward_batch_ms',[r['statistics']['mean_latency_ms'] for r in rows]),
                ('forward_ms_per_image',[1000*r['statistics']['summed_inference_duration_s']/12288 for r in rows])):
                metrics[label]=describe(values)
            groups.append(dict(model=name,batch_size=batch,processed_images=12288,unique_images=128,
                expected_repeats=3,completed_repeats=len(rows),
                status='completed' if len(rows)==3 else 'incomplete',metrics=metrics,
                runs=[dict(run_id=r['run_id'],round=r['entry']['round'],
                    pipeline_s=r['statistics']['wall_clock_measured_duration_s'],
                    energy_j=r['energy']['energy_j'],gpu_temperatures_c=r['temperatures_c'],
                    boundary_gap_upper_bound_s=r['energy']['boundary_gap_upper_bound_s'],
                    endpoint_callback_ms=[(c['after_ns']-c['before_ns'])/1e6 for c in r['endpoint_call_envelopes_ns']]) for r in rows]))
    return groups


def worker(path,root=ROOT):
    path=Path(path).resolve();job=json.loads(path.read_text())
    plan,seal=load_registration(job['registration_plan'],root)
    if plan!=job['plan'] or job['plan_sha256']!=seal['plan_sha256']:
        raise ValueError('Worker registration linkage differs')
    claim=json.loads((root/REGISTRATION/'claim.json').read_text())
    entry=job['entry']
    if entry not in expected_schedule(plan):raise ValueError('Unregistered claimed entry')
    expected=Path(claim['output_directory'])/f"attempt_{entry['sequence_index']:03d}"/'job.json'
    if path!=expected.resolve() or claim['plan_sha256']!=seal['plan_sha256']:
        raise ValueError('Worker outside claimed acquisition')
    validate_environment(environment(),plan['environment'])
    save(path.parent/'worker_claim.json',dict(entry=entry,plan_sha256=seal['plan_sha256'],
        started_at_utc=datetime.now(UTC).isoformat(),worker_pid=os.getpid()))
    return _run_worker(path,root)


def execute(plan_path,root=ROOT,*,launch=launch_worker):
    plan_path=Path(plan_path).resolve();plan,seal=load_registration(plan_path,root)
    if (plan_path.parent/'claim.json').exists():
        raise ValueError('This registration was already claimed; inspect retained results before any continuation')
    validate_environment(environment(),plan['environment'])
    verify(root,plan,plan['schedule'][0])
    for cp in plan['checkpoints'].values():
        if digest(root/cp['path'])!=cp['sha256']:raise ValueError('Registered checkpoint changed')
    counter=NvidiaCounter(plan['config']['expected_gpu_name'])
    try:
        if dict(name=counter.name,uuid=counter.uuid,driver=counter.driver)!=plan['expected_gpu_identity']:
            raise ValueError('GPU identity/driver differs')
        counter.read() # Parent capability only; no inference or polling.
    finally:counter.close()
    folder=root/plan['config']['output_directory']/(datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')+'_'+uuid4().hex)
    save(plan_path.parent/'claim.json',dict(protocol_id=PROTOCOL,output_directory=str(folder),
        plan_sha256=seal['plan_sha256'],claimed_at_utc=datetime.now(UTC).isoformat()))
    folder.mkdir(parents=True,exist_ok=False);save(folder/'plan.json',plan)
    summary=dict(schema_version='1.0',result_type='nvidia_gpu_device_campaign',protocol_id=PROTOCOL,
        status='running',reason=None,registration_plan=str(plan_path),plan_sha256=seal['plan_sha256'],
        schedule=plan['schedule'],attempts=[],scope=plan['scope'],thermal_admission=False,cooldown_seconds=0)
    def publish():
        summary['groups']=group_summary(summary['attempts'],plan['config'])
        summary['completed_count']=sum(a['status']=='completed' for a in summary['attempts'])
        summary['failed_count']=sum(a['status']!='completed' for a in summary['attempts'])
        summary['not_attempted_count']=240-len(summary['attempts'])
        temp=folder/'summary.tmp';temp.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');temp.replace(folder/'summary.json')
        fields=['sequence_index','round','model','batch_size','status','reason','run_id',
            'device_counter_j_per_image','pipeline_ms_per_image','forward_ms_per_image','mean_forward_batch_ms',
            'temperature_before_warmup_c','temperature_after_warmup_c','temperature_after_measured_c','counter_boundary_gap_s','outcome_file']
        temp=folder/'summary.csv.tmp'
        with temp.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for a in summary['attempts']:
                row={k:a.get(k) for k in fields};o=a.get('outcome')
                if o is not None and a['status']=='completed':
                    row['run_id']=o.get('run_id');e=o.get('energy',{});s=o.get('statistics',{})
                    row['device_counter_j_per_image']=e.get('energy_j_per_processed_image')
                    row['counter_boundary_gap_s']=e.get('boundary_gap_upper_bound_s')
                    if s:
                        row.update(pipeline_ms_per_image=1000*s['wall_clock_measured_duration_s']/12288,
                            forward_ms_per_image=1000*s['summed_inference_duration_s']/12288,
                            mean_forward_batch_ms=s['mean_latency_ms'])
                    temps=o.get('temperatures_c')
                    if temps is not None:
                        row.update(dict(zip(fields[11:14],temps,strict=True)))
                writer.writerow(row)
        temp.replace(folder/'summary.csv')
    publish()
    for entry in plan['schedule']:
        directory=folder/f"attempt_{entry['sequence_index']:03d}";directory.mkdir()
        save(directory/'job.json',dict(plan=plan,entry=entry,registration_plan=str(plan_path),plan_sha256=seal['plan_sha256']))
        attempt=dict(**entry,status='aborted',reason=None)
        try:
            validate_environment(environment(),plan['environment']);verify(root,plan,entry)
            print(f"GPU {entry['sequence_index']}/240: {entry['model']} batch {entry['batch_size']} round {entry['round']}",flush=True)
            launch(directory/'job.json',1800,module=MODULE)
            outcome=json.loads((directory/'outcome.json').read_text())
            attempt.update(outcome=outcome,outcome_file=str(directory/'outcome.json'))
            if outcome.get('registration_plan_sha256')!=seal['plan_sha256']:
                raise ValueError('Returned registration linkage differs')
            validate_outcome(plan,entry,outcome);attempt['status']='completed'
        except (Exception,KeyboardInterrupt) as error:
            attempt.update(status='aborted',reason=f'{type(error).__name__}: {error}')
            if 'outcome' not in attempt and (directory/'outcome.json').exists():
                attempt['outcome_file']=str(directory/'outcome.json')
                try:
                    attempt['outcome']=json.loads((directory/'outcome.json').read_text())
                except (OSError,ValueError) as read_error:
                    attempt['outcome_read_error']=f'{type(read_error).__name__}: {read_error}'
            attempt['abort_records']=[str(p) for p in directory.glob('*aborted*.json')]
        summary['attempts'].append(attempt)
        if attempt['status']!='completed':
            summary.update(status='aborted',reason=attempt['reason']);publish();break
        publish()
    else:
        summary['status']='completed';publish()
    return {k:summary[k] for k in ('status','completed_count','failed_count','not_attempted_count')} | dict(summary_file=str(folder/'summary.json'),summary_csv=str(folder/'summary.csv'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group()
    group.add_argument('--register',action='store_true');group.add_argument('--run',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS);args=parser.parse_args()
    if args.worker:worker(args.worker);return
    if args.run:result=execute(ROOT/REGISTRATION/'plan.json')
    else:
        plan=prepare()
        result=register(plan) if args.register else dict(status=plan['status'],protocol_id=PROTOCOL,planned_runs=240,
            measured_images_per_run=12288,warmup_images_per_run=256,thermal_admission=False,cooldown_seconds=0,
            schedule=plan['schedule'],scope=plan['scope'])
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()

