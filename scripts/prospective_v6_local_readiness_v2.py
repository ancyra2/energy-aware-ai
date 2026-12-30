"""Local CPU/GPU readiness only. Default/register/audit never execute a CNN.

Pi is deferred. Owner --run launches one separately claimed diagnostic group.
"""
import argparse
from dataclasses import asdict
from datetime import UTC,datetime
import json
from pathlib import Path
import shutil

from energy_benchmark.benchmark import prospective_v6_campaign as main
from energy_benchmark.models.prospective_v6 import ROOT,PREDICTION_SEAL,digest,read,require,load_checkpoint
from prospective_v6_input_adapter_v2 import real_data_adapter

VERSION='v6-local-readiness-v2-20261104'
REG=Path('artifacts/registrations')/VERSION
GROUPS={'intel':('intel',),'gpu_small':('gpu_short','gpu_long'),'gpu_large':('gpu_large',)}
MODULE='prospective_v6_local_readiness_v2'


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def prepare(root=ROOT):
    root=Path(root).resolve();main.check(root)
    plans={};inputs=[root/'scripts/prospective_v6_input_adapter_v2.py',root/'scripts/prospective_v6_local_readiness_v2.py',root/'tests/test_prospective_v6_local_readiness_v2.py',
                     root/'docs/PROSPECTIVE_V6_LOCAL_READINESS_V2.md',root/main.REGISTRATION/'seal.json']
    for group,datasets in GROUPS.items():
        base=main.check(root,datasets[0]);w=base['workload'];jobs=[]
        bindings={}
        for ds in datasets:
            p=root/main.REGISTRATION/'target_bindings'/f'{ds}.json'
            bindings[ds]=digest(p);inputs.append(p)
        work=300 if group=='intel' else 8 if group=='gpu_small' else 128
        for name,cp in base['checkpoints'].items():
            for b in w['batch_sizes']:
                jobs.append({'sequence_index':len(jobs)+1,'model':name,'batch_size':b,
                             'warmup':w['warmup_images']//b,'iterations':work//b,'checkpoint_sha256':cp['sha256']})
        plans[group]={'version':VERSION,'group':group,'datasets':list(datasets),'schedule':jobs,
                      'base_dataset':datasets[0],'panel_images':w['panel_images'],'measured_images':work,
                      'main_plan_sha256':{ds:digest(root/main.REGISTRATION/'plans'/f'{ds}.json') for ds in datasets},
                      'target_binding_sha256':bindings,'forecast_seal_sha256':PREDICTION_SEAL,
                      'result_directory':str(Path('artifacts/results')/VERSION/group),'pi_enabled':False,
                      'ordering':'model order from sealed forecast, ascending registered batch; one fresh process per cell',
                      'energy_in_measured_interval':False,'gpu_oom_policy':'preserve OOM, continue next fixed fresh-process cell; no retry/fallback',
                      'other_failure_policy':'stop and retain all remaining cells'}
    hashes={str(p.relative_to(root)):digest(p) for p in sorted(set(inputs))}
    for p in plans.values():p['input_hashes']=hashes
    return plans


def register(root=ROOT):
    root=Path(root).resolve();folder=root/REG
    if folder.exists():return check(root)
    plans=prepare(root);folder.mkdir(parents=True,exist_ok=False)
    for g,p in plans.items():save(folder/'plans'/f'{g}.json',p)
    for n,h in plans['intel']['input_hashes'].items():
        p=folder/'inputs'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/n,p)
        require(digest(p)==h,'Source changed while registering')
    files={str(p.relative_to(folder)):digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}
    save(folder/'seal.json',{'version':VERSION,'files':files,'forecast_seal_sha256':PREDICTION_SEAL})
    (folder/'claims').mkdir()
    for p in folder.rglob('*'):
        if p.is_file():p.chmod(0o444)
    return check(root)


def check(root=ROOT,group=None):
    root=Path(root).resolve();folder=root/REG;seal=read(folder/'seal.json')
    require(seal['version']==VERSION and seal['forecast_seal_sha256']==PREDICTION_SEAL,'Readiness seal linkage differs')
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and not p.is_relative_to(folder/'claims')}
    require(actual==set(seal['files'])|{'seal.json'},'Readiness static inventory differs')
    for n,h in seal['files'].items():require(digest(folder/n)==h,'Readiness registration changed: '+n)
    plans=prepare(root)
    for g,p in plans.items():require(read(folder/'plans'/f'{g}.json')==p,'Registered readiness plan changed: '+g)
    if group:
        require(group in GROUPS,'No Pi or unknown group in local readiness');return plans[group]
    return {'status':'verified_local_readiness_registration','groups':{g:len(p['schedule']) for g,p in plans.items()},
            'pi_enabled':False,'main_local_runs_after_readiness':234,'diagnostic_runs':60,'seal_sha256':digest(folder/'seal.json'),
            'execution_performed_by_check':False,
            'claims':{g:(folder/'claims'/f'{g}.json').exists() for g in GROUPS}}


def environment_check(plan,root,capture=main.target_environment):
    actual=capture(plan['base_dataset'],root)
    for ds in plan['datasets']:
        p=main.check(root,ds);main.validate_target(p,actual,root)
        binding=root/main.REGISTRATION/'target_bindings'/f'{ds}.json'
        require(actual==read(binding)['environment'],'Target drift from bound environment')
    return actual


def acquire(plan,entry,directory,root=ROOT):
    """Short diagnostic; original image loop, temperature boundaries and GPU peaks."""
    import torch
    from energy_benchmark.benchmark.real_data import RealDataConfig
    from energy_benchmark.results.real_data import write_real_result
    from energy_benchmark.telemetry.system_info import SystemInfoCollector
    root=Path(root).resolve();base=main.check(root,plan['base_dataset']);runtime=base['runtime'];cp=base['checkpoints'][entry['model']]
    telemetry=counter=None;tracking=False;outcome={'entry':entry,'status':'aborted','reason':None}
    try:
        if plan['group']=='intel':
            from energy_benchmark.telemetry.intel import IntelTemperatureTelemetry
            telemetry=IntelTemperatureTelemetry();device='cpu'
        else:
            from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter
            from energy_benchmark.benchmark.nvidia_gpu_pilot import TreatmentTelemetry
            require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Exactly one CUDA GPU required')
            require(torch.cuda.get_device_name(0)==base['workload']['expected_gpu_name'],'CUDA identity differs')
            counter=NvidiaCounter(base['workload']['expected_gpu_name'])
            identity={'name':counter.name,'uuid':counter.uuid,'driver':counter.driver}
            bound=read(root/main.REGISTRATION/'target_bindings'/f"{plan['base_dataset']}.json")
            require(identity==bound['environment']['gpu_identity'],'GPU diagnostic source identity differs')
            outcome['gpu_identity']=identity
            telemetry=TreatmentTelemetry(counter,False);device='cuda'
            from energy_benchmark.benchmark.nvidia_gpu_feasibility import memory_snapshot
            outcome['memory_before']=memory_snapshot(torch)
            torch.cuda.reset_peak_memory_stats(0);tracking=True
        cfg=RealDataConfig(entry['batch_size'],entry['warmup'],entry['iterations'],4,device,VERSION+'-'+plan['group'])
        adapter=real_data_adapter(lambda path,*,device:load_checkpoint(path,device=device,root=root))
        with main.fp32_policy(device):
            result=adapter(cfg,root/cp['path'],root/runtime['checkpoint_audit'],root/runtime['manifest'],root/runtime['binding'],
                           root/runtime['dataset_root'],telemetry,SystemInfoCollector().collect(),panel_images=plan['panel_images'])
        jp,csvp=write_real_result(result,directory)
        outcome.update(inference_json=str(jp.relative_to(root)),inference_csv=str(csvp.relative_to(root)),
                       raw_files={str(jp.relative_to(root)):digest(jp),str(csvp.relative_to(root)):digest(csvp)})
        stats=result['statistics'];data=result['dataset'];n=plan['measured_images']
        ids=[i for b in result['batches'] for i in b['sample_ids']]
        expected=(data['panel_sample_ids']*(n//plan['panel_images']+1))[:n]
        require(stats['measured_images']==n and stats['measured_batches']==entry['iterations'] and ids==expected,'Diagnostic workload differs')
        require(all(b['batch_size_actual']==entry['batch_size'] for b in result['batches']),'Unexpected partial batch')
        outcome['status']='completed'
    except BaseException as error:
        outcome.update(status='out_of_memory' if isinstance(error,torch.OutOfMemoryError) else 'aborted',reason=f'{type(error).__name__}: {error}')
    finally:
        if tracking:
            from energy_benchmark.benchmark.nvidia_gpu_feasibility import memory_snapshot
            outcome['memory_after']=memory_snapshot(torch)
            if outcome['status']=='completed' and any(outcome['memory_after'][k] is None for k in ('peak_tensor_allocated_bytes','peak_allocator_reserved_bytes')):
                outcome.update(status='aborted',reason='Allocator peak unavailable')
        if telemetry is not None:telemetry.close()
        if counter is not None:counter.close()
        save(Path(directory)/'outcome.json',outcome)
    return outcome


def worker(path,root=ROOT,*,execute=acquire):
    root=Path(root).resolve();path=Path(path).resolve();job=read(path);p=check(root,job['group']);e=job['entry']
    require(e in p['schedule'],'Unregistered diagnostic job')
    claim_path=root/REG/'claims'/f"{p['group']}.json";claim=read(claim_path)
    require(job['claim_sha256']==digest(claim_path) and claim['plan_sha256']==digest(root/REG/'plans'/f"{p['group']}.json"),'Diagnostic claim differs')
    require(path==(root/p['result_directory']/f"attempt_{e['sequence_index']:03d}"/'job.json').resolve(),'Worker outside claimed directory')
    environment=environment_check(p,root)
    main.claim_once(path.parent/'worker_claim.json',{'entry':e,'claim_sha256':digest(claim_path)})
    save(path.parent/'environment.json',{'environment':environment,'outside_measured_interval':True})
    return execute(p,e,path.parent,root)


def run(group,root=ROOT,*,applications_closed=False,launch=None):
    require(applications_closed is True,'Owner --run --applications-closed required')
    root=Path(root).resolve();p=check(root,group);environment_check(p,root)
    folder=root/p['result_directory'];require(not folder.exists(),'No retry/overwrite of diagnostic results')
    claim_path=root/REG/'claims'/f'{group}.json'
    require(not claim_path.exists(),'Diagnostic already claimed; preserve records')
    # Separate pre-load capability only, not measured-interval energy collection.
    base=main.check(root,p['base_dataset']);endpoint=main.source_capability_check(base,root)
    cap=asdict(endpoint) if hasattr(endpoint,'__dataclass_fields__') else endpoint
    claim_hash=main.claim_once(claim_path,{'group':group,'plan_sha256':digest(root/REG/'plans'/f'{group}.json'),
                                         'claimed_at_utc':datetime.now(UTC).isoformat(),'applications_closed_acknowledged':True})
    folder.mkdir(parents=True,exist_ok=False)
    for ds in p['datasets']:
        save(folder/f'capability-{ds}.json',{'status':'available','source':'linux_powercap_intel_rapl' if group=='intel' else 'nvidia_nvml_total_energy_consumption',
             'target_binding_sha256':p['target_binding_sha256'][ds],'raw_endpoint':cap,'outside_workload':True})
    if launch is None:
        from energy_benchmark.benchmark.observer_pilot import launch_worker
        launch=launch_worker
    rows=[{**j,'status':'not_attempted'} for j in p['schedule']]
    def publish():
        s={'group':group,'status':'completed' if all(r['status']=='completed' for r in rows) else 'incomplete',
           'attempts':rows,'forecast_seal_sha256':PREDICTION_SEAL,'plan_sha256':digest(root/REG/'plans'/f'{group}.json')}
        temp=folder/'summary.tmp';temp.write_text(json.dumps(s,indent=2)+'\n');temp.replace(folder/'summary.json');return s
    publish()
    for i,e in enumerate(p['schedule']):
        directory=folder/f"attempt_{e['sequence_index']:03d}";directory.mkdir()
        save(directory/'job.json',{'group':group,'entry':e,'claim_sha256':claim_hash})
        try:
            launch(directory/'job.json',1800,module=MODULE)
            outcome=read(directory/'outcome.json');require(outcome['entry']==e,'Diagnostic outcome identity differs')
            rows[i].update(status=outcome['status'],outcome=outcome)
        except (Exception,KeyboardInterrupt) as error:rows[i].update(status='aborted',reason=f'{type(error).__name__}: {error}')
        publish()
        if rows[i]['status'] not in ('completed','out_of_memory'):break
    return {'summary_file':str(folder/'summary.json'),'completed_count':sum(r['status']=='completed' for r in rows),
            'out_of_memory_count':sum(r['status']=='out_of_memory' for r in rows),'not_attempted_count':sum(r['status']=='not_attempted' for r in rows)}


def audit(group,root=ROOT):
    root=Path(root).resolve();p=check(root,group);folder=root/p['result_directory'];summary=read(folder/'summary.json')
    require(summary['plan_sha256']==digest(root/REG/'plans'/f'{group}.json') and summary['forecast_seal_sha256']==PREDICTION_SEAL,'Diagnostic summary linkage differs')
    rows=summary['attempts'];require(len(rows)==len(p['schedule']) and all(r['status']=='completed' for r in rows),'All diagnostic cells must complete; no excluded OOM')
    cells=[]
    for e,r in zip(p['schedule'],rows):
        require(all(r[k]==v for k,v in e.items()),'Diagnostic order/work changed')
        outcome=r['outcome'];require(outcome['entry']==e,'Outcome job differs')
        directory=folder/f"attempt_{e['sequence_index']:03d}"
        require(read(directory/'outcome.json')==outcome,'Summary and raw outcome differ')
        require(read(directory/'job.json')['entry']==e and (directory/'worker_claim.json').exists(),'Missing exact claimed worker')
        environment=read(directory/'environment.json')
        bound=read(root/main.REGISTRATION/'target_bindings'/f"{p['base_dataset']}.json")
        require(environment['outside_measured_interval'] is True and environment['environment']==bound['environment'],'Worker environment differs')
        if group.startswith('gpu'):
            require(all(type(outcome['memory_after'][k]) is int and outcome['memory_after'][k]>=0 for k in ('peak_tensor_allocated_bytes','peak_allocator_reserved_bytes')),'Missing allocator evidence')
        raw_files=dict(outcome['raw_files'])
        for name in ('job.json','worker_claim.json','environment.json','outcome.json'):
            path=directory/name;raw_files[str(path.relative_to(root))]=digest(path)
        cells.append({'model':e['model'],'batch_size':e['batch_size'],'checkpoint_sha256':e['checkpoint_sha256'],
                      'status':'completed','inference_json':outcome['inference_json'],'raw_files':raw_files})
    receipts={}
    for ds in p['datasets']:
        binding=root/main.REGISTRATION/'target_bindings'/f'{ds}.json';cap=folder/f'capability-{ds}.json'
        receipt={'schema_version':'v6-prospective-readiness-1.0','dataset':ds,'status':'verified_real_target_readiness',
                 'plan_sha256':p['main_plan_sha256'][ds],'forecast_seal_sha256':PREDICTION_SEAL,
                 'target_binding_sha256':digest(binding),'conditions':cells,'source_capability_file':str(cap.relative_to(root)),
                 'source_capability_sha256':digest(cap),'source_capability_verified':True,'topology_unchanged':True,'environment_unchanged':True,
                 'diagnostic_plan_sha256':digest(root/REG/'plans'/f'{group}.json'),'diagnostic_summary_sha256':digest(folder/'summary.json')}
        main.validate_readiness(main.check(root,ds),receipt,binding,root)
        target=folder/f'readiness-{ds}.json';save(target,receipt);target.chmod(0o444);receipts[ds]=str(target)
    return {'status':'verified_readiness_only_not_main_results','receipts':receipts}


def cli(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--register',action='store_true');modes.add_argument('--run',action='store_true');modes.add_argument('--audit',action='store_true')
    modes.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--group',choices=tuple(GROUPS));parser.add_argument('--applications-closed',action='store_true')
    a=parser.parse_args(argv)
    if (a.run or a.audit) and not a.group:parser.error('Explicit --group required')
    if a.run and not a.applications_closed:parser.error('--run requires --applications-closed')
    if a.applications_closed and not a.run:parser.error('Acknowledgement applies only to --run')
    if a.register:r=register()
    elif a.worker:r=worker(a.worker)
    elif a.run:r=run(a.group,applications_closed=True)
    elif a.audit:r=audit(a.group)
    else:r=check(group=a.group)
    print(json.dumps(r,indent=2));return 0


if __name__=='__main__':raise SystemExit(cli())
