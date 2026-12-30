"""Portable Pi-only six-CNN V6 validation. Default is file verification only."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import sys
import time

from energy_benchmark.benchmark import prospective_v6_campaign as original
from energy_benchmark.models.prospective_v6 import (
    ROOT, PREDICTIONS, PREDICTION_SEAL, NOTEBOOK, NOTEBOOK_SEAL,
    digest, read, require, identities, verify_seal,
)
from prospective_v6_input_adapter_v2 import bind, real_data_adapter

VERSION='v6-pi-prospective-v1-20261104'
REG=Path('artifacts/registrations')/VERSION
RESULTS=Path('artifacts/results')/VERSION
MODULE='pi_v6_prospective'
PI_PLAN=original.REGISTRATION/'plans/pi.json'
PI_PLAN_SHA='299ebb9ddf9019025e683f3b47c89013083daf3ad4eebf410fc99ac66677b10c'
BINDING=REG/'target.json'
RECEIPT=RESULTS/'readiness/readiness-pi.json'
SOURCES=('scripts/pi_v6_prospective.py','scripts/prospective_v6_input_adapter_v2.py',
         'scripts/audit_v6_intel_prospective_v1.py','tests/test_pi_v6_prospective.py',
         'docs/PI_V6_HANDOFF.md','configs/powerjoular.lock.json',
         'docs/analysis/pi5-v4-prospective-plan-20261014/environment.json',
         'docs/analysis/pi5-reusable-dataset-20261014/dataset.json',
         'docs/analysis/colab-binding-20260921.json')


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    original.save(path,value)


def plans(root=ROOT):
    root=Path(root).resolve()
    require(digest(root/PI_PLAN)==PI_PLAN_SHA,'Original sealed Pi plan changed')
    p=read(root/PI_PLAN)
    require(p['dataset']=='pi' and len(p['schedule'])==54,'Exact Pi main grid required')
    stages={}
    for stage in ('readiness','main'):
        plan={**p,'result_directory':str(RESULTS/stage)}
        if stage=='readiness':
            plan={**plan,'schedule':[e for e in p['schedule'] if e['repeat_index']==1],
                  'workload':{**p['workload'],'repeats':1}}
            require(len(plan['schedule'])==18,'Exact Pi readiness grid required')
        stages[stage]=plan
    return stages


def prepare(root=ROOT):
    root=Path(root).resolve();rows=identities(root)
    p=plans(root)['main'];w=p['workload'];runtime=p['runtime']
    reference=read(root/runtime['checkpoint_audit'])
    require({x['training_metadata']['model_name']:x['sha256'] for x in reference['checkpoints']}==
            {n:row['checkpoint_sha256'] for n,row in rows.items()},'Checkpoint audit mismatch')
    paths=[root/n for n in SOURCES]+list((root/'src').rglob('*.py'))
    paths += [root/PI_PLAN,root/PREDICTIONS/'seal.json',root/NOTEBOOK/'seal.json',root/runtime['checkpoint_audit'],root/runtime['manifest']]
    for name,h in read(root/PREDICTIONS/'registration.json')['timm_source_hashes'].items():
        require(digest(root/name)==h,'Frozen timm source changed: '+name);paths.append(root/name)
    # All checkpoint source hashes are already fixed in identities; do not pack weights.
    for n,row in rows.items():require(digest(root/row['checkpoint_path'])==row['checkpoint_sha256'],'Model bytes differ: '+n)
    manifest=read(root/runtime['manifest']);image=read(root/PREDICTIONS/'validation-image-panel.json')
    require(digest(root/runtime['manifest'])==image['manifest_sha256'],'Dataset manifest changed')
    require(digest(root/runtime['binding'])==image['binding_sha256'],'Image binding changed')
    samples=sorted((s for s in manifest['samples'] if s['split']=='test'),key=lambda s:s['split_position'])
    data_root=(root/runtime['dataset_root']).resolve(strict=True)
    for s in samples:
        file=(data_root/s['relative_path']).resolve(strict=True)
        require(file.is_relative_to(data_root),'Dataset path escapes root')
    for s in samples[:100]:require(digest(data_root/s['relative_path'])==s['file_sha256'],'Saved test image changed')
    require([s['sample_id'] for s in samples[:100]]==[s['sample_id'] for s in image['ordered_first_128_test_images'][:100]],'Panel order changed')
    # Retain exactly the historical acquisition configuration, rather than infer defaults.
    cfg=read(root/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json')['runs'][0]['config_json']
    for key,value in w.items():
        if key in cfg:require(cfg[key]==value,'Historical Pi setting changed: '+key)
    return {'version':VERSION,'forecast_seal_sha256':PREDICTION_SEAL,'notebook_seal_sha256':NOTEBOOK_SEAL,
            'original_pi_plan_sha256':PI_PLAN_SHA,'plans':plans(root),
            'source_hashes':{str(p.relative_to(root)):digest(p) for p in sorted(set(paths))},
            'notice':'Pi only; no laptop bindings/results needed. Metadata and weights verified without inference.'}


def register(root=ROOT):
    root=Path(root).resolve();folder=root/REG
    if (folder/'seal.json').exists():return check(root)
    require(not folder.exists(),'Do not overwrite partial registration')
    record=prepare(root);folder.mkdir(parents=True,exist_ok=False)
    save(folder/'plan.json',record)
    save(folder/'seal.json',{'version':VERSION,'files':{'plan.json':digest(folder/'plan.json')}})
    for p in folder.iterdir():p.chmod(0o444)
    return check(root)


def check(root=ROOT):
    root=Path(root).resolve();folder=root/REG;seal=read(folder/'seal.json')
    require(seal['version']==VERSION and set(seal['files'])=={'plan.json'},'Pi seal schema changed')
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()
            and not p.is_relative_to(folder/'claims') and p!=folder/'target.json'}
    require(actual=={'plan.json','seal.json'},'Pi static registration inventory changed')
    require(digest(folder/'plan.json')==seal['files']['plan.json'],'Pi registration changed')
    record=prepare(root);require(read(folder/'plan.json')==record,'Pi sources or fixed workload changed')
    return {'status':'verified_pi_files_only','registration_seal_sha256':digest(folder/'seal.json'),
            'readiness_runs':18,'main_runs':54,'hardware_checked':False,'execution_performed':False}


def environment(root=ROOT):
    actual=original.target_environment('pi',root)
    original.validate_target(plans(root)['main'],actual,root)
    return actual


def bind_target(root=ROOT,*,capture=environment):
    root=Path(root).resolve();check(root);actual=capture(root)
    # environment() enforces the historical Pi signature, including governor,
    # Python binary/packages, board/kernel and observer hash. No settings change.
    save(root/BINDING,{'version':VERSION,'environment':actual,'cost_readiness_checked':False,
                      'registration_seal_sha256':digest(root/REG/'seal.json'),'original_pi_plan_sha256':PI_PLAN_SHA})
    (root/BINDING).chmod(0o444)
    return {'status':'pi_target_bound_not_benchmarked','binding':str(root/BINDING)}


def bound_environment(root=ROOT,*,capture=environment):
    root=Path(root).resolve();value=read(root/BINDING)
    require(value['registration_seal_sha256']==digest(root/REG/'seal.json') and value['original_pi_plan_sha256']==PI_PLAN_SHA,'Target seal mismatch')
    require(capture(root)==value['environment'],'Pi environment changed after binding')
    return value['environment']


def validate_receipt(root=ROOT):
    root=Path(root).resolve();receipt=read(root/RECEIPT)
    original.validate_readiness(read(root/PI_PLAN),receipt,root/BINDING,root)
    require(receipt['pi_registration_seal_sha256']==digest(root/REG/'seal.json'),'Readiness Pi source seal mismatch')
    require(receipt['readiness_summary_sha256']==digest(root/RESULTS/'readiness/summary.json'),'Readiness summary changed')
    return receipt


def acquire(plan,entry,directory,root=ROOT):
    function=bind(original.acquire,real_data_adapter=real_data_adapter)
    return function(plan,entry,directory,root)


def worker(job_path,root=ROOT,*,capture=environment,acquisition=acquire):
    root=Path(root).resolve();check(root);job_path=Path(job_path).resolve();job=read(job_path)
    stage=job_path.parent.parent.name
    require(stage in ('readiness','main'),'Invalid Pi stage')
    p=plans(root)[stage];entry=job['entry'];require(entry in p['schedule'],'Unregistered job')
    expected=root/p['result_directory']/f"attempt_{entry['sequence_index']:03d}"/'job.json'
    require(job_path==expected,'Job outside claimed Pi output')
    claim_path=root/REG/'claims'/f'{stage}.json';claim=read(claim_path)
    require(job=={'dataset':'pi','entry':entry,'claim_sha256':digest(claim_path),'target_binding_sha256':digest(root/BINDING)},'Worker claim linkage differs')
    require(claim['stage']==stage and claim['registration_seal_sha256']==digest(root/REG/'seal.json')
            and claim['target_binding_sha256']==digest(root/BINDING),'Parent identity changed')
    if stage=='main':
        validate_receipt(root);require(claim['readiness_sha256']==digest(root/RECEIPT),'Readiness changed after launch')
    actual=bound_environment(root,capture=capture)
    original.claim_once(job_path.parent/'worker_claim.json',{'entry':entry,'claim_sha256':digest(claim_path)})
    save(job_path.parent/'environment.json',{'outside_measured_interval':True,'environment':actual,
        'forecast_seal_sha256':PREDICTION_SEAL,'registration_seal_sha256':digest(root/REG/'seal.json')})
    try:
        result=acquisition(p,entry,job_path.parent,root)
        result.update(forecast_seal_sha256=PREDICTION_SEAL,pi_registration_seal_sha256=digest(root/REG/'seal.json'))
        save(job_path.parent/'outcome.json',result);return result
    except BaseException as error:
        save(job_path.parent/'failure.json',{'status':'aborted','entry':entry,'reason':f'{type(error).__name__}: {error}'})
        raise


def run(stage,root=ROOT,*,applications_closed=False,launch=None,capture=environment,capability=original.source_capability_check):
    require(applications_closed is True,'Owner --applications-closed required')
    require(stage in ('readiness','main'),'Select Pi readiness or main')
    root=Path(root).resolve();check(root);bound_environment(root,capture=capture);p=plans(root)[stage]
    folder=root/p['result_directory'];claim_path=root/REG/'claims'/f'{stage}.json'
    require(not folder.exists() and not claim_path.exists(),'Pi stage already claimed; no retry/reset')
    if stage=='main':validate_receipt(root)
    preflight=capability(p,root)  # read-only, no observer process or inference
    claim={'version':VERSION,'stage':stage,'registration_seal_sha256':digest(root/REG/'seal.json'),
           'target_binding_sha256':digest(root/BINDING),'forecast_seal_sha256':PREDICTION_SEAL,
           'claimed_at_utc':datetime.now(UTC).isoformat(),'applications_closed_acknowledged':True,
           'readiness_sha256':digest(root/RECEIPT) if stage=='main' else None,'source_preflight':preflight}
    claim_hash=original.claim_once(claim_path,claim)
    if launch is None:
        from energy_benchmark.benchmark.observer_pilot import launch_worker
        launch=launch_worker
    def progress(job,timeout,*,module):
        entry=read(job)['entry'];i=entry['sequence_index'];n=len(p['schedule']);before=time.monotonic()
        label=f"{entry['model']} | batch={entry['batch_size']} | tekrar={entry['repeat_index']}"
        print(f'[{stage} {i}/{n}] BAŞLADI: {label}',file=sys.stderr,flush=True)
        try:launch(job,timeout,module=module)
        except BaseException:
            print(f'[{stage} {i}/{n}] DURDU: {job.parent}',file=sys.stderr,flush=True);raise
        outcome=read(job.parent/'outcome.json')
        print(f"[{stage} {i}/{n}] {outcome['status']} | {label} | iş süresi={time.monotonic()-before:.1f} s",file=sys.stderr,flush=True)
    dispatch=bind(original.dispatch,VERSION=VERSION,MODULE=MODULE)
    result=dispatch(p,folder,claim_hash,digest(root/BINDING),launch=progress)
    result['summary_file']=str(folder/'summary.json')
    return {k:result[k] for k in ('status','completed_count','failed_count','not_attempted_count','forecast_seal_sha256','summary_file')}


def audit_stage(stage,root=ROOT):
    root=Path(root).resolve();check(root);p=plans(root)[stage];folder=root/p['result_directory'];s=read(folder/'summary.json')
    require(s['status']=='completed' and len(s['attempts'])==len(p['schedule']) and s['completed_count']==len(p['schedule'])
            and s['failed_count']==s['not_attempted_count']==0,'Every Pi condition must complete')
    require(s['forecast_seal_sha256']==PREDICTION_SEAL,'Summary forecast changed')
    claim_path=root/REG/'claims'/f'{stage}.json';claim=read(claim_path);bound=read(root/BINDING)
    require(claim['registration_seal_sha256']==digest(root/REG/'seal.json') and claim['target_binding_sha256']==digest(root/BINDING),'Claim changed')
    require(datetime.fromisoformat(read(root/PREDICTIONS/'seal.json')['sealed_at_utc'])<datetime.fromisoformat(claim['claimed_at_utc']), 'Forecast does not precede launch')
    rows=[];seen=set()
    for row,e in zip(s['attempts'],p['schedule'],strict=True):
        require(row['status']=='completed' and all(row[k]==v for k,v in e.items()),'Pi order mismatch')
        directory=folder/f"attempt_{e['sequence_index']:03d}";o=read(directory/'outcome.json')
        require(row['outcome']==o and o['entry']==e and o['status']=='completed','Pi outcome mismatch')
        require(o['pi_registration_seal_sha256']==digest(root/REG/'seal.json') and o['forecast_seal_sha256']==PREDICTION_SEAL,'Outcome seals changed')
        require(read(directory/'job.json')=={'dataset':'pi','entry':e,'claim_sha256':digest(claim_path),'target_binding_sha256':digest(root/BINDING)},'Job linkage mismatch')
        require(read(directory/'worker_claim.json')=={'entry':e,'claim_sha256':digest(claim_path)},'Worker claim mismatch')
        env=read(directory/'environment.json');require(env['environment']==bound['environment'] and env['outside_measured_interval'] is True,'Environment drift')
        nested=Path(o['energy_summary']).resolve();require(nested.is_relative_to(directory),'Energy summary outside job')
        energy=read(nested)
        require(energy['status']=='completed' and energy['source_kind']=='model_estimate' and energy['local_physical_validation'] is False,'Pi estimate qualification failed')
        for k,h in energy['file_hashes'].items():
            path=Path(energy['files'][k]).resolve();require(path.is_relative_to(directory) and digest(path)==h,'Nested raw file changed')
        raw_path=Path(o['inference_json']).resolve();require(raw_path.is_relative_to(directory),'Raw outside job')
        require(energy['files']['inference_json']==str(raw_path),'Energy/raw linkage mismatch')
        raw=read(raw_path);original.validate_result(p,e,raw)
        panel=read(root/PREDICTIONS/'validation-image-panel.json')['ordered_first_128_test_images'][:100]
        require(raw['dataset']['panel_sample_ids']==[x['sample_id'] for x in panel]
                and raw['dataset']['manifest_sha256']==digest(root/p['runtime']['manifest']),'Raw Pi panel mismatch')
        meta=raw['runtime_metadata'];cfg=meta['config']
        require(meta['dtype']=='float32' and meta['device']=='cpu' and meta['autocast'] is False and cfg['threads']==4
                and cfg['warmup']==e['warmup'] and cfg['iterations']==e['iterations'] and cfg['batch_size']==e['batch_size'],'Pi execution config changed')
        require(raw['run_id']==o['run_id']==energy['run_id'] and raw['run_id'] not in seen,'Duplicate/mismatched Pi run ID');seen.add(raw['run_id'])
        stats=raw['statistics'];forward=sum(b['forward_latency_ns'] for b in raw['batches'])/1e6/300
        require(abs(forward-stats['summed_inference_duration_s']*1000/300)<1e-9,'Pi raw forward sum mismatch')
        for key,value in p['workload'].items():
            if key in energy['config']:require(energy['config'][key]==value,'Saved Pi protocol setting changed: '+key)
        cooldown=energy['cooldown_admission']
        require(cooldown['cooldown_threshold_c']==58 and cooldown['cooldown_threshold_met'] is True
                and cooldown['timed_out'] is False,'Thermal admission failed')
        require(energy['thermal_boundaries']['post_settling_wait']['threshold_met'] is True,'Post-settling admission failed')
        rows.append({'model':e['model'],'batch_size':e['batch_size'],'repeat_index':e['repeat_index'],'run_id':raw['run_id'],
                     'checkpoint_sha256':e['checkpoint_sha256'],'forward_ms_per_image':forward,
                     'pipeline_ms_per_image':stats['wall_clock_measured_duration_s']*1000/300,
                     'inference_json':str(raw_path.relative_to(root)),'status':'completed',
                     'raw_files':{str(f.relative_to(root)):digest(f) for f in sorted(directory.rglob('*')) if f.is_file()}})
    return rows


def audit_readiness(root=ROOT):
    root=Path(root).resolve()
    if (root/RECEIPT).exists():
        validate_receipt(root)
        return {'status':'verified_pi_readiness','completed_conditions':18,'receipt':str(root/RECEIPT)}
    rows=audit_stage('readiness',root);folder=root/RESULTS/'readiness';claim=read(root/REG/'claims/readiness.json')
    save(folder/'source-capability.json',{'status':'available','source':'powerjoular-1.1.1',
         'target_binding_sha256':digest(root/BINDING),'preflight':claim['source_preflight'],'runtime_checked_by_completed_diagnostics':True})
    receipt={'schema_version':'v6-prospective-readiness-1.0','dataset':'pi','status':'verified_real_target_readiness',
             'plan_sha256':PI_PLAN_SHA,'forecast_seal_sha256':PREDICTION_SEAL,'target_binding_sha256':digest(root/BINDING),
             'conditions':rows,'source_capability_file':str((folder/'source-capability.json').relative_to(root)),
             'source_capability_sha256':digest(folder/'source-capability.json'),'source_capability_verified':True,
             'topology_unchanged':True,'environment_unchanged':True,'pi_registration_seal_sha256':digest(root/REG/'seal.json'),
             'readiness_summary_sha256':digest(folder/'summary.json')}
    original.validate_readiness(read(root/PI_PLAN),receipt,root/BINDING,root)
    save(root/RECEIPT,receipt);(root/RECEIPT).chmod(0o444)
    return {'status':'verified_pi_readiness','completed_conditions':len(rows),'receipt':str(root/RECEIPT)}


def audit_main(root=ROOT):
    from statistics import mean
    from audit_v6_intel_prospective_v1 import metrics
    root=Path(root).resolve();validate_receipt(root);rows=audit_stage('main',root);grouped={}
    for row in rows:grouped.setdefault((row['model'],row['batch_size']),[]).append(row)
    require(len(grouped)==18 and all(len(g)==3 and {r['repeat_index'] for r in g}=={1,2,3} for g in grouped.values()),'Incomplete Pi repeats')
    forecasts=read(root/PREDICTIONS/'predictions.json')['rows'];require(all(f['actual_ms_per_image'] is None and f['actual_run_ids'] is None for f in forecasts),'Frozen actual fields changed')
    forecasts=[f for f in forecasts if f['dataset']=='pi'];require(len(forecasts)==108,'Pi forecasts incomplete')
    joined=[]
    for f in forecasts:
        runs=grouped[(f['model'],f['batch_size'])]
        joined.append({**f,'observed_ms_per_image':mean(r[f['target']] for r in runs),'observed_run_ids':[r['run_id'] for r in runs]})
    scores=[]
    for target in ('forward_ms_per_image','pipeline_ms_per_image'):
        for variant in ('physics','hybrid','v5'):
            cells=[x for x in joined if x['target']==target and x['variant']==variant]
            scores.append({'target':target,'variant':variant,'is_primary':cells[0]['is_primary'],
                           **metrics([c['observed_ms_per_image'] for c in cells],[c['predicted_ms_per_image'] for c in cells])})
    output=root/RESULTS/'main/evaluation.json'
    value={'status':'verified_pi_prospective_timing_only','forecast_seal_sha256':PREDICTION_SEAL,
         'runs':rows,'comparisons':joined,'scores':scores,'no_refit':True,
         'qualification':'PowerJoular energy is a conditional software estimate, not physical validation; V6 predicts timing only.'}
    if output.exists():require(read(output)==value,'Existing Pi evaluation changed')
    else:save(output,value)
    output.chmod(0o444)
    seal=output.with_name('evaluation-seal.json')
    if seal.exists():require(read(seal)=={'evaluation_sha256':digest(output),'forecast_seal_sha256':PREDICTION_SEAL},'Pi evaluation seal differs')
    else:save(seal,{'evaluation_sha256':digest(output),'forecast_seal_sha256':PREDICTION_SEAL});seal.chmod(0o444)
    return {'status':'verified_pi_prospective_timing_only','evaluation_file':str(output),'scores':scores}


def cli(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);g=p.add_mutually_exclusive_group()
    g.add_argument('--register',action='store_true');g.add_argument('--bind-target',action='store_true')
    g.add_argument('--readiness',action='store_true');g.add_argument('--run',action='store_true')
    g.add_argument('--audit-readiness',action='store_true');g.add_argument('--audit',action='store_true')
    g.add_argument('--worker',type=Path,help=argparse.SUPPRESS);p.add_argument('--applications-closed',action='store_true')
    a=p.parse_args(argv)
    if (a.run or a.readiness) and not a.applications_closed:p.error('Owner --applications-closed required')
    if a.applications_closed and not (a.run or a.readiness):p.error('Acknowledgement applies only to acquisition')
    if a.register:value=register()
    elif a.bind_target:value=bind_target()
    elif a.worker:value=worker(a.worker)
    elif a.readiness:value=run('readiness',applications_closed=True)
    elif a.run:value=run('main',applications_closed=True)
    elif a.audit_readiness:value=audit_readiness()
    elif a.audit:value=audit_main()
    else:value=check()
    print(json.dumps(value,indent=2,allow_nan=False));return 0


if __name__=='__main__':raise SystemExit(cli())
