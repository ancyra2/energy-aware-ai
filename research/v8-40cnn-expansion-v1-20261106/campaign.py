"""File-only by default; separately invoked readiness, bridge and main stages."""
from pathlib import Path
import argparse,json,math,sys
from datetime import UTC,datetime
from statistics import mean,stdev,median
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
MODULE='research.v8-40cnn-expansion-v1-20261106.campaign'

def check(dataset=None,stage=None):
 seal=read(PREP/'seal.json');require(seal['version']==VERSION,'Preparation version differs')
 for n,h in seal['files'].items():require(sha(PREP/n)==h,'Preparation payload changed: '+n)
 verify_files(read(PREP/'inputs.json'))
 for ds in DATASETS:
  for s in ['readiness','bridge','main']:
   p=read(PREP/'plans'/f'{ds}-{s}.json');validate_roles(p['models'],s)
   require(p['dataset']==ds and p['stage']==s and not p['holdout_execution_allowed'],'Plan identity differs')
   require({j['model'] for j in p['schedule']}==set(p['models']),'Grid identities differ')
   require(all(j['checkpoint_sha256']==p['checkpoints'][j['model']]['sha256'] for j in p['schedule']),'Job checkpoint changed')
 if dataset is not None:
  require(dataset in DATASETS and stage in ['readiness','bridge','main'],'Unknown dataset/stage')
  return read(PREP/'plans'/f'{dataset}-{stage}.json')
 return {'status':'verified_files_only','prepared_main_runs':234,'holdout_runs':0,'hardware_workloads':0,'ready_for_main':False,'remaining':'Owner-run target binding, readiness and accepted bridge required independently on each device'}

def target(dataset):
 from energy_benchmark.benchmark import prospective_v6_campaign as base
 legacy=LEGACY[dataset];actual=base.target_environment(legacy,ROOT)
 base.validate_target(read(ROOT/check(dataset,'main')['legacy_plan']),actual,ROOT)
 return actual
def bind_target(dataset,*,capture=target):
 check();actual=capture(dataset)
 value={'version':VERSION,'dataset':dataset,'preparation_seal_sha256':sha(PREP/'seal.json'),'environment':actual,'readiness_performed':False,'energy_read_performed':False}
 save(PREP/'bindings'/f'{dataset}.json',value);return {'status':'bound_identity_only','dataset':dataset}
def bound(dataset,*,capture=target):
 binding=read(PREP/'bindings'/f'{dataset}.json')
 require(binding['version']==VERSION and binding['dataset']==dataset and binding['preparation_seal_sha256']==sha(PREP/'seal.json'),'Binding registration differs')
 require(capture(dataset)==binding['environment'],'Bound environment drift; stop and review')
 return binding

def receipt(stage,dataset):
 path=PREP/'receipts'/f'{dataset}-{stage}.json';r=read(path)
 require(r['version']==VERSION and r['dataset']==dataset and r['stage']==stage and r['status']=='accepted','Missing/failed prior-stage receipt')
 require(r['preparation_seal_sha256']==sha(PREP/'seal.json') and r['binding_sha256']==sha(PREP/'bindings'/f'{dataset}.json'),'Receipt linkage differs')
 verify_files(r['raw_hashes']);return r

def dispatch(plan,folder,claim_hash,*,launch):
 """Only dispatch is new; measured loop and all instrumentation remain separate."""
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
 attempts=[{**j,'status':'not_attempted'} for j in plan['schedule']];status='running'
 def publish():
  value={'version':VERSION,'dataset':plan['dataset'],'stage':plan['stage'],'status':status,'claim_sha256':claim_hash,'attempts':attempts,'completed_count':sum(r['status']=='completed' for r in attempts),'failed_count':sum(r['status']=='aborted' for r in attempts),'not_attempted_count':sum(r['status']=='not_attempted' for r in attempts)}
  temp=folder/'summary.tmp';temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(folder/'summary.json');return value
 publish()
 for i,e in enumerate(plan['schedule']):
  directory=folder/f"attempt_{e['sequence_index']:03d}";directory.mkdir()
  save(directory/'job.json',{'dataset':plan['dataset'],'stage':plan['stage'],'entry':e,'claim_sha256':claim_hash})
  try:
   print(f"[{plan['dataset']} {plan['stage']} {i+1}/{len(attempts)}] {e['model']} batch {e['batch_size']} repeat {e['repeat_index']}",flush=True)
   launch(directory/'job.json',plan['workload']['worker_timeout_seconds'],module=MODULE)
   outcome=read(directory/'outcome.json');require(outcome['entry']==e and outcome['status']=='completed','Worker failed or energy unavailable')
   attempts[i].update(status='completed',outcome=outcome)
  except (Exception,KeyboardInterrupt) as error:
   attempts[i].update(status='aborted',reason=f'{type(error).__name__}: {error}');status='aborted';publish();break
  publish()
 else:status='completed'
 return publish()

def run(dataset,stage,*,applications_closed=False,capture=target,launch=None,capability=None):
 require(applications_closed is True,'Explicit owner launch and closed applications acknowledgement required')
 p=check(dataset,stage);bound(dataset,capture=capture)
 if stage in ['bridge','main']:receipt('readiness',dataset)
 if stage=='main':receipt('bridge',dataset)
 folder=ROOT/p['result_directory'];cp=PREP/'claims'/f'{dataset}-{stage}.json'
 require(not folder.exists() and not cp.exists(),'Stage already exists/claimed; no automatic retry or replacement')
 if dataset in ('pi','intel'):
  if capability is None:
   from energy_benchmark.benchmark.prospective_v6_campaign import source_capability_check
   capability=source_capability_check
  capability(p,ROOT)
 claim={'version':VERSION,'dataset':dataset,'stage':stage,'plan_sha256':sha(PREP/'plans'/f'{dataset}-{stage}.json'),'binding_sha256':sha(PREP/'bindings'/f'{dataset}.json'),'preparation_seal_sha256':sha(PREP/'seal.json'),'claimed_at_utc':datetime.now(UTC).isoformat(),'applications_closed':True,'prerequisite_receipts':{s:sha(PREP/'receipts'/f'{dataset}-{s}.json') for s in (['readiness','bridge'] if stage=='main' else ['readiness'] if stage=='bridge' else [])}}
 save(cp,claim)
 if launch is None:
  from energy_benchmark.benchmark.observer_pilot import launch_worker
  launch=launch_worker
 return dispatch(p,folder,sha(cp),launch=launch)

def worker(job_file,*,capture=target,acquisition=None):
 job_file=Path(job_file).resolve();j=read(job_file);p=check(j['dataset'],j['stage']);e=j['entry']
 expected=(ROOT/p['result_directory']/f"attempt_{e['sequence_index']:03d}"/'job.json').resolve()
 require(job_file==expected and e in p['schedule'],'Unregistered worker path/job')
 cp=PREP/'claims'/f"{j['dataset']}-{j['stage']}.json";c=read(cp)
 require(j['claim_sha256']==sha(cp) and c['plan_sha256']==sha(PREP/'plans'/f"{j['dataset']}-{j['stage']}.json") and c['binding_sha256']==sha(PREP/'bindings'/f"{j['dataset']}.json") and c['preparation_seal_sha256']==sha(PREP/'seal.json'),'Parent/worker registration differs')
 binding=bound(j['dataset'],capture=capture)
 for stage,h in c['prerequisite_receipts'].items():
  receipt(stage,j['dataset']);require(sha(PREP/'receipts'/f"{j['dataset']}-{stage}.json")==h,'Prior receipt changed after launch')
 save(job_file.parent/'worker-claim.json',{'entry':e,'claim_sha256':sha(cp),'preparation_seal_sha256':sha(PREP/'seal.json')})
 save(job_file.parent/'environment.json',{'outside_measured_interval':True,'environment':binding['environment'],'binding_sha256':c['binding_sha256']})
 if acquisition is None:
  from runtime import acquire
  acquisition=acquire
 try:
  outcome=acquisition(p,e,job_file.parent);save(job_file.parent/'outcome.json',outcome);return outcome
 except BaseException as error:
  save(job_file.parent/'failure.json',{'status':'aborted','reason':f'{type(error).__name__}: {error}','entry':e});raise

def compare_bridge(reference,energy_values,pipeline_values):
 require(len(energy_values)==len(pipeline_values)==3 and all(math.isfinite(x) and x>0 for x in energy_values+pipeline_values),'Three positive finite bridge repeats required')
 em=mean(energy_values);tm=mean(pipeline_values)
 threshold=max(.1*reference['energy_mean'],3*math.sqrt(reference['energy_sd']**2/3+stdev(energy_values)**2/3))
 eflag=abs(em-reference['energy_mean'])>threshold;tflag=abs(tm/reference['pipeline_mean']-1)>.1
 return {'model':reference['model'],'batch_size':reference['batch_size'],'energy_mean':em,'pipeline_mean':tm,'energy_ratio':em/reference['energy_mean'],'pipeline_ratio':tm/reference['pipeline_mean'],'energy_shift_threshold':threshold,'energy_review_flag':eflag,'timing_review_flag':tflag,'accepted':not(eflag or tflag)}

def audit_stage(dataset,stage):
 require(stage in ['readiness','bridge'],'Only acceptance stages create receipts; main evaluation is a separate future analysis')
 p=check(dataset,stage);folder=ROOT/p['result_directory'];s=read(folder/'summary.json')
 require(s['version']==VERSION and s['dataset']==dataset and s['stage']==stage and s['status']=='completed','Stage incomplete/failed')
 require(s['failed_count']==s['not_attempted_count']==0 and s['completed_count']==len(p['schedule']) and len(s['attempts'])==len(p['schedule']),'Full registered grid must complete')
 cp=PREP/'claims'/f'{dataset}-{stage}.json';c=read(cp)
 require(s['claim_sha256']==sha(cp) and c['preparation_seal_sha256']==sha(PREP/'seal.json') and c['binding_sha256']==sha(PREP/'bindings'/f'{dataset}.json'),'Summary/claim links differ')
 from runtime import validate_result
 raw_hashes={str(cp.relative_to(ROOT)):sha(cp),str((folder/'summary.json').relative_to(ROOT)):sha(folder/'summary.json')};results=[]
 for stored,e in zip(s['attempts'],p['schedule'],strict=True):
  directory=folder/f"attempt_{e['sequence_index']:03d}";job=read(directory/'job.json');outcome=read(directory/'outcome.json')
  require(stored['status']=='completed' and all(stored[k]==v for k,v in e.items()) and stored['outcome']==outcome,'Schedule/result differs')
  require(job=={'dataset':dataset,'stage':stage,'entry':e,'claim_sha256':sha(cp)},'Worker job linkage differs')
  require(read(directory/'worker-claim.json')=={'entry':e,'claim_sha256':sha(cp),'preparation_seal_sha256':sha(PREP/'seal.json')},'Worker claim differs')
  require(read(directory/'environment.json')=={'outside_measured_interval':True,'environment':read(PREP/'bindings'/f'{dataset}.json')['environment'],'binding_sha256':c['binding_sha256']},'Per-worker environment linkage differs')
  require(outcome['status']=='completed' and outcome['entry']==e,'Incomplete outcome')
  path=Path(outcome['inference_json']).resolve();require(path.is_relative_to(directory),'Inference outside worker folder')
  raw=read(path);validate_result(p,e,raw)
  seconds=raw['statistics']['wall_clock_measured_duration_s'];images=p['workload']['measured_images']
  if dataset=='pi':
   summary=read(outcome['energy_summary']);estimate=read(summary['files']['estimate_json'])
   require(summary['status']=='completed' and estimate['source_kind']=='model_estimate' and estimate['local_physical_validation'] is False,'Pi estimate boundary differs')
   require(estimate['window']['measured_images']==images and estimate['status'].startswith('estimated'),'Pi estimate denominator/status differs')
   window=read(Path(outcome['energy_summary']).parent/'window.json')
   from energy_benchmark.measurement.powerjoular_adapter import map_window
   a,b,clockcheck=map_window(window,max_clock_disagreement_s=p['workload']['max_clock_disagreement_s'])
   require(estimate['boundary']=='real_image_pipeline_wall' and estimate['window']['measured_batches']==e['iterations'] and clockcheck['clock_check_passed'] and [a,b]==[estimate['window']['start_ns'],estimate['window']['end_ns']] and math.isclose(clockcheck['runner_duration_s'],seconds,rel_tol=1e-9,abs_tol=1e-9),'Pi estimate pipeline clock mapping differs')
   energy=estimate['metrics']['estimated_total_energy_j']
  else:
   energy=outcome['energy']['energy_j'];require(isinstance(energy,(int,float)) and math.isfinite(energy) and energy>0,'Unavailable energy')
   key,scale=('energy_uj',1e6) if dataset=='intel' else ('energy_mj',1000)
   source=outcome['energy'];require(math.isclose(energy,(source['end'][key]-source['start'][key])/scale,rel_tol=1e-12),'Counter arithmetic mismatch')
   if dataset=='intel':
    from energy_benchmark.measurement.intel_rapl import CounterEndpoint,account_package_energy
    recalculated=account_package_energy(CounterEndpoint(**source['start']),CounterEndpoint(**source['end']),source['pipeline_start_ns'],source['pipeline_end_ns'],images)
   else:
    from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint,account_gpu_energy
    recalculated=account_gpu_energy(GpuCounterEndpoint(**source['start']),GpuCounterEndpoint(**source['end']),source['pipeline_start_ns'],source['pipeline_end_ns'],images)
   require(recalculated==source,'Raw counter/window/identity accounting differs')
   require(math.isclose((source['pipeline_end_ns']-source['pipeline_start_ns'])/1e9,seconds,rel_tol=1e-9,abs_tol=1e-9),'Counter pipeline window differs from inference timing')
  require(type(energy) in (int,float) and math.isfinite(energy) and energy>0,'Unavailable/invalid energy label')
  if dataset.startswith('g_'):
   obs=read(directory/'observer.json');inst=read(directory/'instrument-boundaries.json')
   from energy_benchmark.measurement.nvidia_interval import QUERIES
   require(obs['protocol']=='nvml-g-collector-v1' and obs['arm']=='G' and obs['completed'] and obs['failure'] is None and obs['interval_energy_queries'] is False and obs['query_order']==[r[0] for r in QUERIES] and obs['period_requested_s']==.1 and obs['post_pipeline_tail_s']==1.2,'G mask/lifecycle differs')
   require(len(inst['endpoint_call_envelopes_ns'])==2,'Wrong endpoint count')
   calls=read(directory/'api-calls.json')['calls']
   require(len([q for q in calls if q['api']=='nvmlDeviceGetTotalEnergyConsumption'])==2 and not any(q['api']=='nvmlDeviceGetTotalEnergyConsumption' and q['role']=='interval_observer' for q in calls),'NVML call audit found interval energy polling or extra endpoint')
   require(inst['start']==source['start'] and inst['end']==source['end'] and inst['pipeline_anchors_ns']==outcome['pipeline_anchors_ns']==[source['pipeline_start_ns'],source['pipeline_end_ns']],'G endpoint/anchor sidecars differ')
  results.append({'model':e['model'],'batch_size':e['batch_size'],'energy_j_per_image':energy/images,'pipeline_ms_per_image':seconds*1000/images})
  for file in directory.rglob('*'):
   if file.is_file():raw_hashes[str(file.relative_to(ROOT))]=sha(file)
 comparisons=[];flags=[]
 if stage=='bridge':
  for ref in p['bridge_references']:
   rows=[r for r in results if r['model']==ref['model'] and r['batch_size']==ref['batch_size']]
   comparisons.append(compare_bridge(ref,[r['energy_j_per_image'] for r in rows],[r['pipeline_ms_per_image'] for r in rows]))
  flags=[r for r in comparisons if not r['accepted']]
  ratio=median(r['energy_ratio'] for r in comparisons)
  if not 2/3<=ratio<=1.5:flags.append({'cohort_energy_ratio':ratio,'reason':'Large counter/source regime shift'})
 value={'version':VERSION,'dataset':dataset,'stage':stage,'status':'review_required' if flags else 'accepted','preparation_seal_sha256':sha(PREP/'seal.json'),'binding_sha256':sha(PREP/'bindings'/f'{dataset}.json'),'raw_hashes':raw_hashes,'conditions':results,'bridge_comparisons':comparisons,'review_flags':flags,'physical_validation':False}
 save(PREP/'receipts'/f'{dataset}-{stage}.json',value)
 return {'status':value['status'],'dataset':dataset,'stage':stage,'conditions':len(results),'review_flags':flags}

def cli(argv=None):
 parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
 mode=parser.add_mutually_exclusive_group();mode.add_argument('--bind-target',action='store_true');mode.add_argument('--run',action='store_true');mode.add_argument('--audit',action='store_true');mode.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
 parser.add_argument('--dataset',choices=DATASETS);parser.add_argument('--stage',choices=['readiness','bridge','main']);parser.add_argument('--applications-closed',action='store_true')
 a=parser.parse_args(argv)
 if a.run and (not a.dataset or not a.stage or not a.applications_closed):parser.error('--run requires --dataset, --stage and --applications-closed')
 if a.applications_closed and not a.run:parser.error('Acknowledgement applies only to an explicit --run')
 if (a.bind_target or a.audit) and not a.dataset:parser.error('Select --dataset')
 if a.audit and a.stage not in ['readiness','bridge']:parser.error('--audit requires readiness or bridge')
 if a.worker and (a.dataset or a.stage):parser.error('Worker identity comes only from claimed job')
 if a.bind_target:result=bind_target(a.dataset)
 elif a.run:result=run(a.dataset,a.stage,applications_closed=True)
 elif a.audit:result=audit_stage(a.dataset,a.stage)
 elif a.worker:result=worker(a.worker)
 elif a.dataset:
  p=check(a.dataset,a.stage or 'main');result={'status':'verified_files_only','dataset':a.dataset,'stage':p['stage'],'jobs':len(p['schedule']),'hardware_workloads':0}
 else:result=check()
 print(json.dumps(result,indent=2));return 0
if __name__=='__main__':raise SystemExit(cli())
